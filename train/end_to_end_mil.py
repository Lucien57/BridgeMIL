import argparse
import copy
import os
import sys
import time

import numpy as np
import torch
import yaml
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.load_data import load_data
from utils.load_model import build_model
from utils.mil import MIL_METHODS, SubjectMILModel
from utils.util import (
    build_subject_folds,
    resolve_fold_num,
    set_seed,
    setup_logger,
    split_train_val_test_subjects,
    zscore_with_train_stats,
)


def count_trainable_parameters(model):
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def parse_args():
    parser = argparse.ArgumentParser(description='End-to-end subject-level MIL training.')
    parser.add_argument('--config', required=True)
    parser.add_argument('--dataset', required=True, choices=['ADFTD', 'Mumtaz2017', 'Rockhill2021'])
    parser.add_argument('--mil', required=True, choices=MIL_METHODS)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--lr', type=float)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--fold', type=int)
    parser.add_argument('--lmdb-root', default='./data')
    parser.add_argument('--lmdb-path')
    return parser.parse_args()


class SubjectBagDataset(Dataset):
    def __init__(self, data_dict, labels, subject_indices):
        self.subject_data = [
            np.asarray(data_dict[int(index)], dtype=np.float32)[:, None]
            for index in subject_indices
        ]
        self.subject_labels = [int(np.asarray(labels[int(index)])[0]) for index in subject_indices]
        self.subject_ids = [int(index) for index in subject_indices]

    def __len__(self):
        return len(self.subject_ids)

    def __getitem__(self, index):
        return self.subject_data[index], self.subject_labels[index], self.subject_ids[index]


def pad_collate_fn(batch):
    bags, labels, subject_ids = zip(*batch)
    max_length = max(bag.shape[0] for bag in bags)
    channels, times = bags[0].shape[-2:]
    x = np.zeros((len(bags), max_length, 1, channels, times), dtype=np.float32)
    mask = np.zeros((len(bags), max_length), dtype=bool)
    for index, bag in enumerate(bags):
        length = bag.shape[0]
        x[index, :length] = bag
        mask[index, :length] = True
    return (
        torch.from_numpy(x),
        torch.tensor(labels, dtype=torch.long),
        torch.from_numpy(mask),
        torch.tensor(subject_ids, dtype=torch.long),
    )


def build_loader(dataset, batch_size, shuffle, num_workers):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=pad_collate_fn,
        persistent_workers=num_workers > 0,
    )


def normalize_subject_splits(train_idx, val_idx, test_idx, data, norm_mode, logger=None):
    start_time = time.perf_counter()
    train_x = np.concatenate([
        np.asarray(data[index], dtype=np.float32)[:, None] for index in train_idx
    ])
    val_x = np.concatenate([
        np.asarray(data[index], dtype=np.float32)[:, None] for index in val_idx
    ])
    test_x = np.concatenate([
        np.asarray(data[index], dtype=np.float32)[:, None] for index in test_idx
    ])
    if norm_mode == 'Z_Score':
        train_x, val_x, test_x = zscore_with_train_stats(train_x, val_x, test_x)
    if logger is not None:
        logger.info(f'Normalization time: {time.perf_counter() - start_time:.2f}s')

    def restore_subjects(indices, array):
        result = {}
        offset = 0
        for index in indices:
            length = data[index].shape[0]
            result[int(index)] = array[offset:offset + length, 0]
            offset += length
        return result

    return (
        restore_subjects(train_idx, train_x),
        restore_subjects(val_idx, val_x),
        restore_subjects(test_idx, test_x),
    )


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = total_correct = total_num = 0
    predictions, targets = [], []
    for x, y, mask, _ in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        logits = model(x, mask)['bag_logits']
        total_loss += criterion(logits, y).item()
        preds = logits.argmax(dim=1)
        total_correct += (preds == y).sum().item()
        total_num += y.size(0)
        predictions.append(preds.cpu().numpy())
        targets.append(y.cpu().numpy())
    predictions = np.concatenate(predictions)
    targets = np.concatenate(targets)
    return {
        'loss': total_loss / max(len(loader), 1),
        'acc': total_correct / max(total_num, 1),
        'f1': f1_score(targets, predictions, average='weighted'),
    }


def selection_burn_in(dataset):
    return {'ADFTD': 10, 'Rockhill2021': 15}.get(dataset, 0)


def main():
    args = parse_args()
    with open(args.config, encoding='utf-8') as handle:
        config = yaml.safe_load(handle)
    for key, value in [('seed', args.seed), ('batch_size', args.batch_size),
                       ('lr', args.lr), ('epochs', args.epochs)]:
        if value is not None:
            config['train'][key] = value

    set_seed(config['train']['seed'])
    device = torch.device(f'cuda:{args.device}' if torch.cuda.is_available() else 'cpu')
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    logger = setup_logger(
        f'{args.mil}_seed_{config["train"]["seed"]}_{timestamp}',
        f'./logs/{config["model"]["name"]}/{args.dataset}/{args.mil}',
        overwrite=True,
    )

    data, labels, n_class, n_channels, n_times = load_data(
        args.dataset, lmdb_root=args.lmdb_root, lmdb_path=args.lmdb_path
    )
    folds = build_subject_folds(
        args.dataset, len(data), config['train']['seed'], args.fold, labels=labels
    )
    temporary = SubjectMILModel(
        build_model(config['model'], n_class, n_channels, n_times, device),
        config['model']['name'], args.mil, n_class, n_channels, n_times, device,
    ).to(device)
    logger.info(
        f'Method: {args.mil} | Model: {config["model"]["name"]} | Dataset: {args.dataset} | '
        f'Folds: {resolve_fold_num(args.dataset, args.fold)} | Seed: {config["train"]["seed"]} | '
        f'Parameters: {count_trainable_parameters(temporary):,}'
    )
    del temporary

    accuracies, f1_scores = [], []
    for test_fold_id in range(len(folds)):
        train_idx, val_idx, test_idx = split_train_val_test_subjects(
            folds, test_fold_id, config['train']['seed']
        )
        train_data, val_data, test_data = normalize_subject_splits(
            train_idx, val_idx, test_idx, data, config['train'].get('norm'), logger
        )
        train_loader = build_loader(
            SubjectBagDataset(train_data, labels, train_idx), config['train']['batch_size'], True, 2
        )
        val_loader = build_loader(
            SubjectBagDataset(val_data, labels, val_idx), config['train']['batch_size'], False, 1
        )
        test_loader = build_loader(
            SubjectBagDataset(test_data, labels, test_idx), config['train']['batch_size'], False, 1
        )

        model = SubjectMILModel(
            build_model(config['model'], n_class, n_channels, n_times, device),
            config['model']['name'], args.mil, n_class, n_channels, n_times, device,
        ).to(device)
        criterion = torch.nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config['train']['lr'],
            weight_decay=config['train']['weight_decay'],
        )
        best_state = None
        best_val_acc = -1.0
        best_val_loss = float('inf')
        best_epoch = 0

        for epoch in range(config['train']['epochs']):
            model.train()
            running_loss = running_correct = running_num = 0
            for x, y, mask, _ in train_loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                mask = mask.to(device, non_blocking=True)
                optimizer.zero_grad()
                logits = model(x, mask)['bag_logits']
                loss = criterion(logits, y)
                loss.backward()
                optimizer.step()
                running_loss += loss.item()
                running_correct += (logits.argmax(dim=1) == y).sum().item()
                running_num += y.size(0)

            validation = evaluate(model, val_loader, criterion, device)
            if epoch >= selection_burn_in(args.dataset) and (
                validation['acc'] > best_val_acc
                or (validation['acc'] == best_val_acc and validation['loss'] < best_val_loss)
            ):
                best_state = copy.deepcopy(model.state_dict())
                best_val_acc = validation['acc']
                best_val_loss = validation['loss']
                best_epoch = epoch + 1
            logger.info(
                f'Fold {test_fold_id + 1} | Epoch {epoch + 1}/{config["train"]["epochs"]} | '
                f'train loss {running_loss / max(len(train_loader), 1):.4f} | '
                f'train acc {running_correct / max(running_num, 1):.4f} | '
                f'val loss {validation["loss"]:.4f} | val acc {validation["acc"]:.4f}'
            )

        if best_state is None:
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = config['train']['epochs']
        model.load_state_dict(best_state)
        result = evaluate(model, test_loader, criterion, device)
        accuracies.append(result['acc'])
        f1_scores.append(result['f1'])
        logger.info(
            f'Fold {test_fold_id + 1} | Best epoch {best_epoch} | '
            f'Acc {result["acc"]:.4f} | F1 {result["f1"]:.4f}'
        )

    logger.info(
        f'Overall: Acc = {100 * np.mean(accuracies):.2f} ± {100 * np.std(accuracies):.2f}, '
        f'F1 = {100 * np.mean(f1_scores):.2f} ± {100 * np.std(f1_scores):.2f}'
    )


if __name__ == '__main__':
    main()
