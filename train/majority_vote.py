import argparse
import copy
import os
import sys
import time

import numpy as np
import torch
import yaml
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.load_data import load_data
from utils.load_model import load_model
from utils.util import (
    build_subject_folds,
    get_class_names,
    resolve_fold_num,
    set_seed,
    setup_logger,
    split_train_val_test_subjects,
    zscore_with_train_stats,
)


def parse_args():
    parser = argparse.ArgumentParser(description='Instance classifier with subject-level majority voting.')
    parser.add_argument('--config', required=True)
    parser.add_argument('--dataset', required=True, choices=['ADFTD', 'Mumtaz2017', 'Rockhill2021'])
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--lr', type=float)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--fold', type=int)
    parser.add_argument('--lmdb-root', default='./data')
    parser.add_argument('--lmdb-path')
    return parser.parse_args()


def build_split_arrays(data, labels, subject_indices):
    x = np.concatenate([data[i] for i in subject_indices]).astype(np.float32)[:, None]
    y = np.concatenate([labels[i] for i in subject_indices]).astype(np.int64)
    subject_ids = np.concatenate([
        np.full(len(labels[i]), i, dtype=np.int64) for i in subject_indices
    ])
    return x, y, subject_ids


def build_loader(x, y, batch_size, shuffle, num_workers):
    dataset = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )


@torch.no_grad()
def predict_loader(model, loader, criterion, device):
    model.eval()
    total_loss = total_correct = total_num = 0
    probabilities, predictions, targets = [], [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        total_loss += criterion(logits, y).item()
        probs = torch.softmax(logits, dim=1)
        preds = logits.argmax(dim=1)
        total_correct += (preds == y).sum().item()
        total_num += y.size(0)
        probabilities.append(probs.cpu().numpy())
        predictions.append(preds.cpu().numpy())
        targets.append(y.cpu().numpy())
    predictions = np.concatenate(predictions)
    targets = np.concatenate(targets)
    return {
        'loss': total_loss / max(len(loader), 1),
        'acc': total_correct / max(total_num, 1),
        'f1': f1_score(targets, predictions, average='weighted'),
        'probs': np.concatenate(probabilities),
        'preds': predictions,
        'targets': targets,
    }


def subject_majority_vote(result, subject_ids, n_class):
    subject_predictions, subject_targets = [], []
    for subject_id in np.unique(subject_ids):
        selected = subject_ids == subject_id
        preds = result['preds'][selected]
        probs = result['probs'][selected]
        targets = result['targets'][selected]
        counts = np.bincount(preds, minlength=n_class)
        winners = np.flatnonzero(counts == counts.max())
        winner = int(winners[0]) if len(winners) == 1 else int(
            winners[np.argmax(probs.mean(axis=0)[winners])]
        )
        target = int(np.bincount(targets, minlength=n_class).argmax())
        subject_predictions.append(winner)
        subject_targets.append(target)
    subject_predictions = np.asarray(subject_predictions)
    subject_targets = np.asarray(subject_targets)
    return {
        'acc': float(np.mean(subject_predictions == subject_targets)),
        'f1': f1_score(subject_targets, subject_predictions, average='weighted'),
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
        f'majority_vote_seed_{config["train"]["seed"]}_{timestamp}',
        f'./logs/{config["model"]["name"]}/{args.dataset}/majority_vote',
        overwrite=True,
    )

    data, labels, n_class, n_channels, n_times = load_data(
        args.dataset, lmdb_root=args.lmdb_root, lmdb_path=args.lmdb_path
    )
    folds = build_subject_folds(
        args.dataset, len(data), config['train']['seed'], args.fold, labels=labels
    )
    logger.info(
        f'Method: Majority Vote | Model: {config["model"]["name"]} | Dataset: {args.dataset} | '
        f'Folds: {resolve_fold_num(args.dataset, args.fold)} | Seed: {config["train"]["seed"]}'
    )

    sample_acc, sample_f1, subject_acc, subject_f1 = [], [], [], []
    for test_fold_id in range(len(folds)):
        train_idx, val_idx, test_idx = split_train_val_test_subjects(
            folds, test_fold_id, config['train']['seed']
        )
        train_x, train_y, _ = build_split_arrays(data, labels, train_idx)
        val_x, val_y, _ = build_split_arrays(data, labels, val_idx)
        test_x, test_y, test_subject_ids = build_split_arrays(data, labels, test_idx)
        if config['train'].get('norm') == 'Z_Score':
            train_x, val_x, test_x = zscore_with_train_stats(train_x, val_x, test_x)

        train_loader = build_loader(train_x, train_y, config['train']['batch_size'], True, 4)
        val_loader = build_loader(val_x, val_y, config['train']['batch_size'], False, 2)
        test_loader = build_loader(test_x, test_y, config['train']['batch_size'], False, 2)
        model, criterion, optimizer = load_model(
            config['model'], config, n_class, n_channels, n_times, logger, device
        )

        best_state = None
        best_val_acc = -1.0
        best_val_loss = float('inf')
        best_epoch = 0
        for epoch in range(config['train']['epochs']):
            model.train()
            running_loss = running_correct = running_num = 0
            for x, y in train_loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                optimizer.zero_grad()
                logits = model(x)
                loss = criterion(logits, y)
                loss.backward()
                optimizer.step()
                running_loss += loss.item()
                running_correct += (logits.argmax(dim=1) == y).sum().item()
                running_num += y.size(0)

            validation = predict_loader(model, val_loader, criterion, device)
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
        result = predict_loader(model, test_loader, criterion, device)
        subject_result = subject_majority_vote(result, test_subject_ids, n_class)
        sample_acc.append(result['acc'])
        sample_f1.append(result['f1'])
        subject_acc.append(subject_result['acc'])
        subject_f1.append(subject_result['f1'])
        logger.info(
            f'Fold {test_fold_id + 1} | Best epoch {best_epoch} | '
            f'Subject Acc {subject_result["acc"]:.4f} | F1 {subject_result["f1"]:.4f}'
        )

    logger.info(
        f'Overall Subject: Acc = {100 * np.mean(subject_acc):.2f} ± {100 * np.std(subject_acc):.2f}, '
        f'F1 = {100 * np.mean(subject_f1):.2f} ± {100 * np.std(subject_f1):.2f}'
    )
    logger.info(
        f'Overall Instance: Acc = {100 * np.mean(sample_acc):.2f} ± {100 * np.std(sample_acc):.2f}, '
        f'F1 = {100 * np.mean(sample_f1):.2f} ± {100 * np.std(sample_f1):.2f}'
    )


if __name__ == '__main__':
    main()
