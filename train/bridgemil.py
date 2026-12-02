import argparse
import copy
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.load_data import load_data
from utils.load_model import build_model
from utils.mil import BackboneEncoder, SubjectMILModel, infer_embedding_dim
from utils.util import (
    build_subject_folds,
    resolve_fold_num,
    set_seed,
    setup_logger,
    split_train_val_test_subjects,
)
from end_to_end_mil import (
    SubjectBagDataset,
    build_loader,
    count_trainable_parameters,
    evaluate,
    normalize_subject_splits,
)


PIPELINE_KEY = 'bridgemil'
PIPELINE_DESCRIPTION = 'BridgeMIL'
STAGE1_DESCRIPTION = 'nearby-instance and within-subject sub-bag alignment'


def configure_parser(parser):
    return None


def parse_args():
    parser = argparse.ArgumentParser(description='BridgeMIL training.')
    parser.add_argument('--config', required=True)
    parser.add_argument('--dataset', required=True, choices=['ADFTD', 'Mumtaz2017', 'Rockhill2021'])
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--fold', type=int)
    parser.add_argument('--lmdb-root', default='./data')
    parser.add_argument('--lmdb-path')

    parser.add_argument('--ssl-lr', type=float, default=1e-3)
    parser.add_argument('--ssl-epochs', type=int, default=50)
    parser.add_argument('--ssl-warmup-epochs', type=int, default=5)
    parser.add_argument('--ssl-batch-size', type=int, default=512)
    parser.add_argument('--ssl-nearby-max-offset', type=int, default=2)
    parser.add_argument('--ssl-subbag-size', type=int, default=8)
    parser.add_argument('--ssl-hidden-dim', type=int, default=256)
    parser.add_argument('--ssl-proj-dim', type=int, default=128)
    parser.add_argument('--ssl-sim-coef', type=float, default=25.0)
    parser.add_argument('--ssl-var-coef', type=float, default=25.0)
    parser.add_argument('--ssl-cov-coef', type=float, default=1.0)
    parser.add_argument('--ssl-std-target', type=float, default=1.0)
    parser.add_argument('--ssl-eps', type=float, default=1e-4)

    parser.add_argument('--mil-lr', type=float, default=5e-4)
    parser.add_argument('--enc-lr', type=float, default=1e-4)
    parser.add_argument('--mil-epochs', type=int, default=100)
    parser.add_argument('--mil-warmup-epochs', type=int, default=5)
    parser.add_argument('--stage2-freeze-encoder-epochs', type=int, default=5)
    parser.add_argument('--mil-batch-size', type=int, default=8)
    parser.add_argument('--retain-lambda', type=float, default=1e-5)
    parser.add_argument('--retain-max-instances', type=int, default=512)

    configure_parser(parser)
    args = parser.parse_args()
    args.mil = 'attention'
    return args


class ProjectionHead(torch.nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 256, out_dim: int = 128):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(in_dim, hidden_dim),
            torch.nn.LayerNorm(hidden_dim),
            torch.nn.ELU(),
            torch.nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        return self.net(x)


def off_diagonal(matrix: torch.Tensor):
    size = matrix.shape[0]
    return matrix.flatten()[:-1].view(size - 1, size + 1)[:, 1:].flatten()


def variance_covariance_regularized_loss(
    z1, z2, sim_coef=25.0, var_coef=25.0, cov_coef=1.0, std_target=1.0, eps=1e-4
):
    similarity = F.mse_loss(z1, z2)
    std1 = torch.sqrt(z1.var(dim=0, unbiased=False) + eps)
    std2 = torch.sqrt(z2.var(dim=0, unbiased=False) + eps)
    variance = F.relu(std_target - std1).mean() + F.relu(std_target - std2).mean()

    if z1.size(0) <= 1:
        covariance = z1.new_tensor(0.0)
    else:
        centered1 = z1 - z1.mean(dim=0)
        centered2 = z2 - z2.mean(dim=0)
        covariance1 = centered1.T @ centered1 / (z1.size(0) - 1)
        covariance2 = centered2.T @ centered2 / (z2.size(0) - 1)
        covariance = (
            off_diagonal(covariance1).pow(2).sum()
            + off_diagonal(covariance2).pow(2).sum()
        ) / z1.size(1)

    loss = sim_coef * similarity + var_coef * variance + cov_coef * covariance
    return loss, {
        'invariance': similarity.detach(),
        'variance': variance.detach(),
        'covariance': covariance.detach(),
    }


def build_warmup_cosine_scheduler(optimizer, total_epochs: int, warmup_epochs: int):
    total_epochs = max(int(total_epochs), 1)
    warmup_epochs = max(int(warmup_epochs), 0)

    def lr_lambda(epoch):
        current = epoch + 1
        if warmup_epochs and current <= warmup_epochs:
            return current / warmup_epochs
        decay_epochs = max(total_epochs - warmup_epochs, 1)
        progress = min(max(current - warmup_epochs, 0) / decay_epochs, 1.0)
        return 0.5 * (1.0 + np.cos(np.pi * progress))

    return LambdaLR(optimizer, lr_lambda=lr_lambda)



def build_instance_loader(data_dict, labels, subject_indices, batch_size, shuffle=True,
                          num_workers=2):
    x = np.concatenate([
        np.asarray(data_dict[int(index)], dtype=np.float32)[:, None]
        for index in subject_indices
    ])
    y = np.concatenate([
        np.full(len(data_dict[int(index)]), int(np.asarray(labels[int(index)])[0]), dtype=np.int64)
        for index in subject_indices
    ])
    dataset = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )


def _instance_tensor(items, device):
    return torch.tensor(np.stack(items), dtype=torch.float32, device=device).unsqueeze(1)


def _subbag_tensor(items, device):
    return torch.tensor(np.stack(items), dtype=torch.float32, device=device).unsqueeze(2)


def sample_nearby_instances(data_dict, subject_indices, batch_size, device, max_offset):
    first, second = [], []
    valid_subjects = [int(index) for index in subject_indices if len(data_dict[int(index)])]
    for _ in range(batch_size):
        subject = random.choice(valid_subjects)
        windows = data_dict[subject]
        first_index = random.randrange(len(windows))
        if len(windows) == 1:
            second_index = first_index
        else:
            offset = random.randint(-max_offset, max_offset)
            offset = 1 if offset == 0 else offset
            second_index = min(max(first_index + offset, 0), len(windows) - 1)
        first.append(windows[first_index])
        second.append(windows[second_index])
    return _instance_tensor(first, device), _instance_tensor(second, device)


def sample_within_subject_subbags(data_dict, subject_indices, batch_size, subbag_size, device):
    first, second = [], []
    valid_subjects = [int(index) for index in subject_indices if len(data_dict[int(index)])]
    subbag_size = max(1, int(subbag_size))
    for _ in range(batch_size):
        subject = random.choice(valid_subjects)
        windows = data_dict[subject]
        replace = len(windows) < subbag_size
        first.append(windows[np.random.choice(len(windows), subbag_size, replace=replace)])
        second.append(windows[np.random.choice(len(windows), subbag_size, replace=replace)])
    return _subbag_tensor(first, device), _subbag_tensor(second, device)


def project_pair(encoder, projector, x):
    if x.ndim == 5:
        batch_size, subbag_size = x.shape[:2]
        projected = projector(encoder(x.reshape(batch_size * subbag_size, *x.shape[2:])))
        return projected.reshape(batch_size, subbag_size, -1).mean(dim=1)
    return projector(encoder(x))


def pair_loss(encoder, projector, first, second, args):
    return variance_covariance_regularized_loss(
        project_pair(encoder, projector, first),
        project_pair(encoder, projector, second),
        sim_coef=args.ssl_sim_coef,
        var_coef=args.ssl_var_coef,
        cov_coef=args.ssl_cov_coef,
        std_target=args.ssl_std_target,
        eps=args.ssl_eps,
    )


def train_bridge_stage1(backbone, train_loader, train_data, train_idx, args, config,
                        n_channels, n_times, device, logger, fold_id):
    encoder = BackboneEncoder(backbone, config['model']['name']).to(device)
    embedding_dim = infer_embedding_dim(
        backbone, config['model']['name'], n_channels, n_times, device
    )
    projector = ProjectionHead(
        embedding_dim, args.ssl_hidden_dim, args.ssl_proj_dim
    ).to(device)
    optimizer = torch.optim.AdamW(
        list(encoder.parameters()) + list(projector.parameters()),
        lr=args.ssl_lr,
        weight_decay=config['train']['weight_decay'],
    )
    scheduler = build_warmup_cosine_scheduler(
        optimizer, args.ssl_epochs, args.ssl_warmup_epochs
    )
    for epoch in range(args.ssl_epochs):
        encoder.train()
        projector.train()
        sums = {'loss': 0.0, 'invariance': 0.0, 'variance': 0.0, 'covariance': 0.0}
        for x, _ in train_loader:
            batch_size = x.size(0)
            pairs = [
                sample_nearby_instances(
                    train_data, train_idx, batch_size, device, args.ssl_nearby_max_offset
                ),
                sample_within_subject_subbags(
                    train_data, train_idx, batch_size, args.ssl_subbag_size, device
                ),
            ]

            components = [pair_loss(encoder, projector, first, second, args) for first, second in pairs]
            loss = sum(item[0] for item in components) / len(components)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            sums['loss'] += loss.item()
            for key in ('invariance', 'variance', 'covariance'):
                sums[key] += sum(item[1][key].item() for item in components) / len(components)

        denominator = max(len(train_loader), 1)
        logger.info(
            f'Fold {fold_id} | Stage 1 | Epoch {epoch + 1}/{args.ssl_epochs} | '
            f'loss {sums["loss"] / denominator:.4f} | '
            f'invariance {sums["invariance"] / denominator:.4f} | '
            f'variance {sums["variance"] / denominator:.4f} | '
            f'covariance {sums["covariance"] / denominator:.4f}'
        )
        scheduler.step()


train_stage1 = train_bridge_stage1


def instance_feature_retention(current_encoder, reference_encoder, x, mask, max_instances=512):
    flat_x = x.reshape(-1, *x.shape[2:])
    valid_x = flat_x[mask.reshape(-1).bool()]
    if valid_x.numel() == 0:
        return x.new_tensor(0.0)
    if max_instances > 0 and valid_x.size(0) > max_instances:
        indices = torch.randperm(valid_x.size(0), device=valid_x.device)[:max_instances]
        valid_x = valid_x[indices]
    current_features = current_encoder(valid_x)
    with torch.no_grad():
        reference_features = reference_encoder(valid_x)
    return F.mse_loss(current_features, reference_features)


def build_reference_encoder(pretrained_state, config, n_class, n_channels, n_times, device):
    backbone = build_model(config['model'], n_class, n_channels, n_times, device)
    backbone.load_state_dict(pretrained_state)
    encoder = BackboneEncoder(backbone, config['model']['name']).to(device)
    encoder.eval()
    for parameter in encoder.parameters():
        parameter.requires_grad = False
    return encoder


def set_trainable(module, trainable):
    for parameter in module.parameters():
        parameter.requires_grad = trainable


def selection_burn_in(dataset):
    return {'ADFTD': 10, 'Rockhill2021': 15}.get(dataset, 0)


def log_run_info(logger, args, config, n_class, n_channels, n_times, parameter_count):
    logger.info(
        f'Method: {PIPELINE_DESCRIPTION} | Model: {config["model"]["name"]} | '
        f'Dataset: {args.dataset} | Folds: {resolve_fold_num(args.dataset, args.fold)} | '
        f'Seed: {config["train"]["seed"]} | Parameters: {parameter_count:,}'
    )
    logger.info(
        f'Stage 1: {STAGE1_DESCRIPTION} | epochs {args.ssl_epochs} | batch {args.ssl_batch_size} | '
        f'lr {args.ssl_lr}'
    )
    logger.info(
        f'Stage 2: Attention MIL | epochs {args.mil_epochs} | batch {args.mil_batch_size} | '
        f'encoder lr {args.enc_lr} | head lr {args.mil_lr} | '
        f'instance-retention lambda {args.retain_lambda}'
    )
    logger.info(f'Input: {n_class} classes | {n_channels} channels | {n_times} samples')


def main():
    args = parse_args()
    with open(args.config, encoding='utf-8') as handle:
        config = yaml.safe_load(handle)
    if args.seed is not None:
        config['train']['seed'] = args.seed

    set_seed(config['train']['seed'])
    device = torch.device(f'cuda:{args.device}' if torch.cuda.is_available() else 'cpu')
    timestamp = time.strftime('%Y%m%d_%H%M%S')
    logger = setup_logger(
        f'{PIPELINE_KEY}_seed_{config["train"]["seed"]}_{timestamp}',
        f'./logs/{config["model"]["name"]}/{args.dataset}/{PIPELINE_KEY}',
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
        config['model']['name'], 'attention', n_class, n_channels, n_times, device,
    ).to(device)
    log_run_info(
        logger, args, config, n_class, n_channels, n_times,
        count_trainable_parameters(temporary),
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
            SubjectBagDataset(train_data, labels, train_idx), args.mil_batch_size, True, 2
        )
        val_loader = build_loader(
            SubjectBagDataset(val_data, labels, val_idx), args.mil_batch_size, False, 1
        )
        test_loader = build_loader(
            SubjectBagDataset(test_data, labels, test_idx), args.mil_batch_size, False, 1
        )
        stage1_loader = build_instance_loader(
            train_data, labels, train_idx, args.ssl_batch_size, shuffle=True
        )
        criterion = torch.nn.CrossEntropyLoss()

        backbone = build_model(config['model'], n_class, n_channels, n_times, device)
        train_stage1(
            backbone, stage1_loader, train_data, train_idx, args, config,
            n_channels, n_times, device, logger, test_fold_id + 1,
        )
        pretrained_state = copy.deepcopy(backbone.state_dict())

        backbone = build_model(config['model'], n_class, n_channels, n_times, device)
        backbone.load_state_dict(pretrained_state)
        model = SubjectMILModel(
            backbone, config['model']['name'], 'attention',
            n_class, n_channels, n_times, device,
        ).to(device)
        reference_encoder = build_reference_encoder(
            pretrained_state, config, n_class, n_channels, n_times, device
        )
        optimizer = torch.optim.AdamW(
            [
                {'params': model.encoder.parameters(), 'lr': args.enc_lr},
                {'params': model.pooling.parameters(), 'lr': args.mil_lr},
            ],
            weight_decay=config['train']['weight_decay'],
        )
        scheduler = build_warmup_cosine_scheduler(
            optimizer, args.mil_epochs, args.mil_warmup_epochs
        )
        best_state = None
        best_val_acc = -1.0
        best_val_loss = float('inf')
        best_epoch = 0

        for epoch in range(args.mil_epochs):
            encoder_frozen = epoch < args.stage2_freeze_encoder_epochs
            set_trainable(model.encoder, not encoder_frozen)
            model.train()
            if encoder_frozen:
                model.encoder.eval()
            reference_encoder.eval()
            totals = {'loss': 0.0, 'classification': 0.0, 'retention': 0.0,
                      'correct': 0, 'count': 0}

            for x, y, mask, _ in train_loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                mask = mask.to(device, non_blocking=True)
                logits = model(x, mask)['bag_logits']
                classification_loss = criterion(logits, y)
                retention_loss = instance_feature_retention(
                    model.encoder, reference_encoder, x, mask, args.retain_max_instances
                ) if args.retain_lambda > 0 else x.new_tensor(0.0)
                loss = classification_loss + args.retain_lambda * retention_loss
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                totals['loss'] += loss.item()
                totals['classification'] += classification_loss.item()
                totals['retention'] += retention_loss.item()
                totals['correct'] += (logits.argmax(dim=1) == y).sum().item()
                totals['count'] += y.size(0)

            validation = evaluate(model, val_loader, criterion, device)
            if epoch >= selection_burn_in(args.dataset) and (
                validation['acc'] > best_val_acc
                or (validation['acc'] == best_val_acc and validation['loss'] < best_val_loss)
            ):
                best_state = copy.deepcopy(model.state_dict())
                best_val_acc = validation['acc']
                best_val_loss = validation['loss']
                best_epoch = epoch + 1

            denominator = max(len(train_loader), 1)
            logger.info(
                f'Fold {test_fold_id + 1} | Stage 2 | Epoch {epoch + 1}/{args.mil_epochs} | '
                f'loss {totals["loss"] / denominator:.4f} | '
                f'classification {totals["classification"] / denominator:.4f} | '
                f'retention {totals["retention"] / denominator:.4f} | '
                f'train acc {totals["correct"] / max(totals["count"], 1):.4f} | '
                f'val acc {validation["acc"]:.4f}'
            )
            scheduler.step()

        if best_state is None:
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = args.mil_epochs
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
