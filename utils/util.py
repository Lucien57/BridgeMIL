import logging
import os
import random

import numpy as np
import torch


DATASETS = ('ADFTD', 'Mumtaz2017', 'Rockhill2021')


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def setup_logger(log_name: str, log_dir: str = './logs', overwrite: bool = False):
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f'{log_name}.log')
    logger = logging.getLogger(log_name)
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter('%(message)s')

    if overwrite and os.path.exists(log_path):
        os.remove(log_path)

    file_handler = logging.FileHandler(log_path, mode='a', encoding='utf-8')
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    logger.propagate = False
    return logger


def compute_class_weights(labels: np.ndarray, n_class: int, device=None):
    counts = np.bincount(labels.astype(int), minlength=n_class)
    total = counts.sum()
    weights = np.zeros(n_class, dtype=np.float32)
    valid = counts > 0
    weights[valid] = total / (n_class * counts[valid])
    tensor = torch.tensor(weights, dtype=torch.float32)
    return tensor.to(device) if device is not None else tensor


def get_class_names(dataset: str, n_class: int):
    names = {
        'ADFTD': ['HC', 'AD', 'FTD'],
        'Mumtaz2017': ['HC', 'MDD'],
        'Rockhill2021': ['HC', 'PD'],
    }.get(dataset, [f'Class_{i}' for i in range(n_class)])
    return names[:n_class]


def resolve_fold_num(dataset: str, fold: int | None = None) -> int:
    if fold is not None:
        return fold
    return 5 if dataset == 'Rockhill2021' else 10


def _stratified_folds(groups, fold_num: int, rng: np.random.RandomState):
    split_groups = []
    for group in groups:
        indices = np.asarray(group, dtype=int).copy()
        rng.shuffle(indices)
        split_groups.append(np.array_split(indices, fold_num))
    return [np.concatenate([parts[i] for parts in split_groups]) for i in range(fold_num)]


def build_subject_folds(dataset: str, n_subjects: int, seed: int, fold: int | None = None, labels=None):
    del labels
    if dataset not in DATASETS:
        raise ValueError(f'Unsupported dataset {dataset!r}. Choose from: {", ".join(DATASETS)}.')

    rng = np.random.RandomState(seed)
    fold_num = resolve_fold_num(dataset, fold)

    if dataset == 'ADFTD':
        groups = [
            np.arange(1, 37) - 1,
            np.arange(37, 66) - 1,
            np.arange(66, n_subjects + 1) - 1,
        ]
    elif dataset == 'Mumtaz2017':
        groups = [
            np.arange(1, 31) - 1,
            np.arange(31, n_subjects + 1) - 1,
        ]
    else:
        hc = np.array([1, 2, 4, 7, 8, 10, 17, 19, 20, 23, 24, 27, 28, 29, 30, 31]) - 1
        pd = np.array([3, 5, 6, 9, 11, 12, 13, 14, 15, 16, 18, 21, 22, 25, 26]) - 1
        groups = [hc, pd]

    folds = _stratified_folds(groups, fold_num, rng)
    return [np.asarray(item, dtype=int) for item in folds]


def split_train_val_test_subjects(folds, test_fold_id: int, seed: int):
    test_idx = folds[test_fold_id]
    val_fold_id = (test_fold_id + 1 + seed) % len(folds)
    if val_fold_id == test_fold_id:
        val_fold_id = (val_fold_id + 1) % len(folds)
    val_idx = folds[val_fold_id]
    train_idx = np.concatenate([
        folds[i] for i in range(len(folds)) if i not in (test_fold_id, val_fold_id)
    ])
    return train_idx.astype(int), val_idx.astype(int), test_idx.astype(int)


def zscore_with_train_stats(train_x, valid_x, test_x):
    mean = train_x.mean(axis=(0, 1, 3), keepdims=True)
    std = train_x.std(axis=(0, 1, 3), keepdims=True)
    std = np.where(std < 1e-8, 1.0, std)
    return (train_x - mean) / std, (valid_x - mean) / std, (test_x - mean) / std
