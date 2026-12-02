import os
import pickle

import numpy as np


DATASET_INFO = {
    'ADFTD': (3, 19),
    'Mumtaz2017': (2, 19),
    'Rockhill2021': (2, 32),
}


def _resolve_lmdb_path(dataset_name: str, lmdb_root: str | None, lmdb_path: str | None):
    if lmdb_path is not None:
        return lmdb_path
    return os.path.join(lmdb_root or './data', dataset_name)


def load_data(dataset_name: str, strategy: str = 'KFold', lmdb_root: str | None = None,
              lmdb_path: str | None = None):
    import lmdb

    if strategy != 'KFold':
        raise ValueError(f'Only KFold is supported, got {strategy!r}.')
    if dataset_name not in DATASET_INFO:
        raise ValueError(f'Unsupported dataset {dataset_name!r}.')

    path = _resolve_lmdb_path(dataset_name, lmdb_root, lmdb_path)
    env = lmdb.open(path, readonly=True, lock=False, readahead=True, meminit=False)
    subject_data: dict[int, list[np.ndarray]] = {}
    subject_labels: dict[int, list[int]] = {}

    with env.begin() as txn:
        keys_blob = txn.get(b'__keys__')
        if keys_blob is None:
            raise KeyError(f'LMDB at {path!r} does not contain __keys__.')
        for key in pickle.loads(keys_blob):
            item = pickle.loads(txn.get(key))
            subject = int(item['subject'])
            subject_data.setdefault(subject, []).append(
                np.asarray(item['data'], dtype=np.float32)
            )
            subject_labels.setdefault(subject, []).append(int(item['label']))
    env.close()

    subjects = sorted(subject_data)
    data = [np.stack(subject_data[s]).astype(np.float32, copy=False) for s in subjects]
    labels = [np.asarray(subject_labels[s], dtype=np.int64) for s in subjects]
    n_class, n_channels = DATASET_INFO[dataset_name]
    n_times = int(data[0].shape[-1])
    return data, labels, n_class, n_channels, n_times
