"""CIFAR-10 固定划分、确定性每轮顺序与 DataLoader 构建。"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader, Dataset, Subset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (BATCH_SIZE, CONFIG_DIR, DATA_DIR, METRICS_DIR, NUM_WORKERS,
                    PIN_MEMORY, SPLIT_SEED, TRAIN_SIZE, VAL_SIZE)


def get_split_indices():
    """固定种子 20261226 划分 45000 训练 / 5000 验证，索引持久化复用。"""
    npz_path = DATA_DIR / "split_indices.npz"
    json_path = CONFIG_DIR / "split_indices.json"
    if npz_path.is_file():
        z = np.load(npz_path)
        train_idx, val_idx = z["train_idx"], z["val_idx"]
        source = "loaded_existing"
    else:
        rng = np.random.default_rng(SPLIT_SEED)
        perm = rng.permutation(50000)
        train_idx = perm[:TRAIN_SIZE].astype(np.int64)
        val_idx = perm[TRAIN_SIZE:TRAIN_SIZE + VAL_SIZE].astype(np.int64)
        np.savez_compressed(npz_path, train_idx=train_idx, val_idx=val_idx)
        source = "generated"
    if not json_path.is_file():
        json_path.write_text(json.dumps({
            "split_seed": SPLIT_SEED,
            "method": "numpy.random.default_rng(20261226).permutation(50000)[:45000] / [45000:50000]",
            "train_size": int(len(train_idx)),
            "val_size": int(len(val_idx)),
            "test_size": 10000,
            "train_idx_head": train_idx[:20].tolist(),
            "val_idx_head": val_idx[:20].tolist(),
            "source": source,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
    return train_idx, val_idx


class CifarTensorDataset(Dataset):
    """将 torchvision CIFAR10 的原始 uint8 HWC 数组转为 Float32 CHW [0,1]。"""

    def __init__(self, raw_dataset, indices=None):
        self.data = raw_dataset.data  # uint8 [N,32,32,3]
        self.targets = np.asarray(raw_dataset.targets, dtype=np.int64)
        self.indices = np.asarray(indices, dtype=np.int64) if indices is not None else None
        self.classes = raw_dataset.classes

    def __len__(self):
        return len(self.indices) if self.indices is not None else len(self.data)

    def __getitem__(self, i):
        idx = int(self.indices[i]) if self.indices is not None else int(i)
        arr = self.data[idx].transpose(2, 0, 1)  # HWC -> CHW
        x = torch.from_numpy(arr.copy()).float().div_(255.0)  # Float32, 0~1
        y = int(self.targets[idx])
        return x, y


def worker_init_fn(worker_id):
    seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(seed)
    import random
    random.seed(seed)


def build_datasets():
    raw_train = torchvision.datasets.CIFAR10(root=str(DATA_DIR), train=True, download=False)
    raw_test = torchvision.datasets.CIFAR10(root=str(DATA_DIR), train=False, download=False)
    train_idx, val_idx = get_split_indices()
    return (CifarTensorDataset(raw_train, train_idx),
            CifarTensorDataset(raw_train, val_idx),
            CifarTensorDataset(raw_test, None),
            train_idx, val_idx)


def make_epoch_train_loader(train_ds, seed, epoch, batch_size=BATCH_SIZE,
                            num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY):
    """固定每个种子的训练数据顺序：RandomState(seed*1000+epoch).permutation。"""
    order = np.random.RandomState(seed * 1000 + epoch).permutation(len(train_ds))
    g = torch.Generator()
    g.manual_seed(seed * 1000 + epoch)
    return DataLoader(
        train_ds, batch_size=batch_size, sampler=order.tolist(),
        num_workers=num_workers, pin_memory=pin_memory,
        worker_init_fn=worker_init_fn, generator=g,
        drop_last=False, persistent_workers=False,
    )


def make_eval_loader(ds, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY):
    return DataLoader(
        ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory,
        worker_init_fn=worker_init_fn, drop_last=False,
    )
