"""MNIST 加载，划分与前两阶段完全一致（SPLIT_SEED=20260101）。"""

import numpy as np
import torch

import config as C


def read_idx(path):
    with open(path, "rb") as f:
        magic = int.from_bytes(f.read(4), "big")
        ndim = magic & 0xFF
        dims = [int.from_bytes(f.read(4), "big") for _ in range(ndim)]
        buf = np.frombuffer(f.read(), dtype=np.uint8)
    return buf.reshape(dims)


def split_indices():
    Xtr = read_idx(C.DATA_RAW / "train-images-idx3-ubyte")
    rng = np.random.default_rng(C.SPLIT_SEED)
    perm = rng.permutation(len(Xtr))
    return perm[:C.N_TRAIN], perm[C.N_TRAIN:C.N_TRAIN + C.N_VAL]


def load_tensors():
    """返回 float32 张量：Xtr(N,1,28,28)/ytr，Xva/yva，Xte/yte（值域 [0,1]）。"""
    Xtr = read_idx(C.DATA_RAW / "train-images-idx3-ubyte")
    ytr = read_idx(C.DATA_RAW / "train-labels-idx1-ubyte")
    Xte = read_idx(C.DATA_RAW / "t10k-images-idx3-ubyte")
    yte = read_idx(C.DATA_RAW / "t10k-labels-idx1-ubyte")

    tr, va = split_indices()

    def prep(X):
        return torch.from_numpy(
            (X[:, None, :, :].astype(np.float32) / np.float32(C.PIXEL_SCALE)))

    return (prep(Xtr[tr]), torch.from_numpy(ytr[tr].astype(np.int64)),
            prep(Xtr[va]), torch.from_numpy(ytr[va].astype(np.int64)),
            prep(Xte), torch.from_numpy(yte.astype(np.int64)))


def epoch_perm(seed, epoch, n):
    """同一种子下所有模型共用的每轮样本顺序，只由 (seed, epoch) 决定。"""
    rs = np.random.RandomState(seed * 1000 + epoch)
    return rs.permutation(n)


def probe_indices():
    rng = np.random.default_rng(C.PROBE_SEED)
    return np.sort(rng.choice(C.N_TRAIN, C.PROBE_SIZE, replace=False))
