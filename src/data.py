"""MNIST 读取与固定划分。

只做三件事：读 IDX、按固定种子切 50000/10000、把像素缩到 [0,1] 的 float32。
划分与训练种子无关，因此 9 个宽度、3 个种子看到的是同一份数据。
"""

import numpy as np

from config import DATA_RAW, N_TRAIN, N_VAL, SPLIT_SEED


def read_idx(path) -> np.ndarray:
    with open(path, "rb") as f:
        magic = int.from_bytes(f.read(4), "big")
        ndim = magic & 0xFF
        dims = [int.from_bytes(f.read(4), "big") for _ in range(ndim)]
        buf = np.frombuffer(f.read(), dtype=np.uint8)
    return buf.reshape(dims)


def load_raw():
    Xtr = read_idx(DATA_RAW / "train-images-idx3-ubyte")   # (60000,28,28) uint8
    ytr = read_idx(DATA_RAW / "train-labels-idx1-ubyte")   # (60000,)     uint8
    Xte = read_idx(DATA_RAW / "t10k-images-idx3-ubyte")    # (10000,28,28)
    yte = read_idx(DATA_RAW / "t10k-labels-idx1-ubyte")
    return Xtr, ytr, Xte, yte


def load():
    """返回 (Xtr, ytr, Xva, yva, Xte, yte)，图像已展平为 (N,784) float32，值域 [0,1]。"""
    Xtr, ytr, Xte, yte = load_raw()

    rng = np.random.default_rng(SPLIT_SEED)
    perm = rng.permutation(len(Xtr))
    tr_idx, va_idx = perm[:N_TRAIN], perm[N_TRAIN : N_TRAIN + N_VAL]

    def flat(X):
        return (X.reshape(len(X), -1).astype(np.float32) / np.float32(255.0))

    return (flat(Xtr[tr_idx]), ytr[tr_idx].astype(np.int64),
            flat(Xtr[va_idx]), ytr[va_idx].astype(np.int64),
            flat(Xte), yte.astype(np.int64))


if __name__ == "__main__":
    Xtr, ytr, Xva, yva, Xte, yte = load()
    print("train", Xtr.shape, Xtr.dtype, Xtr.min(), Xtr.max())
    print("val  ", Xva.shape, "test ", Xte.shape)
    for name, y in (("train", ytr), ("val", yva), ("test", yte)):
        cnt = np.bincount(y, minlength=10)
        print(f"{name} 类别分布 {cnt.tolist()}  合计 {cnt.sum()}")
