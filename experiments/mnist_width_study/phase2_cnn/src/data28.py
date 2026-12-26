"""加载 MNIST 并保持 28x28 形状，划分与第一阶段完全一致。

第一阶段用的是 SPLIT_SEED=20260101 打乱 60000 张后取前 50000 训练、接着 10000 验证，
官方 10000 测试集不参与任何选择。这里复用同一套索引，保证两阶段可以逐图对比。
"""

import numpy as np

import config as C


def read_idx(path):
    with open(path, "rb") as f:
        magic = int.from_bytes(f.read(4), "big")
        ndim = magic & 0xFF
        dims = [int.from_bytes(f.read(4), "big") for _ in range(ndim)]
        buf = np.frombuffer(f.read(), dtype=np.uint8)
    return buf.reshape(dims)


def load():
    """返回 (Xtr, ytr, Xva, yva, Xte, yte)，X 形状 (N,1,28,28) float32，值域 [0,1]。"""
    Xtr = read_idx(C.DATA_RAW / "train-images-idx3-ubyte")   # (60000,28,28)
    ytr = read_idx(C.DATA_RAW / "train-labels-idx1-ubyte")
    Xte = read_idx(C.DATA_RAW / "t10k-images-idx3-ubyte")
    yte = read_idx(C.DATA_RAW / "t10k-labels-idx1-ubyte")

    rng = np.random.default_rng(C.SPLIT_SEED)
    perm = rng.permutation(len(Xtr))
    tr, va = perm[:C.N_TRAIN], perm[C.N_TRAIN:C.N_TRAIN + C.N_VAL]

    def prep(X):
        # (N,28,28) -> (N,1,28,28)，并除 255
        return (X[:, None, :, :].astype(np.float32) / np.float32(255.0))

    return (prep(Xtr[tr]), ytr[tr].astype(np.int64),
            prep(Xtr[va]), ytr[va].astype(np.int64),
            prep(Xte), yte.astype(np.int64))


if __name__ == "__main__":
    Xtr, ytr, Xva, yva, Xte, yte = load()
    print("train", Xtr.shape, Xtr.dtype, float(Xtr.min()), float(Xtr.max()))
    print("val  ", Xva.shape, "test", Xte.shape)
