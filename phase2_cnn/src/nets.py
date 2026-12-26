"""把算子拼成 A/B/C/D 四组网络，并负责参数枚举、前向、反向、参数统计。

四组结构（都在 28x28 单通道输入上）：

A（历史 MLP，仅复用 checkpoint，不在这里重建）
   784 -> Linear(h) -> ReLU -> Linear(10)

B（极简 CNN，无池化）
   1x28x28 -> Conv(1,Cout,3,p=1) -> ReLU -> Flatten -> Linear(Cout*784, 10)

C（极简 CNN，2x2 最大池化）
   1x28x28 -> Conv(1,Cout,3,p=1) -> ReLU -> MaxPool2d(2) -> Flatten -> Linear(Cout*196, 10)

D（全局平均池化）
   1x28x28 -> Conv(1,Cout,3,p=1) -> ReLU -> GlobalAvgPool -> Linear(Cout, 10)
"""

import numpy as np

from layers import (Conv2d, Flatten, GlobalAvgPool, Linear, MaxPool2d, ReLU,
                    cross_entropy, softmax)


class Net:
    """顺序网络容器。

    layers 里每一项都必须实现 forward/backward；有参数的层带 .W/.b/.dW/.db。
    """

    def __init__(self, layers, name="net"):
        self.layers = layers
        self.name = name

    # ---------------------------------------------------------------- 前向
    def forward(self, X, cache=False):
        """返回 logits (B,10)。cache=True 时保留中间结果（训练反向需要）。"""
        if cache:
            self.inter = []          # 每层输入，用于调试与特征图提取
        h = X
        for layer in self.layers:
            if cache:
                self.inter.append(h)
            h = layer.forward(h)
        return h

    def backward(self, dlogits):
        g = dlogits
        for layer in reversed(self.layers):
            g = layer.backward(g)

    def predict_proba(self, X, batch=500):
        out = []
        for i in range(0, len(X), batch):
            out.append(softmax(self.forward(X[i:i + batch])))
        return np.concatenate(out, axis=0)

    def loss_and_grad(self, X, y):
        logits = self.forward(X, cache=True)
        loss, dlogits = cross_entropy(logits, y)
        self.backward(dlogits)
        return loss, softmax(logits)

    # ---------------------------------------------------------------- 参数
    def named_params(self):
        """返回 [(名字, 参数, 梯度)]，供 SGD 与断点保存使用。"""
        items, pi = [], 0
        for layer in self.layers:
            if isinstance(layer, Conv2d):
                items.append((f"conv{pi}.W", layer.W, layer.dW))
                items.append((f"conv{pi}.b", layer.b, layer.db))
                pi += 1
            elif isinstance(layer, Linear):
                items.append((f"fc{pi}.W", layer.W, layer.dW))
                items.append((f"fc{pi}.b", layer.b, layer.db))
                pi += 1
        return items

    def count_params(self):
        """(encoder, head, total)。encoder = 卷积层；head = 全连接层。"""
        enc = head = 0
        for layer in self.layers:
            if isinstance(layer, Conv2d):
                enc += layer.W.size + layer.b.size
            elif isinstance(layer, Linear):
                head += layer.W.size + layer.b.size
        return enc, head, enc + head


def build(kind, cout, seed=0, dtype=np.float32):
    """按组别构造网络。kind ∈ {'B','C','D'}，cout 为卷积核数量。

    dtype 默认 float32（训练用）；梯度检查时传 float64 以提高差分精度。
    """
    rng_seed = np.random.default_rng(seed).integers(0, 2**31 - 1)
    conv = Conv2d(1, cout, k=3, pad=1, seed=int(rng_seed), dtype=dtype)
    head_seed = int(rng_seed) + 1

    if kind == "B":
        # 不做池化：Flatten 后是 cout*28*28 维
        layers = [conv, ReLU(), Flatten(), Linear(cout * 28 * 28, 10, seed=head_seed, dtype=dtype)]
    elif kind == "C":
        # 2x2 池化：空间降到 14x14，Flatten 后 cout*14*14 维
        layers = [conv, ReLU(), MaxPool2d(2, 2), Flatten(), Linear(cout * 14 * 14, 10, seed=head_seed, dtype=dtype)]
    elif kind == "D":
        # 全局平均池化：每张特征图压成 1 个数，只有 cout 维
        layers = [conv, ReLU(), GlobalAvgPool(), Linear(cout, 10, seed=head_seed, dtype=dtype)]
    else:
        raise ValueError(kind)
    return Net(layers, name=f"{kind}{cout}")


def macs(kind, cout):
    """单张图片的乘加次数（MACs）。

    口径：只统计乘加，不统计偏置加法、池化比较、ReLU 比较。
    卷积 MACs = 输出位置数 × 每位置乘加次数 = (28*28) × (Cin*k*k)
    全连接 MACs = in × out
    """
    conv = 28 * 28 * (1 * 3 * 3) * cout
    if kind == "B":
        head = cout * 28 * 28 * 10
    elif kind == "C":
        head = cout * 14 * 14 * 10
    else:
        head = cout * 10
    return conv + head
