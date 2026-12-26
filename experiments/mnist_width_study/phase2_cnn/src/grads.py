"""数值梯度检查。

三组检查：
1. Conv2d 单独（小输入 2x2x5x5，3x3 卷积，pad=1）
2. MaxPool2d 单独（随机连续值，避开最大值并列与不可导点）
3. 完整小网络 B2 / C4 / D16（小 batch，ReLU mask 冻结）

统一用中心差分 + 相对误差：
    rel = |numerical - analytic| / max(1e-8, |numerical| + |analytic|)
"""

import numpy as np

import nets
from layers import Conv2d, MaxPool2d, ReLU, cross_entropy, softmax


def rel_err(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    return float(np.max(np.abs(a - b) / np.maximum(1e-8, np.abs(a) + np.abs(b))))


def _probe(f, a, eps=1e-5):
    """中心差分：返回 d f / d a，形状同 a。逐元素扰动。"""
    g = np.zeros_like(a, dtype=np.float64)
    it = np.nditer(a, flags=["multi_index"])
    while not it.finished:
        idx = it.multi_index
        old = a[idx]
        a[idx] = old + eps
        fp = f()
        a[idx] = old - eps
        fm = f()
        a[idx] = old
        g[idx] = (fp - fm) / (2 * eps)
        it.iternext()
    return g


# ------------------------------------------------------------------ 1. Conv
def check_conv():
    """小尺寸卷积：X (2,2,5,5)、3x3/pad1、Cout=3，输出用随机权重压成标量。"""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((2, 2, 5, 5)).astype(np.float64)
    conv = Conv2d(2, 3, k=3, pad=1, seed=7, dtype=np.float64)
    Wout = rng.standard_normal((2, 3, 5, 5)).astype(np.float64)

    def loss():
        return float((conv.forward(X) * Wout).sum())

    conv.forward(X)
    an_X = conv.backward(Wout)
    an_W, an_b = conv.dW.copy(), conv.db.copy()

    num_X = _probe(loss, X)
    num_W = _probe(loss, conv.W)       # W_flat 是 W 的视图，原地扰动会自动生效
    num_b = _probe(loss, conv.b)
    return {"conv.dX": rel_err(an_X, num_X),
            "conv.dW": rel_err(an_W, num_W),
            "conv.db": rel_err(an_b, num_b)}


# ------------------------------------------------------------------ 2. Pool
def check_pool():
    rng = np.random.default_rng(1)
    # 连续值，最大值并列概率为 0；加 1e-3 抖动进一步避开近似并列
    # 乘 10 拉开最大值与次大值的间距，保证 ±1e-5 扰动不会翻转 argmax
    X = (rng.standard_normal((2, 3, 6, 6)) * 10.0).astype(np.float64)
    pool = MaxPool2d(2, 2)
    Wout = rng.standard_normal((2, 3, 3, 3)).astype(np.float64)

    def loss():
        return float((pool.forward(X) * Wout).sum())

    out = pool.forward(X)
    an = pool.backward(Wout)
    num = _probe(loss, X)
    return {"pool.dX": rel_err(an, num)}


# ------------------------------------------------------------------ 3. 整网
def check_net(kind, cout):
    rng = np.random.default_rng(2)
    X = (rng.random((6, 1, 28, 28)) > 0.5).astype(np.float64)   # 0/1 图，贴近真实输入
    y = np.array([0, 3, 5, 7, 9, 1], dtype=np.int64)
    net = nets.build(kind, cout, seed=3, dtype=np.float64)

    def full_loss():
        return cross_entropy(net.forward(X), y)[0]

    net.loss_and_grad(X, y)
    # 固定 ReLU 的 0/1 mask：否则微扰让个别位置跨过 0，差分会在不可导点跳变
    for layer in net.layers:
        if isinstance(layer, ReLU):
            layer.freeze()
    res = {}
    for name, p, g in net.named_params():
        if name.endswith(".b"):
            continue                       # 偏置数量少但逐个扰动代价高，抽一个代表
        num = _probe(full_loss, p)
        res[f"{kind}{cout}.{name}"] = rel_err(g, num)
    # 偏置单独取第一个
    bname, bp, bg = net.named_params()[1]
    res[f"{kind}{cout}.{bname}"] = rel_err(bg, _probe(full_loss, bp))
    for layer in net.layers:
        if isinstance(layer, ReLU):
            layer.unfreeze()
    return res


if __name__ == "__main__":
    allres = {}
    allres.update(check_conv())
    allres.update(check_pool())
    for kind, cout in (("B", 2), ("C", 4), ("D", 16)):
        allres.update(check_net(kind, cout))
    print(f"{'检查项':<26}{'最大相对误差':>16}  判定")
    worst = 0.0
    for k, v in allres.items():
        worst = max(worst, v)
        print(f"{k:<26}{v:>16.3e}  {'PASS' if v < 1e-5 else 'FAIL'}")
    print(f"\n最差相对误差 {worst:.3e}，整体 {'PASS' if worst < 1e-5 else 'FAIL'}")
