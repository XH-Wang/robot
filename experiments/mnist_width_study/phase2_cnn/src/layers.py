"""卷积网络的基础算子，全部纯 NumPy，手写前向与反向。

设计约束
--------
* 只用 stride=1 的卷积（本阶段全部实验都是 3x3 / stride 1 / padding 1）。
* 卷积走 Im2Col + BLAS 矩阵乘，避免逐像素 Python 循环。
* 每个算子的 forward 返回 (out, cache)，backward 吃 cache，参数单独暴露。
* 所有张量 float32，布局统一为 NCHW。

Shape 约定
----------
X      : (B, C, H, W)
W      : (Cout, Cin, k, k)
b      : (Cout,)
logits : (B, 10)
"""

import numpy as np


def _f32(a):
    return np.asarray(a, dtype=np.float32)


# ====================================================================== Im2Col
def im2col(X, k, pad):
    """(B,C,H,W) -> (B, Ho*Wo, C*k*k)，Ho=H+2p-k+1（stride=1）。

    实现：先 zero-pad，再用 sliding_window_view 取所有 k×k 窗口（零拷贝视图），
    最后 transpose + reshape 成矩阵的行。reshape 会触发一次真实拷贝，
    但这一步就是 Im2Col 的本质——把"滑动"变成"一次大矩阵乘"。
    """
    B, C, H, W = X.shape
    Xp = np.pad(X, ((0, 0), (0, 0), (pad, pad), (pad, pad))) if pad else X
    # (B, C, H, W, k, k)
    win = np.lib.stride_tricks.sliding_window_view(Xp, (k, k), axis=(2, 3))
    Ho, Wo = win.shape[2], win.shape[3]
    # (B, Ho, Wo, C, k, k) -> (B, Ho*Wo, C*k*k)
    cols = win.transpose(0, 2, 3, 1, 4, 5).reshape(B, Ho * Wo, C * k * k)
    return cols, Ho, Wo


def col2im(dcols, shape, k, pad):
    """im2col 的逆：把每个位置的梯度累加回原图。

    dcols : (B, Ho*Wo, C*k*k)
    shape : 原输入的 (B, C, H, W)

    只有 k*k 次切片加法（本实验 k=3 → 9 次），不随像素数增长。
    """
    B, C, H, W = shape
    Ho, Wo = H + 2 * pad - k + 1, W + 2 * pad - k + 1
    d = dcols.reshape(B, Ho, Wo, C, k, k).transpose(0, 3, 1, 2, 4, 5)  # (B,C,Ho,Wo,k,k)
    dXp = np.zeros((B, C, H + 2 * pad, W + 2 * pad), dtype=dcols.dtype)
    for i in range(k):
        for j in range(k):
            dXp[:, :, i:i + Ho, j:j + Wo] += d[:, :, :, :, i, j]
    return dXp[:, :, pad:pad + H, pad:pad + W] if pad else dXp


# ====================================================================== Conv2d
class Conv2d:
    """3x3 卷积，stride=1。

    forward:
        X (B,Cin,H,W) --im2col--> (B,H*W,Cin*k*k) @ Wflat.T + b
        -> (B,H*W,Cout) --reshape--> (B,Cout,H,W)    (padding=1 保持 H,W 不变)
    """

    def __init__(self, cin, cout, k=3, pad=1, seed=0, dtype=np.float32):
        self.cin, self.cout, self.k, self.pad = cin, cout, k, pad
        rng = np.random.default_rng(seed)
        fan_in = cin * k * k
        # He 初始化：std = sqrt(2/fan_in)
        self.W = (rng.standard_normal((cout, cin, k, k)) * np.sqrt(2.0 / fan_in)).astype(dtype)
        self.b = np.zeros(cout, dtype=dtype)
        self.dW = np.zeros_like(self.W)             # (Cout, Cin, k, k)
        self.db = np.zeros_like(self.b)             # (Cout,)
        self.W_flat = self.W.reshape(cout, -1)      # (Cout, Cin*k*k) 视图

    def forward(self, X):
        B, C, H, W = X.shape
        cols, Ho, Wo = im2col(X, self.k, self.pad)      # (B, Ho*Wo, Cin*k*k)
        out = cols @ self.W_flat.T                       # (B, Ho*Wo, Cout)
        out += self.b
        out = out.reshape(B, Ho, Wo, self.cout).transpose(0, 3, 1, 2)  # (B,Cout,Ho,Wo)
        self.cache = (cols, X.shape, Ho, Wo)
        return out

    def backward(self, dout):
        cols, xshape, Ho, Wo = self.cache
        B, Cout = dout.shape[0], dout.shape[1]
        dr = dout.transpose(0, 2, 3, 1).reshape(B, Ho * Wo, Cout)      # (B,Ho*Wo,Cout)
        # dW (Cout, Cin*k*k)：所有 batch、所有位置求和
        # (Cout, Cin*k*k) -> reshape 回 (Cout, Cin, k, k) 以便直接更新 W_flat
        self.dW = (np.tensordot(dr, cols, axes=([0, 1], [0, 1]))
                   .reshape(self.W.shape).astype(np.float32))
        self.db = dr.sum(axis=(0, 1)).astype(np.float32)
        dcols = dr @ self.W_flat                                        # (B,Ho*Wo,Ckk)
        return col2im(dcols, xshape, self.k, self.pad)


class ReLU:
    """逐元素 max(0,x)。无参数，参数量恒为 0。

    freeze()/unfreeze() 只给梯度检查用：ReLU 在 0 处不可导，
    微扰可能让个别位置的激活跨过 0，使数值梯度出现跳变。
    固定 mask 后网络在该线性区域内严格光滑，差分才可比。
    训练全程不冻结。
    """

    def __init__(self):
        self.mask = None
        self._frozen = None

    def forward(self, X):
        if self._frozen is not None:
            return X * self._frozen
        self.mask = X > 0
        return X * self.mask

    def backward(self, dout):
        return dout * self.mask

    def freeze(self):
        self._frozen = self.mask.copy()

    def unfreeze(self):
        self._frozen = None


class MaxPool2d:
    """2x2 / stride 2 最大池化。forward 记录 argmax 位置用于反向路由。"""

    def __init__(self, k=2, stride=2):
        self.k, self.stride = k, stride

    def forward(self, X):
        assert self.stride == self.k, "只支持无重叠窗口（k == stride）"
        B, C, H, W = X.shape
        k = self.k
        Ho, Wo = H // k, W // k
        # 切成 (B,C,Ho,k,Wo,k)，把最后两维拍平成 k*k 个候选
        Xr = (X[:, :, :Ho * k, :Wo * k]
              .reshape(B, C, Ho, k, Wo, k)
              .transpose(0, 1, 2, 4, 3, 5)
              .reshape(B, C, Ho, Wo, k * k))
        self.idx = Xr.argmax(axis=-1)          # (B,C,Ho,Wo)
        self.shape = X.shape
        return Xr.max(axis=-1)

    def backward(self, dout):
        B, C, H, W = self.shape
        Ho, Wo = dout.shape[2], dout.shape[3]
        dXr = np.zeros((B, C, Ho, Wo, self.k * self.k), dtype=dout.dtype)
        # 只把梯度还给当初取到最大值的那一个位置
        np.put_along_axis(dXr, self.idx[..., None], dout[..., None], axis=-1)
        dX = dXr.reshape(B, C, Ho, Wo, self.k, self.k).transpose(0, 1, 2, 4, 3, 5).reshape(B, C, H, W)
        return dX


class GlobalAvgPool:
    """把每张特征图 (H,W) 平均成一个标量：(B,C,H,W) -> (B,C)。

    反向时梯度均分到 H*W 个位置，每处 dout/(H*W)。
    """

    def forward(self, X):
        self.shape = X.shape
        return X.mean(axis=(2, 3))

    def backward(self, dout):
        B, C, H, W = self.shape
        return np.broadcast_to((dout / (H * W))[:, :, None, None], self.shape).astype(np.float32)


class Flatten:
    """(B,C,H,W) -> (B, C*H*W)，只改形状不改数值；反向再 reshape 回去。"""

    def forward(self, X):
        self.shape = X.shape
        return X.reshape(X.shape[0], -1)

    def backward(self, dout):
        return dout.reshape(self.shape)


class Linear:
    """全连接 y = x @ W + b。W (in,out)，b (out,)。"""

    def __init__(self, nin, nout, seed=0, dtype=np.float32):
        rng = np.random.default_rng(seed)
        self.W = (rng.standard_normal((nin, nout)) * np.sqrt(2.0 / nin)).astype(dtype)
        self.b = np.zeros(nout, dtype=dtype)
        self.dW = np.zeros_like(self.W)             # (in, out)
        self.db = np.zeros_like(self.b)             # (out,)

    def forward(self, X):
        self.X = X
        return X @ self.W + self.b

    def backward(self, dout):
        self.dW = (self.X.T @ dout).astype(np.float32)
        self.db = dout.sum(axis=0).astype(np.float32)
        return dout @ self.W.T


# ====================================================================== 输出层
def softmax(z):
    """减行最大值后再取指数，避免 exp 溢出。z (B,10) -> (B,10)"""
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def cross_entropy(logits, y):
    """多类交叉熵（直接吃 logits），返回 (平均 loss, dlogits)。

    为什么吃 logits 而不是概率：若先 softmax 再 log，概率很小的类会被浮点下限截断，
    这时 loss 与梯度不再自洽，梯度检查必然对不上。用 logsumexp 形式全程稳定：
        loss = mean( logsumexp(z) - z[y] )
    反向：dz = (softmax(z) - onehot) / B —— softmax 与 log 的雅可比正好抵消。
    """
    B = logits.shape[0]
    m = logits.max(axis=1, keepdims=True)      # (B,1) 防 exp 溢出
    z = logits - m
    ez = np.exp(z)
    s = ez.sum(axis=1, keepdims=True)          # (B,1)
    logden = np.log(s) + m                     # (B,1) = logsumexp
    loss = float((logden[:, 0] - logits[np.arange(B), y]).mean())
    prob = ez / s
    d = prob.copy()
    d[np.arange(B), y] -= 1.0
    return loss, (d / B).astype(logits.dtype)
