"""纯 NumPy 的两层全连接网络：784 ->[ReLU]-> N -> 10。

不使用任何深度学习框架，梯度全部手推：
    z1 = X W1 + b1        (B,N)
    a1 = relu(z1)         (B,N)
    z2 = a1 W2 + b2       (B,10)
    p  = softmax(z2)      (B,10)
    L  = -mean(log p[range(B), y])

反向（交叉熵 + softmax 的经典结果 dz2 = (p - onehot)/B）：
    dW2 = a1.T dz2        (N,10)
    db2 = sum_b dz2       (10,)
    da1 = dz2 W2.T        (B,N)
    dz1 = da1 * (z1 > 0)  (B,N)
    dW1 = X.T dz1         (784,N)
    db1 = sum_b dz1       (N,)
"""

import numpy as np


def he_init(rng: np.random.Generator, fan_in: int, fan_out: int, dtype) -> np.ndarray:
    """He 初始化：标准差 sqrt(2/fan_in)，配合 ReLU 保持前向方差稳定。"""
    std = np.sqrt(2.0 / fan_in)
    return (rng.standard_normal((fan_in, fan_out)) * std).astype(dtype)


def softmax(z: np.ndarray) -> np.ndarray:
    """数值稳定的 softmax：先减去每行最大值，避免 exp 溢出。"""
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class MLP:
    def __init__(self, width: int, seed: int, dtype=np.float32):
        self.width = width
        self.dtype = dtype
        self.has_hidden = width > 0

        ss = np.random.SeedSequence(seed)
        rng = np.random.default_rng(ss)

        if self.has_hidden:
            self.W1 = he_init(rng, 784, width, dtype)          # (784, N)
            self.b1 = np.zeros(width, dtype=dtype)             # (N,)
            self.W2 = he_init(rng, width, 10, dtype)           # (N, 10)
        else:
            self.W1 = None
            self.b1 = None
            self.W2 = he_init(rng, 784, 10, dtype)             # (784, 10)
        self.b2 = np.zeros(10, dtype=dtype)                     # (10,)

    # ------------------------------------------------------------ 前向
    def forward(self, X: np.ndarray):
        if self.has_hidden:
            z1 = X @ self.W1 + self.b1        # (B,784)@(784,N) -> (B,N)
            a1 = np.maximum(z1, 0.0)          # ReLU
            z2 = a1 @ self.W2 + self.b2       # (B,N)@(N,10) -> (B,10)
            return z1, a1, z2
        z2 = X @ self.W2 + self.b2            # (B,784)@(784,10) -> (B,10)
        return None, X, z2

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        _, _, z2 = self.forward(X)
        return softmax(z2)

    def predict(self, X: np.ndarray) -> np.ndarray:
        _, _, z2 = self.forward(X)
        return z2.argmax(axis=1)

    # ------------------------------------------------------------ 损失与梯度
    def loss_and_grads(self, X: np.ndarray, y: np.ndarray):
        B = len(X)
        z1, a1, z2 = self.forward(X)
        p = softmax(z2)

        # 交叉熵：只取正确类别的对数概率
        logp = np.log(p[np.arange(B), y] + 1e-12)
        loss = float(-logp.mean())

        # 反向：softmax+CE 合并后 dz2 = (p - onehot) / B
        dz2 = p.copy()
        dz2[np.arange(B), y] -= 1.0
        dz2 /= B                                        # (B,10)

        grads = {}
        grads["W2"] = a1.T @ dz2 if self.has_hidden else X.T @ dz2   # (N,10) 或 (784,10)
        grads["b2"] = dz2.sum(axis=0)                                # (10,)

        if self.has_hidden:
            da1 = dz2 @ self.W2.T                       # (B,10)@(10,N) -> (B,N)
            dz1 = da1 * (z1 > 0)                        # ReLU 的导数：正区间为 1
            grads["W1"] = X.T @ dz1                     # (784,B)@(B,N) -> (784,N)
            grads["b1"] = dz1.sum(axis=0)               # (N,)
        return loss, grads

    # ------------------------------------------------------------ 更新
    def step(self, grads, lr: float):
        self.W2 -= (lr * grads["W2"]).astype(self.dtype)
        self.b2 -= (lr * grads["b2"]).astype(self.dtype)
        if self.has_hidden:
            self.W1 -= (lr * grads["W1"]).astype(self.dtype)
            self.b1 -= (lr * grads["b1"]).astype(self.dtype)

    # ------------------------------------------------------------ 其他
    def n_params(self) -> int:
        return sum(p.size for p in self.state().values())

    def state(self) -> dict:
        d = {"W2": self.W2, "b2": self.b2}
        if self.has_hidden:
            d.update({"W1": self.W1, "b1": self.b1})
        return d

    def load_state(self, d: dict):
        for k, v in d.items():
            getattr(self, k)[...] = v

    def hidden_features(self, X: np.ndarray) -> np.ndarray:
        """隐藏层激活（ReLU 之后）。宽度 0 时返回原始像素。"""
        if not self.has_hidden:
            return X
        z1, a1, _ = self.forward(X)
        return a1


def numerical_grad_check(width: int = 4, d_in: int = 20, n: int = 8, seed: int = 0,
                         eps: float = 1e-6) -> dict:
    """中心差分检查手写反向传播。

    为了跑得快，只取前 d_in 个像素构造一个小网络（float64，排除 float32 舍入）。
    参数总数可控（d_in*N + N + N*10 + 10），可以逐参数全查。
    """
    rng = np.random.default_rng(seed)
    X = rng.random((n, d_in)).astype(np.float64)
    y = rng.integers(0, 10, size=n)

    net = MLP(width=width, seed=seed, dtype=np.float64)
    # 把输入维度裁到 d_in，方便全参数检查
    net.W1 = net.W1[:d_in] if net.has_hidden else None
    if net.has_hidden:
        net.W2 = net.W2  # 形状不变
    else:
        net.W2 = net.W2[:d_in]

    _, grads = net.loss_and_grads(X, y)

    worst = 0.0
    for name in net.state():
        P = net.state()[name]
        flat = P.reshape(-1)
        g = grads[name].reshape(-1)
        for i in range(flat.size):
            orig = flat[i]
            flat[i] = orig + eps
            lp, _ = net.loss_and_grads(X, y)
            flat[i] = orig - eps
            lm, _ = net.loss_and_grads(X, y)
            flat[i] = orig
            num = (lp - lm) / (2 * eps)
            denom = max(1e-12, abs(num) + abs(g[i]))
            rel = abs(num - g[i]) / denom
            worst = max(worst, rel)
    return {"max_rel_err": worst, "n_checked": sum(v.size for v in net.state().values())}
