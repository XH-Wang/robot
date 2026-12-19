"""MNIST 手写数字识别 · 可复用模块（对应 README 阶段 6）。

职责划分：
- :class:`MnistCNN`        小型 CNN（约 0.47M 参数），输入 (B,1,28,28)，输出 (B,10) logits
- :func:`build_datasets`   MNIST 加载（ossci 镜像；不依赖不可达的 yann.lecun.com）
- :func:`train_model`      训练循环：AdamW + 余弦退火；返回最佳权重与历史指标
- :func:`evaluate`         单次遍历同时得到 准确率 / 交叉熵损失 / 混淆矩阵 / 错例 / 正确例
- :func:`infer_probs`      外部图片推理（自动反色、裁剪、保持长宽比居中到 28×28）

设计要点（为什么这样分）：
- 数据与训练逻辑放模块、绘图与 CLI 放实验脚本，避免"脚本复制才能复用"；
- 测试集每轮只前向一次，同时算 loss 与 acc（旧版跑两遍，纯浪费）；
- 推理预处理独立成函数，可被单元测试直接覆盖（曾因多反色一次导致全判成 8）。
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------
MNIST_MIRROR = "https://ossci-datasets.s3.amazonaws.com/mnist/"
# MNIST 官方统计量：训练集像素均值 / 标准差
MNIST_MEAN, MNIST_STD = 0.1307, 0.3081
NUM_CLASSES = 10

Sample = tuple[int, int, torch.Tensor]  # (真实标签, 预测标签, 归一化后的图像张量)


# ---------------------------------------------------------------------------
# 模型
# ---------------------------------------------------------------------------
class MnistCNN(nn.Module):
    """小型 CNN：约 0.47M 参数，适合在 6GB 显存的消费级 GPU 上秒级训练。

    结构：两组「(Conv3x3-BN-ReLU) × 2 + MaxPool2」把 28×28 降到 7×7，
    再经 Flatten-Dropout0.3-FC128-ReLU-FC10 输出 logits。
    """

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 28 → 14
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 14 → 7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, NUM_CLASSES),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    """固定随机种子以保证结果可复现（cudnn.benchmark 开启时仍有微弱非确定性）。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device(device: str = "auto") -> torch.device:
    """解析设备字符串：``auto`` 时 CUDA 可用则用 GPU，否则 CPU。"""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


# ---------------------------------------------------------------------------
# 数据
# ---------------------------------------------------------------------------
def build_datasets(
    data_dir: str | Path,
    *,
    limit_train: int = 0,
    limit_test: int = 0,
    augment: bool = True,
    download: bool = True,
) -> tuple[Dataset, Dataset]:
    """构建 MNIST 训练集/测试集。

    Args:
        data_dir: 数据集根目录（其下生成 ``MNIST/raw/``）。
        limit_train: >0 时按固定随机排列取前 N 个训练样本（冒烟测试用）。
        limit_test: >0 时只取前 N 个测试样本。
        augment: 训练集是否使用轻量 RandomAffine（仅几何变换，不改变类别语义）。
        download: 缺失时是否自动下载（镜像 ossci；测试可设 False 以强制离线）。
    """
    datasets.MNIST.mirrors = [MNIST_MIRROR]  # yann.lecun.com 在本机不可达

    train_tfms: list = []
    if augment:
        # 轻量几何增强：模拟手写时的倾斜与平移，抑制过拟合并提升稳健性
        train_tfms.append(transforms.RandomAffine(degrees=10, translate=(0.07, 0.07)))
    train_tfms += [transforms.ToTensor(), transforms.Normalize((MNIST_MEAN,), (MNIST_STD,))]

    train_set: Dataset = datasets.MNIST(
        root=str(data_dir),
        train=True,
        download=download,
        transform=transforms.Compose(train_tfms),
    )
    test_set: Dataset = datasets.MNIST(
        root=str(data_dir),
        train=False,
        download=download,
        transform=transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize((MNIST_MEAN,), (MNIST_STD,))]
        ),
    )

    if 0 < limit_train < len(train_set):
        rng = torch.Generator().manual_seed(0)
        idx = torch.randperm(len(train_set), generator=rng)[:limit_train].tolist()
        train_set = Subset(train_set, idx)
    if 0 < limit_test < len(test_set):
        test_set = Subset(test_set, list(range(limit_test)))
    return train_set, test_set


def make_loaders(
    train_set: Dataset,
    test_set: Dataset,
    *,
    batch_size: int = 128,
    test_batch_size: int = 256,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader]:
    """包装训练/测试 DataLoader（训练集打乱，测试集顺序固定）。"""
    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    test_loader = DataLoader(
        test_set, batch_size=test_batch_size, shuffle=False, num_workers=num_workers
    )
    return train_loader, test_loader


# ---------------------------------------------------------------------------
# 评估
# ---------------------------------------------------------------------------
@dataclass
class EvalResult:
    """单次测试集遍历的全部统计量。"""

    acc: float
    loss: float
    n: int
    conf: np.ndarray  # (10, 10) int64 混淆矩阵，行=真实，列=预测
    errors: list[Sample]
    hits: list[Sample]


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    max_errors: int = 16,
    max_hits: int = 12,
) -> EvalResult:
    """评估模型：一次前向同时得到 准确率 / 交叉熵损失 / 混淆矩阵 / 错例 / 正确例。

    错例与正确例各只保留前若干个（默认 16 / 12），用于绘图与排查；
    它们不影响 acc / loss / conf 的完整统计（会遍历全部 batch）。
    """
    model.eval()
    total, correct, loss_sum = 0, 0, 0.0
    conf = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    errors: list[Sample] = []
    hits: list[Sample] = []

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        loss_sum += F.cross_entropy(logits, y, reduction="sum").item()
        pred = logits.argmax(dim=1)
        total += y.numel()
        correct += (pred == y).sum().item()

        y_cpu, p_cpu = y.cpu(), pred.cpu()
        for t, p in zip(y_cpu.tolist(), p_cpu.tolist()):
            conf[t, p] += 1
        bad_idx = torch.nonzero(p_cpu != y_cpu, as_tuple=False).flatten()
        good_idx = torch.nonzero(p_cpu == y_cpu, as_tuple=False).flatten()
        for i in bad_idx[: max(0, max_errors - len(errors))].tolist():
            errors.append((int(y_cpu[i]), int(p_cpu[i]), x[i].detach().cpu()))
        for i in good_idx[: max(0, max_hits - len(hits))].tolist():
            hits.append((int(y_cpu[i]), int(p_cpu[i]), x[i].detach().cpu()))

    return EvalResult(
        acc=correct / max(total, 1),
        loss=loss_sum / max(total, 1),
        n=total,
        conf=conf,
        errors=errors[:max_errors],
        hits=hits[:max_hits],
    )


# ---------------------------------------------------------------------------
# 训练
# ---------------------------------------------------------------------------
@dataclass
class TrainConfig:
    epochs: int = 3
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 1e-4
    seed: int = 42
    augment: bool = True
    num_workers: int = 0


@dataclass
class EpochStats:
    epoch: int
    train_loss: float
    train_acc: float
    test_loss: float
    test_acc: float
    lr: float
    seconds: float


@dataclass
class TrainResult:
    model: MnistCNN  # 已加载最佳权重并处于 eval 模式
    history: dict[str, list[float]] = field(default_factory=dict)
    best_acc: float = 0.0
    best_state: dict[str, torch.Tensor] = field(default_factory=dict)
    best_epoch: int = 0
    n_params: int = 0
    elapsed_s: float = 0.0
    train_size: int = 0
    test_size: int = 0


def train_model(
    train_loader: DataLoader,
    test_loader: DataLoader,
    cfg: TrainConfig,
    device: torch.device,
    on_epoch: Callable[[EpochStats], None] | None = None,
) -> TrainResult:
    """训练 MnistCNN 并返回最佳权重与逐轮历史。

    优化：AdamW（weight_decay=1e-4）+ CosineAnnealingLR（T_max=epochs）；
    损失：交叉熵。每轮结束时仅遍历测试集一次（:func:`evaluate`）。
    最佳权重按 test_acc 选取；训练结束后把最佳权重加载回返回的模型。
    """
    if cfg.epochs < 1:
        raise ValueError(f"epochs 必须 >= 1，收到 {cfg.epochs}")

    set_seed(cfg.seed)
    torch.backends.cudnn.benchmark = device.type == "cuda"

    train_size = len(train_loader.dataset)  # type: ignore[arg-type]
    test_size = len(test_loader.dataset)  # type: ignore[arg-type]

    model = MnistCNN().to(device)
    n_params = model.n_params()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    history: dict[str, list[float]] = {
        "train_loss": [],
        "train_acc": [],
        "test_loss": [],
        "test_acc": [],
        "lr": [],
    }
    best_acc, best_epoch = -1.0, 0
    best_state: dict[str, torch.Tensor] = {}
    t_start = time.perf_counter()

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        ep_loss, ep_correct, ep_total = 0.0, 0, 0
        t0 = time.perf_counter()
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()

            ep_loss += loss.item() * y.size(0)
            ep_correct += (logits.argmax(dim=1) == y).sum().item()
            ep_total += y.size(0)

        ev = evaluate(model, test_loader, device)
        lr_now = optimizer.param_groups[0]["lr"]
        scheduler.step()

        train_loss = ep_loss / max(ep_total, 1)
        train_acc = ep_correct / max(ep_total, 1)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["test_loss"].append(ev.loss)
        history["test_acc"].append(ev.acc)
        history["lr"].append(float(lr_now))

        stats = EpochStats(
            epoch=epoch,
            train_loss=train_loss,
            train_acc=train_acc,
            test_loss=ev.loss,
            test_acc=ev.acc,
            lr=float(lr_now),
            seconds=time.perf_counter() - t0,
        )
        if on_epoch is not None:
            on_epoch(stats)

        if ev.acc > best_acc:
            best_acc, best_epoch = ev.acc, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    elapsed = time.perf_counter() - t_start
    model.load_state_dict(best_state)
    model.eval()
    return TrainResult(
        model=model,
        history=history,
        best_acc=best_acc,
        best_state=best_state,
        best_epoch=best_epoch,
        n_params=n_params,
        elapsed_s=elapsed,
        train_size=train_size,
        test_size=test_size,
    )


# ---------------------------------------------------------------------------
# 权重读写
# ---------------------------------------------------------------------------
def save_checkpoint(
    path: str | Path, state_dict: dict[str, torch.Tensor], test_acc: float, epoch: int = 0
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": state_dict, "test_acc": float(test_acc), "epoch": int(epoch)}, path)


def load_model(path: str | Path, device: torch.device) -> MnistCNN:
    """加载权重并返回 eval 模式的 MnistCNN；权重缺失时抛 FileNotFoundError。"""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"未找到权重 {path}，请先运行训练。")
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = MnistCNN().to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


# ---------------------------------------------------------------------------
# 推理
# ---------------------------------------------------------------------------
def preprocess_digit_image(image: Image.Image | str | Path) -> np.ndarray:
    """把任意手写数字图片处理成 MNIST 风格 28×28 灰度数组（黑底白字，取值 [0,1]）。

    步骤与依据：
    1. 转灰度；若整体偏亮（均值 > 128）视为「白底黑字」→ 反色（MNIST 是黑底白字）。
    2. 阈值 >40 找墨迹包围盒并裁剪（去掉大片空白，否则缩放后数字过小）。
    3. 按长宽比缩放到最长边 20px，居中贴入 28×28 黑色画布（MNIST 原始构建方式）。
    注意：返回前不要再反色。
    """
    if not isinstance(image, Image.Image):
        image = Image.open(image)
    arr = np.asarray(image.convert("L"), dtype=np.float32)
    if arr.mean() > 128:  # 白底黑字 → 反色
        arr = 255.0 - arr
    ys, xs = np.where(arr > 40)
    if ys.size:
        arr = arr[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    pil = Image.fromarray(arr.astype(np.uint8))
    w, h = pil.size
    scale = 20.0 / max(w, h)
    pil = pil.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
    canvas = Image.new("L", (28, 28), 0)
    canvas.paste(pil, ((28 - pil.width) // 2, (28 - pil.height) // 2))
    return np.asarray(canvas, dtype=np.float32) / 255.0


@torch.no_grad()
def infer_probs(
    model: nn.Module, image: Image.Image | str | Path, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    """对单张外部图片推理，返回 (10 类概率, 预处理后的 28×28 数组)。"""
    model.eval()
    arr = preprocess_digit_image(image)
    x = torch.from_numpy((arr - MNIST_MEAN) / MNIST_STD).unsqueeze(0).unsqueeze(0).to(device)
    probs = F.softmax(model(x)[0], dim=0).cpu().numpy()
    return probs, arr


def top_k(probs: np.ndarray, k: int = 3) -> Iterable[int]:
    """按概率降序返回前 k 个类别下标。"""
    return np.argsort(probs)[::-1][:k]


if __name__ == "__main__":  # 轻量自检：不下载数据、不训练
    m = MnistCNN()
    print("MnistCNN 参数量:", m.n_params())
    out = m(torch.randn(4, 1, 28, 28))
    print("前向输出形状:", tuple(out.shape))
