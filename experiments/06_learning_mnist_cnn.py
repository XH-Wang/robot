#!/usr/bin/env python3
"""手写数字识别（MNIST）· 最小可运行训练与推理脚本

对应 README 阶段 6「学习方法」的第一个动手项：从零跑通一次完整的
  数据加载 → 前向/反向 → 优化 → 评估 → 可视化 → 推理
链路，而不是调用现成 API 看数字。

用法：
    # 训练（默认 3 epoch，CUDA 可用时自动用 GPU）
    ~/miniconda3/envs/robot/bin/python experiments/06_learning_mnist_cnn.py

    # 2 epoch + 少样本快速冒烟（验证链路）
    ... 06_learning_mnist_cnn.py --epochs 2 --limit-train 8000 --limit-test 2000

    # 用训练好的权重识别一张自己的手写数字图片
    ... 06_learning_mnist_cnn.py --infer path/to/digit.png

产物：
    data/mnist/                       MNIST 原始数据（已在 .gitignore，勿提交）
    data/checkpoints/mnist_cnn.pt     最佳权重（同样被忽略）
    plots/mnist_train_curve.png       训练/测试曲线
    plots/mnist_confusion.png         混淆矩阵
    plots/mnist_samples.png           预测样本网格（含错例）
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[1]
MNIST_MIRROR = "https://ossci-datasets.s3.amazonaws.com/mnist/"
# MNIST 官方统计量：训练集像素均值 / 标准差
MNIST_MEAN, MNIST_STD = 0.1307, 0.3081

# 中文字体（画图用；找不到则自动回退到 DejaVu Sans，标签仍可读）
CJK_FONTS = [
    "Noto Sans CJK SC",
    "Noto Sans CJK JP",
    "Noto Serif CJK SC",
    "WenQuanYi Zen Hei",
    "AR PL UMing CN",
    "DejaVu Sans",
]


# ---------------------------------------------------------------------------
# 模型
# ---------------------------------------------------------------------------
class MnistCNN(nn.Module):
    """小型 CNN：约 0.6M 参数，适合在 6GB 显存的消费级 GPU 上秒级训练。

    结构约定：卷积块 (Conv-BN-ReLU) × 2 → MaxPool，重复两次，最后两层 FC。
    输入 (B, 1, 28, 28)，输出 (B, 10) 未归一化 logits。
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
            nn.Linear(128, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    """固定随机种子以保证结果可复现（cudnn.benchmark 开启时仍有微弱非确定性）。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def configure_matplotlib() -> None:
    import matplotlib

    matplotlib.use("Agg")  # 无显示环境（SSH / 无 X）必须用 Agg
    import matplotlib.font_manager as fm
    import matplotlib.pyplot as plt

    available = {f.name for f in fm.fontManager.ttflist}
    font = next((f for f in CJK_FONTS if f in available), "DejaVu Sans")
    plt.rcParams["font.sans-serif"] = [font, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def build_datasets(
    data_dir: Path,
    limit_train: int = 0,
    limit_test: int = 0,
    augment: bool = True,
) -> tuple[datasets.MNIST, datasets.MNIST]:
    """构建 MNIST 数据集；必要时自动下载到 data/mnist/（镜像源 ossci）。"""
    datasets.MNIST.mirrors = [MNIST_MIRROR]  # yann.lecun.com 在本机不可达
    train_tfms: list = []
    if augment:
        # 轻量几何增强：模拟手写时的倾斜与平移，抑制过拟合并提升稳健性
        train_tfms.append(transforms.RandomAffine(degrees=10, translate=(0.07, 0.07)))
    train_tfms += [transforms.ToTensor(), transforms.Normalize((MNIST_MEAN,), (MNIST_STD,))]

    train_set = datasets.MNIST(
        root=str(data_dir), train=True, download=True,
        transform=transforms.Compose(train_tfms),
    )
    test_set = datasets.MNIST(
        root=str(data_dir), train=False, download=True,
        transform=transforms.Compose([transforms.ToTensor(), transforms.Normalize((MNIST_MEAN,), (MNIST_STD,))]),
    )

    if 0 < limit_train < len(train_set):
        rng = torch.Generator().manual_seed(0)
        train_set = Subset(train_set, torch.randperm(len(train_set), generator=rng)[:limit_train].tolist())
    if 0 < limit_test < len(test_set):
        test_set = Subset(test_set, list(range(limit_test)))
    return train_set, test_set  # type: ignore[return-value]


@torch.no_grad()
def evaluate(
    model: nn.Module, loader: DataLoader, device: torch.device, num_classes: int = 10
) -> tuple[float, np.ndarray, list[tuple[int, int, torch.Tensor]], list[tuple[int, int, torch.Tensor]]]:
    """在测试集上评估，返回 (准确率, 混淆矩阵, 错例列表, 正确例列表)；元素为 (真值, 预测, 图像)。"""
    model.eval()
    total, correct = 0, 0
    conf = np.zeros((num_classes, num_classes), dtype=np.int64)
    errors: list[tuple[int, int, torch.Tensor]] = []
    hits: list[tuple[int, int, torch.Tensor]] = []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        pred = model(x).argmax(dim=1)
        total += y.numel()
        correct += (pred == y).sum().item()
        for t, p in zip(y.cpu().tolist(), pred.cpu().tolist()):
            conf[t, p] += 1
        y_cpu, p_cpu = y.cpu(), pred.cpu()
        bad_idx = torch.nonzero(p_cpu != y_cpu, as_tuple=False).flatten()
        good_idx = torch.nonzero(p_cpu == y_cpu, as_tuple=False).flatten()
        for i in bad_idx[: max(0, 16 - len(errors))].tolist():
            errors.append((int(y_cpu[i]), int(p_cpu[i]), x[i].detach().cpu()))
        for i in good_idx[: max(0, 12 - len(hits))].tolist():
            hits.append((int(y_cpu[i]), int(p_cpu[i]), x[i].detach().cpu()))
    return correct / max(total, 1), conf, errors[:16], hits[:12]


def plot_train_curve(history: dict[str, list[float]], out_path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), dpi=130)
    epochs = range(1, len(history["train_loss"]) + 1)
    axes[0].plot(epochs, history["train_loss"], marker="o", label="训练损失")
    axes[0].plot(epochs, history["test_loss"], marker="s", label="测试损失")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("交叉熵损失")
    axes[0].set_title("损失曲线")
    axes[0].grid(alpha=0.3)
    axes[0].legend()
    axes[1].plot(epochs, [a * 100 for a in history["train_acc"]], marker="o", label="训练准确率")
    axes[1].plot(epochs, [a * 100 for a in history["test_acc"]], marker="s", label="测试准确率")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("准确率 (%)")
    axes[1].set_title("准确率曲线")
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    fig.suptitle("MNIST 手写数字识别 · CNN 训练过程")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_confusion(conf: np.ndarray, out_path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=130)
    im = ax.imshow(conf, cmap="Blues")
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    ax.set_title("测试集混淆矩阵（行归一化）")
    row_sum = conf.sum(axis=1, keepdims=True)
    norm = conf / np.maximum(row_sum, 1)
    for i in range(10):
        for j in range(10):
            ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center",
                    fontsize=8, color="white" if norm[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_samples(
    samples: list[tuple[int, int, torch.Tensor]],
    out_path: Path,
    n_show: int = 16,
) -> None:
    """展示若干测试样本及其预测；正确为绿色，错误为红色。"""
    import matplotlib.pyplot as plt

    if not samples:
        return
    samples = samples[:n_show]
    cols = 8
    rows = (len(samples) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.2, rows * 1.5), dpi=130)
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, (t, p, img) in zip(axes, samples):
        # 反归一化回 [0, 1]
        arr = img.squeeze().numpy() * MNIST_STD + MNIST_MEAN
        arr = np.clip(arr, 0, 1)
        ax.imshow(arr, cmap="gray")
        color = "tab:green" if t == p else "tab:red"
        ax.set_title(f"真:{t} 预测:{p}", fontsize=8, color=color)
        ax.axis("off")
    fig.suptitle("测试集样本预测（绿色=正确，红色=错误）")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 训练 / 推理
# ---------------------------------------------------------------------------
def train(args: argparse.Namespace) -> None:
    device = pick_device(args.device)
    set_seed(args.seed)
    torch.backends.cudnn.benchmark = device.type == "cuda"

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    plot_dir = Path(args.plot_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_set, test_set = build_datasets(
        data_dir, limit_train=args.limit_train, limit_test=args.limit_test, augment=not args.no_augment
    )
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    test_loader = DataLoader(test_set, batch_size=256, shuffle=False, num_workers=args.num_workers)

    model = MnistCNN().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    criterion = nn.CrossEntropyLoss()

    print(f"[env] device={device} | torch={torch.__version__} | cuda={torch.cuda.is_available()}")
    if device.type == "cuda":
        print(f"[env] gpu={torch.cuda.get_device_name(0)} | 显存={torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
    print(f"[data] 训练集={len(train_set)} 测试集={len(test_set)} | 模型参数={n_params/1e6:.2f}M | augment={not args.no_augment}")
    print(f"[cfg] epochs={args.epochs} batch={args.batch_size} lr={args.lr} seed={args.seed}")

    history: dict[str, list[float]] = {
        "train_loss": [], "train_acc": [], "test_loss": [], "test_acc": [], "lr": [],
    }
    best_acc, best_state = -1.0, None
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_loss, ep_correct, ep_total = 0.0, 0, 0
        t0 = time.time()
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            ep_loss += loss.item() * y.size(0)
            ep_correct += (logits.argmax(dim=1) == y).sum().item()
            ep_total += y.size(0)

        # 测试集整体评估（同时拿混淆矩阵与错例）
        model.eval()
        test_loss, test_total = 0.0, 0
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                test_loss += F.cross_entropy(logits, y, reduction="sum").item()
                test_total += y.numel()
        test_acc, _, _, _ = evaluate(model, test_loader, device)
        test_loss /= max(test_total, 1)

        train_loss = ep_loss / max(ep_total, 1)
        train_acc = ep_correct / max(ep_total, 1)
        lr_now = optimizer.param_groups[0]["lr"]
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["test_loss"].append(test_loss)
        history["test_acc"].append(test_acc)
        history["lr"].append(float(lr_now))

        dt = time.time() - t0
        print(
            f"[ep {epoch:02d}/{args.epochs}] loss {train_loss:.4f} acc {train_acc*100:.2f}% | "
            f"test_loss {test_loss:.4f} test_acc {test_acc*100:.2f}% | lr {lr_now:.2e} | {dt:.1f}s"
        )

        if test_acc > best_acc:
            best_acc = test_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save({"state_dict": best_state, "test_acc": best_acc, "epoch": epoch}, out_dir / "mnist_cnn.pt")

    total_time = time.time() - t_start
    # 用最佳权重重算混淆矩阵、错例与正确例，再落盘
    model.load_state_dict(best_state)
    best_acc, final_conf, final_errors, final_hits = evaluate(model, test_loader, device)

    plot_train_curve(history, plot_dir / "mnist_train_curve.png")
    plot_confusion(final_conf, plot_dir / "mnist_confusion.png")
    # 样本图：8 个错例 + 8 个正确例，便于横向对照
    plot_samples(final_errors[:8] + final_hits[:8], plot_dir / "mnist_samples.png")

    metrics = {
        "best_test_acc": best_acc,
        "final_test_acc": history["test_acc"][-1],
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "seed": args.seed,
        "n_params": n_params,
        "train_time_s": round(total_time, 1),
        "history": history,
        "misclassified": int(final_conf.sum() - np.trace(final_conf)),
        "n_test": int(final_conf.sum()),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n[result] 最佳测试准确率 {best_acc*100:.2f}% | 用时 {total_time:.1f}s")
    if device.type == "cuda":
        print(f"[gpu] 峰值显存 {torch.cuda.max_memory_allocated()/1e6:.1f} MB")
    print(f"[save] 权重 {out_dir/'mnist_cnn.pt'}")
    print(f"[save] 曲线 {plot_dir/'mnist_train_curve.png'}")
    print(f"[save] 混淆矩阵 {plot_dir/'mnist_confusion.png'}")
    print(f"[save] 样本图 {plot_dir/'mnist_samples.png'}")


@torch.no_grad()
def infer(args: argparse.Namespace) -> None:
    """用已训练权重识别外部图片（手写数字照片/扫描件）。"""
    device = pick_device(args.device)
    ckpt_path = Path(args.out_dir) / "mnist_cnn.pt"
    if not ckpt_path.exists():
        raise SystemExit(f"未找到权重 {ckpt_path}，请先运行训练。")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = MnistCNN().to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    from PIL import Image

    img = Image.open(args.infer).convert("L")
    arr = np.asarray(img, dtype=np.float32)
    # 自动判断黑底白字还是白底黑字：若整体偏亮（均值 > 128），则反色成 MNIST 风格
    if arr.mean() > 128:
        arr = 255.0 - arr
    # 裁剪到墨迹边界并保持长宽比，填充到 20×20 居中放入 28×28（MNIST 原始预处理方式）
    ys, xs = np.where(arr > 40)
    if ys.size:
        arr = arr[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]
    pil = Image.fromarray(arr.astype(np.uint8))
    w, h = pil.size
    scale = 20.0 / max(w, h)
    pil = pil.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
    canvas = Image.new("L", (28, 28), 0)
    canvas.paste(pil, ((28 - pil.width) // 2, (28 - pil.height) // 2))
    # 至此 canvas 已是「黑底白字」(与 MNIST 一致)，直接归一化即可（不要再反色）
    x = np.asarray(canvas, dtype=np.float32) / 255.0
    x = (x - MNIST_MEAN) / MNIST_STD
    x = torch.from_numpy(x).unsqueeze(0).unsqueeze(0).to(device)

    logits = model(x)[0]
    probs = F.softmax(logits, dim=0).cpu().numpy()
    top3 = np.argsort(probs)[::-1][:3]
    print(f"[infer] {args.infer}")
    print(f"[infer] 预测: {int(top3[0])} | 置信度: {probs[top3[0]]*100:.2f}%")
    print("[infer] top-3: " + ", ".join(f"{int(i)}:{probs[i]*100:.2f}%" for i in top3))

    # 保存预处理后的 28×28 输入，便于核对是否切分正确
    if args.infer_dump:
        Image.fromarray((np.clip(x.squeeze().cpu().numpy() * MNIST_STD + MNIST_MEAN, 0, 1) * 255).astype(np.uint8)).resize((280, 280)).save(args.infer_dump)
        print(f"[infer] 预处理输入已存至 {args.infer_dump}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MNIST 手写数字识别 · CNN 训练/推理")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--data-dir", default=str(REPO_ROOT / "data" / "mnist"))
    p.add_argument("--out-dir", default=str(REPO_ROOT / "data" / "checkpoints"))
    p.add_argument("--plot-dir", default=str(REPO_ROOT / "plots"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=0, help="Windows/共享内存受限时保持 0")
    p.add_argument("--no-augment", action="store_true", help="关闭随机仿射增强")
    p.add_argument("--limit-train", type=int, default=0, help="仅用前 N 个训练样本（冒烟测试用，0=全部）")
    p.add_argument("--limit-test", type=int, default=0, help="仅用前 N 个测试样本（0=全部）")
    p.add_argument("--infer", default="", help="推理模式：输入图片路径")
    p.add_argument("--infer-dump", default="", help="推理时把预处理后的 28×28 输入保存到的路径")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    configure_matplotlib()
    if args.infer:
        infer(args)
    else:
        train(args)
