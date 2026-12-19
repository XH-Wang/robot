#!/usr/bin/env python3
"""手写数字识别（MNIST）· 训练与推理实验入口（README 阶段 6）

可复用实现位于 ``src/learning/mnist_cnn.py``；本脚本只负责 CLI、日志与绘图。
对应阶段 6 的第一个动手项：从零跑通一次完整链路
  数据加载 → 前向/反向 → 优化 → 评估 → 可视化 → 推理

用法：
    # 训练（默认 3 epoch，CUDA 可用时自动用 GPU）
    ~/miniconda3/envs/robot/bin/python experiments/06_learning_mnist_cnn.py

    # 少样本快速冒烟（会覆盖 data/checkpoints 与 plots，正式结果需重跑完整训练）
    ... 06_learning_mnist_cnn.py --epochs 1 --limit-train 2048 --limit-test 512

    # 用训练好的权重识别一张外部手写数字图片
    ... 06_learning_mnist_cnn.py --infer path/to/digit.png

产物：
    data/mnist/                       MNIST 原始数据（.gitignore 已忽略）
    data/checkpoints/mnist_cnn.pt     最佳权重（忽略）
    data/checkpoints/metrics.json     指标记录（忽略）
    plots/mnist_train_curve.png       训练/测试损失与准确率曲线（忽略）
    plots/mnist_confusion.png         混淆矩阵（忽略）
    plots/mnist_samples.png           8 错例 + 8 正确例
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch

from src.learning.mnist_cnn import (
    MNIST_MEAN,
    MNIST_STD,
    EpochStats,
    MnistCNN,
    Sample,
    TrainConfig,
    build_datasets,
    evaluate,
    infer_probs,
    load_model,
    make_loaders,
    pick_device,
    save_checkpoint,
    top_k,
    train_model,
)

# 中文字体候选（找不到则回退 DejaVu Sans，标签仍可读）
CJK_FONTS = [
    "Noto Sans CJK SC",
    "Noto Sans CJK JP",
    "Noto Serif CJK SC",
    "WenQuanYi Zen Hei",
    "AR PL UMing CN",
    "DejaVu Sans",
]


def configure_matplotlib() -> None:
    import matplotlib

    matplotlib.use("Agg")  # 无显示环境（SSH / 无 X）必须用 Agg
    import matplotlib.font_manager as fm
    import matplotlib.pyplot as plt

    available = {f.name for f in fm.fontManager.ttflist}
    font = next((f for f in CJK_FONTS if f in available), "DejaVu Sans")
    plt.rcParams["font.sans-serif"] = [font, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


# ---------------------------------------------------------------------------
# 绘图
# ---------------------------------------------------------------------------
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
    norm = conf / np.maximum(conf.sum(axis=1, keepdims=True), 1)
    for i in range(10):
        for j in range(10):
            ax.text(
                j, i, f"{norm[i, j]:.2f}", ha="center", va="center",
                fontsize=8, color="white" if norm[i, j] > 0.5 else "black",
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_samples(samples: list[Sample], out_path: Path, n_show: int = 16) -> None:
    """展示测试样本及其预测；正确为绿色，错误为红色。"""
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
        arr = np.clip(img.squeeze().numpy() * MNIST_STD + MNIST_MEAN, 0, 1)
        ax.imshow(arr, cmap="gray")
        ax.set_title(f"真:{t} 预测:{p}", fontsize=8,
                     color="tab:green" if t == p else "tab:red")
        ax.axis("off")
    fig.suptitle("测试集样本预测（绿色=正确，红色=错误）")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 训练模式
# ---------------------------------------------------------------------------
def run_train(args: argparse.Namespace) -> None:
    device = pick_device(args.device)
    out_dir = Path(args.out_dir)
    plot_dir = Path(args.plot_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        augment=not args.no_augment,
        num_workers=args.num_workers,
    )
    train_set, test_set = build_datasets(
        args.data_dir,
        limit_train=args.limit_train,
        limit_test=args.limit_test,
        augment=cfg.augment,
    )
    train_loader, test_loader = make_loaders(
        train_set, test_set, batch_size=cfg.batch_size, num_workers=cfg.num_workers
    )

    print(f"[env] device={device} | torch={torch.__version__} | cuda={torch.cuda.is_available()}")
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        print(f"[env] gpu={torch.cuda.get_device_name(0)} | 显存={props.total_memory / 1e9:.1f} GB")
    print(
        f"[data] 训练集={len(train_set)} 测试集={len(test_set)} | "
        f"模型参数={MnistCNN().n_params() / 1e6:.2f}M | augment={cfg.augment}"
    )
    print(f"[cfg] epochs={cfg.epochs} batch={cfg.batch_size} lr={cfg.lr} seed={cfg.seed}")

    def on_epoch(s: EpochStats) -> None:
        print(
            f"[ep {s.epoch:02d}/{cfg.epochs}] loss {s.train_loss:.4f} acc {s.train_acc * 100:.2f}% | "
            f"test_loss {s.test_loss:.4f} test_acc {s.test_acc * 100:.2f}% | "
            f"lr {s.lr:.2e} | {s.seconds:.1f}s"
        )

    result = train_model(train_loader, test_loader, cfg, device, on_epoch=on_epoch)
    # 保存按最佳 test_acc 选出的权重
    save_checkpoint(out_dir / "mnist_cnn.pt", result.best_state, result.best_acc, result.best_epoch)

    # 用最佳权重重算一次测试集：拿混淆矩阵、错例与正确例
    final_ev = evaluate(result.model, test_loader, device)
    plot_train_curve(result.history, plot_dir / "mnist_train_curve.png")
    plot_confusion(final_ev.conf, plot_dir / "mnist_confusion.png")
    plot_samples(final_ev.errors[:8] + final_ev.hits[:8], plot_dir / "mnist_samples.png")

    metrics = {
        "best_test_acc": result.best_acc,
        "best_epoch": result.best_epoch,
        "final_test_acc": result.history["test_acc"][-1],
        "epochs": cfg.epochs,
        "batch_size": cfg.batch_size,
        "lr": cfg.lr,
        "seed": cfg.seed,
        "n_params": result.n_params,
        "train_time_s": round(result.elapsed_s, 1),
        "history": result.history,
        "misclassified": int(final_ev.n - np.trace(final_ev.conf)),
        "n_test": int(final_ev.n),
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"\n[result] 最佳测试准确率 {result.best_acc * 100:.2f}% | 用时 {result.elapsed_s:.1f}s")
    if device.type == "cuda":
        print(f"[gpu] 峰值显存 {torch.cuda.max_memory_allocated() / 1e6:.1f} MB")
    print(f"[save] 权重 {out_dir / 'mnist_cnn.pt'}")
    print(f"[save] 曲线 {plot_dir / 'mnist_train_curve.png'}")
    print(f"[save] 混淆矩阵 {plot_dir / 'mnist_confusion.png'}")
    print(f"[save] 样本图 {plot_dir / 'mnist_samples.png'}")


# ---------------------------------------------------------------------------
# 推理模式
# ---------------------------------------------------------------------------
def run_infer(args: argparse.Namespace) -> None:
    from PIL import Image

    device = pick_device(args.device)
    model = load_model(Path(args.out_dir) / "mnist_cnn.pt", device)
    probs, arr = infer_probs(model, args.infer, device)
    order = top_k(probs, 3)

    print(f"[infer] {args.infer}")
    print(f"[infer] 预测: {int(order[0])} | 置信度: {probs[order[0]] * 100:.2f}%")
    print("[infer] top-3: " + ", ".join(f"{int(i)}:{probs[i] * 100:.2f}%" for i in order))

    if args.infer_dump:
        dump = Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8)).resize(
            (280, 280), Image.NEAREST
        )
        dump.save(args.infer_dump)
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
    p.add_argument("--num-workers", type=int, default=0, help="共享内存受限时保持 0")
    p.add_argument("--no-augment", action="store_true", help="关闭随机仿射增强")
    p.add_argument("--limit-train", type=int, default=0, help="仅用前 N 个训练样本（0=全部）")
    p.add_argument("--limit-test", type=int, default=0, help="仅用前 N 个测试样本（0=全部）")
    p.add_argument("--infer", default="", help="推理模式：输入图片路径")
    p.add_argument("--infer-dump", default="", help="推理时把预处理后的 28×28 输入保存到的路径")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    configure_matplotlib()
    if args.infer:
        run_infer(args)
    else:
        run_train(args)
