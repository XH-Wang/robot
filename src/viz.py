"""全部图表。数据一律从 out/ 下的真实产出读取，不使用任何模拟数据。

生成：
  01_width_vs_acc.png      宽度与验证/测试准确率
  02_width_vs_cost.png     宽度与参数量/训练耗时/推理耗时/模型大小
  03_params_vs_acc.png     参数量与准确率
  04_loss_curves.png       训练/验证 loss 曲线
  05_acc_curves.png        验证准确率曲线
  06_weight_evolution.png  第一层权重的训练演化
  07_activation_heatmap.png 固定样本的隐藏层激活
  08_pca.png               隐藏特征的 PCA 二维分布
  09_errors.png            典型错误识别
  10_confusion.png         混淆矩阵
  11_neuron_response.png   单个神经元对 10 类的平均响应
"""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

import config as C
from data import load
from model import MLP

plt.rcParams["font.sans-serif"] = ["Hiragino Sans GB", "Arial Unicode MS", "Heiti SC"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "white"

INK, GREY, LIGHT = "#111827", "#6b7280", "#e5e7eb"
ACCENT = "#2563eb"

CMAP_DIV = LinearSegmentedColormap.from_list("bwr2", ["#1d4ed8", "#ffffff", "#b91c1c"])
CLS_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
              "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]
W_COLORS = plt.cm.viridis(np.linspace(0.05, 0.9, len(C.WIDTHS)))


# ------------------------------------------------------------------ 载入
def load_agg() -> dict:
    return json.loads((C.DIR_METRICS / "aggregate.json").read_text(encoding="utf-8"))


def load_summary() -> list:
    with open(C.DIR_METRICS / "summary.csv", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r.get("width") not in (None, "")]


def load_epochs(tag: str) -> dict:
    with open(C.DIR_METRICS / f"{tag}.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def load_net(tag: str, width: int) -> MLP:
    """按 ckpt 里的 best 权重重建网络（重建一次前向即可用于任何可视化）。"""
    net = MLP(width, 0)
    z = np.load(C.DIR_CKPT / f"{tag}.npz", allow_pickle=True)
    for k in ("W1", "b1", "W2", "b2"):
        key = f"best_{k}"
        if key not in z:
            continue
        arr = getattr(net, k)
        if arr is not None:                       # 宽度 0 时 W1/b1 是 None
            arr[...] = z[key]
    return net


_DATA = None


def data():
    global _DATA
    if _DATA is None:
        _DATA = load()
    return _DATA


def wlabel(width: int) -> str:
    return "无隐藏层" if width == 0 else str(width)


def save(fig, name):
    path = C.DIR_FIGS / name
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  saved {name}")


# ================================================================== 01
def fig_width_vs_acc(agg):
    codes = [c for c, _ in C.WIDTHS]
    xs = np.arange(len(codes))
    va = np.array([agg[c]["val_acc"] for c in codes]) * 100
    va_std = np.array([agg[c]["val_acc_std"] for c in codes]) * 100
    ta = np.array([agg[c]["test_acc"] for c in codes]) * 100
    ta_std = np.array([agg[c]["test_acc_std"] for c in codes]) * 100
    base = agg["E00"]["test_acc"] * 100
    w = 0.38

    fig, ax = plt.subplots(figsize=(10.4, 5.6))
    bars1 = ax.bar(xs - w / 2, va, w, yerr=va_std, capsize=2.6, color=ACCENT,
                   label="验证准确率（3 种子均值±标准差）", error_kw=dict(lw=1.0))
    bars2 = ax.bar(xs + w / 2, ta, w, yerr=ta_std, capsize=2.6, color="#f59e0b",
                   label="测试准确率（3 种子均值±标准差）", error_kw=dict(lw=1.0))
    ax.axhline(base, ls="--", lw=1.3, color="#b91c1c", zorder=0,
               label=f"无隐藏层基线 {base:.2f}%")
    for x, v, sd in zip(xs, va, va_std):
        ax.text(x - w / 2, v + sd + 0.28, f"{v:.1f}", ha="center", fontsize=7.6, color=INK)
    for x, v, sd in zip(xs, ta, ta_std):
        ax.text(x + w / 2, v + sd + 0.28, f"{v:.1f}", ha="center", fontsize=7.6, color="#92400e")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{c}\n{wlabel(w)}" for c, w in C.WIDTHS], fontsize=9.0)
    ax.set_xlabel("隐藏层宽度（神经元个数）", labelpad=6)
    ax.set_ylabel("准确率（%，纵轴自 82 起）")
    ax.set_ylim(82, 100)
    ax.set_title("隐藏层宽度与准确率：4 个神经元反而比没有隐藏层低 5.8 个点",
                 fontsize=13.2, pad=12)
    ax.grid(axis="y", color="#f1f5f9")
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, loc="upper left", fontsize=9.2, bbox_to_anchor=(0.0, 1.0))
    save(fig, "01_width_vs_acc.png")


# ================================================================== 02
def fig_width_vs_cost(agg):
    codes = [c for c, _ in C.WIDTHS]
    xs = np.arange(len(codes))
    labels = [f"{c}\n{wlabel(w)}" for c, w in C.WIDTHS]

    panels = [
        ("参数量", [agg[c]["params"] for c in codes], True, "{:,.0f}"),
        ("训练总耗时（秒）", [agg[c]["train_time_s"] for c in codes], False, "{:.1f}"),
        ("单张推理耗时（微秒）", [agg[c]["infer_ms_median"] * 1000 for c in codes], False, "{:.1f}"),
        ("权重文件大小（MB）", [agg[c]["model_bytes"] / 1048576 for c in codes], False, "{:.1f}"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 7.6))
    for ax, (title, vals, logy, fmt) in zip(axes.ravel(), panels):
        ax.plot(xs, vals, marker="o", ms=5.5, lw=2.0, color=ACCENT)
        if logy:
            ax.set_yscale("log")
        ax.set_title(title, fontsize=11.5)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=7.6)
        ax.set_xlim(-0.55, len(xs) - 0.45)
        ax.grid(axis="y", color="#f1f5f9")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for x, v in zip(xs, vals):
            ax.annotate(fmt.format(v), (x, v), textcoords="offset points", xytext=(0, 7),
                        ha="center", fontsize=7.2, color=GREY)
    fig.suptitle("宽度带来的代价：参数量、训练时间、推理延迟、模型体积", fontsize=13.5)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    save(fig, "02_width_vs_cost.png")


# ================================================================== 03
def fig_params_vs_acc(agg, summary):
    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    for i, (code, width) in enumerate(C.WIDTHS):
        for r in summary:
            if r["code"] != code:
                continue
            ax.scatter(float(r["params"]), float(r["test_acc"]) * 100, s=34,
                       color=W_COLORS[i], alpha=0.55, edgecolor="white", linewidth=0.6, zorder=3)
        ax.scatter(agg[code]["params"], agg[code]["test_acc"] * 100, s=150,
                   color=W_COLORS[i], edgecolor=INK, linewidth=1.1, zorder=4)
        dy, dx, ha = 13, 0, "center"
        if code == "E00":
            dy, dx, ha = -26, 6, "left"
        elif code == "E02":
            dy, dx, ha = 15, -6, "right"
        elif code == "E01":
            dy, dx, ha = 12, -8, "right"
        ax.annotate(f"{code}\n{wlabel(width)}", (agg[code]["params"], agg[code]["test_acc"] * 100),
                    textcoords="offset points", xytext=(dx, dy), ha=ha, fontsize=8,
                    color=INK)
    ax.set_xscale("log")
    ax.set_ylim(84.6, 99.4)
    ax.set_xlabel("参数量（对数轴）")
    ax.set_ylabel("测试准确率（%）")
    ax.set_title("参数量与准确率：3,190 参数的 4 神经元网络准确率最低", fontsize=13, pad=12)
    ax.grid(color="#f8fafc")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    save(fig, "03_params_vs_acc.png")


# ================================================================== 04
def fig_loss_curves():
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))
    for i, (code, width) in enumerate(C.WIDTHS):
        h = load_epochs(f"{code}_42")
        axes[0].plot(h["epoch"], h["train_loss"], lw=1.8, color=W_COLORS[i],
                     label=f"{code} ({wlabel(width)})")
        axes[1].plot(h["epoch"], h["val_loss"], lw=1.8, color=W_COLORS[i])
    for ax, t in zip(axes, ("训练集 Loss（种子 42）", "验证集 Loss（种子 42）")):
        ax.set_xlabel("Epoch")
        ax.set_ylabel("交叉熵损失")
        ax.set_title(t, fontsize=12)
        ax.grid(color="#f8fafc")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8, ncol=2)
    fig.suptitle("Loss 曲线：所有宽度在 30 epoch 内都还在下降，没有出现过拟合拐点", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "04_loss_curves.png")


# ================================================================== 05
def fig_acc_curves():
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))
    for i, (code, width) in enumerate(C.WIDTHS):
        h = load_epochs(f"{code}_42")
        axes[0].plot(h["epoch"], h["train_acc"] * 100, lw=1.8, color=W_COLORS[i],
                     label=f"{code} ({wlabel(width)})")
        axes[1].plot(h["epoch"], h["val_acc"] * 100, lw=1.8, color=W_COLORS[i])
    for ax, t in zip(axes, ("训练准确率（种子 42）", "验证准确率（种子 42）")):
        ax.set_xlabel("Epoch")
        ax.set_ylabel("准确率（%，纵轴自 82 起）")
        ax.set_title(t, fontsize=12)
        ax.grid(color="#f8fafc")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8, ncol=2)
    fig.suptitle("准确率曲线：4 个神经元第 3 轮就到顶，之后 27 轮原地抖动", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "05_acc_curves.png")


# ================================================================== 06
def tile(mats, ncol, nrow=None, gap=2, pad=1.0):
    """把 n 张 28x28 拼成网格；nrow 可强制固定行数，不足的格子留白。"""
    n, h, w = mats.shape
    nrow = nrow or (n + ncol - 1) // ncol
    canvas = np.full((nrow * h + (nrow - 1) * gap, ncol * w + (ncol - 1) * gap), pad,
                     dtype=np.float32)
    for i in range(n):
        r, c = divmod(i, ncol)
        canvas[r * (h + gap) : r * (h + gap) + h, c * (w + gap) : c * (w + gap) + w] = mats[i]
    return canvas


def fig_weight_evolution():
    """每个宽度只展示对输出影响最大的 8 个神经元（按最终 W2 对应列的二范数排序）。

    512 个神经元塞进一张图会糊成纹理，看不出结构；这里关心的是"这些模板长什么样"。
    """
    widths = list(C.SNAP_WIDTHS)
    epochs = list(C.SNAP_EPOCHS)
    n_show = 8

    fig, axes = plt.subplots(len(widths), len(epochs),
                             figsize=(2.95 * len(epochs), 1.85 * len(widths)))
    for ri, width in enumerate(widths):
        z = np.load(C.DIR_CKPT / f"{C.tag(width, 42)}.npz", allow_pickle=True)
        if width == 0:
            continue
        W2 = z["best_W2"]
        imp = np.linalg.norm(W2, axis=1)   # W2 形状是 (N, 10)，按隐藏神经元聚合
        idx = np.argsort(-imp)[: min(n_show, width)]
        # 同一行 5 个时刻共用色标，才能看出"从噪声长成结构"
        ref = z[f"snap_{C.SNAP_EPOCHS[-1]}"][:, idx].T
        vmax = np.percentile(np.abs(ref), 99) + 1e-9
        for ci, ep in enumerate(epochs):
            ax = axes[ri, ci]
            if f"snap_{ep}" not in z:
                ax.axis("off")
                continue
            W = z[f"snap_{ep}"][:, idx]              # (784, n_show)
            imgs = W.T.reshape(-1, 28, 28)
            canvas = tile(imgs, 4, nrow=2, gap=1, pad=0.0)
            ax.imshow(canvas, cmap=CMAP_DIV, vmin=-vmax, vmax=vmax,
                      interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color("#cbd5e1")
            if ri == 0:
                ax.set_title("初始化" if ep == 0 else f"Epoch {ep}", fontsize=10.5, pad=7)
            if ci == 0:
                ax.set_ylabel(f"宽度 {width}", fontsize=10.5, labelpad=8)
    fig.suptitle("第一层权的训练演化（红色=正权重，蓝色=负权重；每行取影响力最大的 8 个神经元）",
                 fontsize=13.2, y=0.995)
    fig.text(0.5, 0.012,
             "4 个神经元时模型只能学出低频的环状/十字模板；16 个才开始出现笔画级结构；128/512 的模板彼此差异更大、分工更细。",
             ha="center", fontsize=9.6, color=GREY)
    fig.tight_layout(rect=(0, 0.028, 1, 0.965))
    save(fig, "06_weight_evolution.png")


# ================================================================== 07
def fig_activation_heatmap():
    """固定 10 个样本（每个数字一张）在隐藏层的激活强度。

    每个神经元按自身最大激活归一化，才能看清"谁被哪个数字点亮"。
    """
    _, _, _, _, Xte, yte = data()
    pick = [np.where(yte == c)[0][0] for c in range(10)]
    Xs = Xte[pick]

    widths = [4, 16, 128, 512]
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 9.4))
    for ax, w in zip(axes.ravel(), widths):
        net = load_net(C.tag(w, 42), w)
        _, A, _ = net.forward(Xs)              # (10, N)
        img = A.T                              # (N, 10)
        norm = img / (img.max(axis=1, keepdims=True) + 1e-12)
        im = ax.imshow(norm, aspect="auto", cmap="magma", interpolation="nearest",
                       vmin=0, vmax=1)
        ax.set_xticks(range(10))
        ax.set_xticklabels([str(c) for c in range(10)], fontsize=9)
        ax.set_yticks(np.linspace(0, w - 1, min(w, 8)).astype(int))
        ax.set_xlabel("输入数字", fontsize=9.5)
        ax.set_ylabel("隐藏层神经元编号", fontsize=9.5)
        lit = (A > 0).mean() * 100
        ax.set_title(f"宽度 {w}：平均点亮 {lit:.1f}% 的神经元", fontsize=11)
        fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    fig.suptitle("同一批样本在不同宽度下的隐藏层激活（每行按自身最大值归一化）",
                 fontsize=13.2, y=0.98)
    fig.text(0.5, 0.015,
             "宽度 4 时 4 个神经元平均 3.7 个常亮，几乎没有稀疏性；宽度 128/512 只有约一半神经元被激活，并出现竖条纹——部分神经元只在特定数字上响应。",
             ha="center", fontsize=9.6, color=GREY)
    fig.tight_layout(rect=(0, 0.03, 1, 0.965))
    save(fig, "07_activation_heatmap.png")


# ================================================================== 08
def fig_pca():
    _, _, _, _, Xte, yte = data()
    rng = np.random.default_rng(0)
    sub = rng.choice(len(Xte), 3000, replace=False)
    Xs, ys = Xte[sub], yte[sub]

    widths = [4, 16, 128, 512]
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 10.4))
    for ax, w in zip(axes.ravel(), widths):
        net = load_net(C.tag(w, 42), w)
        _, A, _ = net.forward(Xs)
        Ac = A - A.mean(axis=0)
        U, S, _ = np.linalg.svd(Ac, full_matrices=False)
        pc = U[:, :2] * S[:2]
        ratio = (S ** 2 / np.sum(S ** 2))[:2] * 100
        for c in range(10):
            m = ys == c
            ax.scatter(pc[m, 0], pc[m, 1], s=5, color=CLS_COLORS[c], alpha=0.55,
                       linewidths=0, label=str(c))
        ax.set_title(f"宽度 {w}（前两主成分解释 {ratio.sum():.1f}% 方差）", fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(LIGHT)
    handles = [plt.Line2D([], [], marker="o", ls="", ms=6, color=CLS_COLORS[c],
                          label=str(c)) for c in range(10)]
    fig.legend(handles=handles, loc="lower center", ncol=10, frameon=False,
               fontsize=10, bbox_to_anchor=(0.5, 0.005))
    fig.suptitle("隐藏层特征的 PCA 二维投影（3000 个测试样本）", fontsize=13.2, y=0.97)
    fig.text(0.5, 0.055,
             "宽度 4 的前两维就占了 84% 方差，2D 图上反而看着最开——那是信息总量太小的错觉；宽度 128/512 前两维只占 28%，判别信息分散在高维里。2D 可分不等于分类准确率高。",
             ha="center", fontsize=9.8, color=GREY)
    fig.tight_layout(rect=(0, 0.075, 1, 0.955))
    save(fig, "08_pca.png")


# ================================================================== 09
def fig_errors():
    """每个宽度单独一张：6 个"最自信地错"的样本，配 10 类预测概率。

    拆成三张是因为 19 英寸宽的合并版缩小后完全看不清概率条。
    """
    _, _, _, _, Xte, yte = data()
    cases = [("E01", 4), ("E04", 32), ("E08", 512)]
    ncol = 6

    for code, w in cases:
        net = load_net(C.tag(w, 42), w)
        prob = net.predict_proba(Xte)
        pred = prob.argmax(axis=1)
        acc = (pred == yte).mean() * 100
        wrong = np.where(pred != yte)[0]
        conf = prob[wrong, pred[wrong]]
        pick = wrong[np.argsort(-conf)][:ncol]

        fig = plt.figure(figsize=(16.8, 4.2))
        outer = fig.add_gridspec(1, ncol, wspace=0.34, left=0.022, right=0.988,
                                 top=0.795, bottom=0.075)
        for ci, i in enumerate(pick):
            inner = outer[0, ci].subgridspec(2, 1, height_ratios=[1.05, 1.0], hspace=0.13)
            ax_img = fig.add_subplot(inner[0])
            ax_bar = fig.add_subplot(inner[1])
            ax_img.imshow(Xte[i].reshape(28, 28), cmap="gray_r", interpolation="nearest")
            ax_img.set_xticks([])
            ax_img.set_yticks([])
            for sp in ax_img.spines.values():
                sp.set_color("#cbd5e1")
            ax_img.set_title(f"真值 {yte[i]} → 预测 {pred[i]}", fontsize=10.5,
                             color="#b91c1c", pad=5)
            p = prob[i]
            colors = ["#d1d5db"] * 10
            colors[int(yte[i])] = "#16a34a"
            colors[int(pred[i])] = "#dc2626"
            ax_bar.barh(np.arange(10), p, color=colors, height=0.74)
            ax_bar.set_yticks(range(10))
            ax_bar.set_yticklabels([str(c) for c in range(10)], fontsize=8)
            ax_bar.invert_yaxis()
            ax_bar.set_xlim(0, 1.16)
            ax_bar.set_xticks([0, 0.5, 1])
            ax_bar.set_xticklabels(["0", "0.5", "1"], fontsize=7.6)
            for sp in ("top", "right", "left"):
                ax_bar.spines[sp].set_visible(False)
            ax_bar.tick_params(length=1.5, pad=1.5)
            for c_idx in (int(yte[i]), int(pred[i])):
                ax_bar.text(min(p[c_idx], 1.0) + 0.015, c_idx, f"{p[c_idx]:.2f}",
                            va="center", fontsize=7.6,
                            color="#16a34a" if c_idx == yte[i] else "#dc2626")
        fig.suptitle(f"{code}（宽度 {w}，种子 42，测试准确率 {acc:.2f}%）："
                     f"最「自信地错」的 6 个样本", fontsize=13, y=0.97)
        fig.text(0.5, -0.02, "绿色 = 真值类别，红色 = 模型预测类别，横轴为 softmax 概率",
                 ha="center", fontsize=9.6, color=GREY)
        save(fig, f"09_errors_{code}.png")


# ================================================================== 10
def fig_confusion():
    _, _, _, _, Xte, yte = data()
    cases = [("E00", 0), ("E01", 4), ("E04", 32), ("E08", 512)]
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 11.0))
    for ax, (code, w) in zip(axes.ravel(), cases):
        net = load_net(C.tag(w, 42), w)
        pred = net.predict(Xte)
        cm = np.zeros((10, 10), dtype=np.int64)
        np.add.at(cm, (yte, pred), 1)
        cmn = cm / cm.sum(axis=1, keepdims=True)
        im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(10):
            for j in range(10):
                if cmn[i, j] >= 0.005:
                    ax.text(j, i, f"{cmn[i, j] * 100:.0f}", ha="center", va="center",
                            fontsize=6.4, color="white" if cmn[i, j] > 0.55 else "#374151")
        acc = (pred == yte).mean() * 100
        ax.set_xticks(range(10))
        ax.set_yticks(range(10))
        ax.set_xticklabels([str(c) for c in range(10)], fontsize=8)
        ax.set_yticklabels([str(c) for c in range(10)], fontsize=8)
        ax.set_xlabel("预测", fontsize=9.5)
        ax.set_ylabel("真值", fontsize=9.5)
        ax.set_title(f"{code}（宽度 {w}）测试准确率 {acc:.2f}%", fontsize=11)
    fig.colorbar(im, ax=axes, fraction=0.022, pad=0.02, label="按真值行归一化后的比例")
    fig.suptitle("混淆矩阵：数值为行内百分比（每行加起来 100）", fontsize=13.2, y=0.955)
    save(fig, "10_confusion.png")


# ================================================================== 11
def fig_specialization():
    """两个能真正量化「分工」的指标，全部来自训练好的权重本身。

    左：每个隐藏神经元对 10 个输出类的投票集中度 = max_j |W2[j, k]| / sum_k |W2[j, k]|。
        完全平摊到 10 类 = 10%，只投给一类 = 100%。
    右：第一层模板两两之间的绝对相关系数，衡量「这 N 个神经元是不是在学同一件事」。
    """
    widths = [w for _, w in C.WIDTHS if w > 0]
    xs = np.arange(1, len(widths) + 1)
    labels = [f"{code}\n{w}" for code, w in C.WIDTHS if w > 0]
    rng = np.random.default_rng(0)

    vote = []
    corr = []
    for w in widths:
        z = np.load(C.DIR_CKPT / f"{C.tag(w, 42)}.npz", allow_pickle=True)
        W1, W2 = z["best_W1"], z["best_W2"]
        V = np.abs(W2) / np.abs(W2).sum(axis=1, keepdims=True)
        vote.append(V.max(axis=1) * 100)
        W1n = W1 / (np.linalg.norm(W1, axis=0, keepdims=True) + 1e-12)
        Cn = np.abs(W1n.T @ W1n)
        iu = np.triu_indices(len(Cn), k=1)
        vals = Cn[iu] * 100
        if len(vals) > 2500:
            vals = rng.choice(vals, 2500, replace=False)
        corr.append(vals)

    fig, axes = plt.subplots(1, 2, figsize=(14.6, 5.2))

    ax = axes[0]
    for x, v, w in zip(xs, vote, widths):
        jit = rng.normal(0, 0.055, len(v))
        ax.scatter(x + jit, v, s=10 if w > 32 else 26, alpha=0.5 if w > 32 else 0.85,
                   color=W_COLORS[widths.index(w) + 1], linewidths=0)
        ax.hlines(np.median(v), x - 0.26, x + 0.26, color="#b91c1c", lw=1.8, zorder=5)
        ax.annotate(f"{np.median(v):.0f}", (x, np.median(v)), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=8.4, color="#b91c1c")
    ax.axhline(10, ls="--", lw=1.1, color=GREY)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=8.6)
    ax.set_ylabel("投票集中度（%），10 = 完全平摊到 10 类")
    ax.set_title("左：宽度越大，越容易出现「只投一个类」的专家神经元", fontsize=11.5)
    ax.set_ylim(0, 62)

    ax = axes[1]
    for x, v, w in zip(xs, corr, widths):
        jit = rng.normal(0, 0.075, len(v))
        ax.scatter(x + jit, v, s=6 if w > 32 else 30, alpha=0.28 if w > 32 else 0.85,
                   color=W_COLORS[widths.index(w) + 1], linewidths=0)
        ax.hlines(np.median(v), x - 0.26, x + 0.26, color="#b91c1c", lw=1.8, zorder=5)
        ax.annotate(f"{np.median(v):.1f}", (x, np.median(v)), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=8.4, color="#b91c1c")
    ax.axhline(0, ls="--", lw=1.1, color=GREY)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=8.6)
    ax.set_ylabel("模板两两间的绝对相关系数（%），0 = 毫无重叠")
    ax.set_title("右：宽度 4 时 4 个模板高度雷同，等于只学了 1 个特征", fontsize=11.5)
    ax.set_ylim(-1, 34)

    for ax in axes:
        ax.grid(axis="y", color="#f1f5f9")
        ax.set_xlim(0.4, len(widths) + 0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.suptitle("训练出来的权重说明了 4 个神经元为什么反而更差", fontsize=13.2, y=1.0)
    fig.tight_layout()
    save(fig, "11_specialization.png")


# ================================================================== 12
def fig_same_digit():
    """同一个数字的不同写法，在隐藏层里是否得到相近的特征。

    取 8 张不同写法的 "3"，看宽度 128 模型对它们的激活指纹与两两余弦相似度。
    """
    _, _, _, _, Xte, yte = data()
    idx = np.where(yte == 3)[0][:8]
    Xs = Xte[idx]
    net = load_net(C.tag(128, 42), 128)
    _, A, _ = net.forward(Xs)                 # (8, 128)

    fig = plt.figure(figsize=(15.2, 8.6))
    outer = fig.add_gridspec(2, 2, height_ratios=[1.0, 3.3], hspace=0.28, wspace=0.20,
                             left=0.065, right=0.955, top=0.845, bottom=0.10)

    top_row = outer[0, :].subgridspec(1, 8, wspace=0.10)
    for k in range(8):
        ax = fig.add_subplot(top_row[0, k])
        ax.imshow(Xs[k].reshape(28, 28), cmap="gray_r", interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#cbd5e1")
        ax.set_title(f"#{k}", fontsize=9, pad=3)

    ax1 = fig.add_subplot(outer[1, 0])
    norm = (A / (A.max(axis=0, keepdims=True) + 1e-12)).T
    ax1.imshow(norm, aspect="auto", cmap="magma", interpolation="nearest", vmin=0, vmax=1)
    ax1.set_xticks(range(8))
    ax1.set_xticklabels([f"#{k}" for k in range(8)], fontsize=9)
    ax1.set_ylabel("128 个神经元编号", fontsize=9.5)
    ax1.set_title("左：隐藏层激活指纹（每行按自身最大值归一化，亮=激活）", fontsize=10.8,
                  pad=8)

    ax2 = fig.add_subplot(outer[1, 1])
    An = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)
    Sim = An @ An.T
    ax2.imshow(Sim, cmap="Blues", vmin=0, vmax=1)
    for i in range(8):
        for j in range(8):
            ax2.text(j, i, f"{Sim[i, j]:.2f}", ha="center", va="center", fontsize=8.2,
                     color="white" if Sim[i, j] > 0.62 else "#374151")
    ax2.set_xticks(range(8))
    ax2.set_yticks(range(8))
    ax2.set_xticklabels([f"#{k}" for k in range(8)], fontsize=9)
    ax2.set_yticklabels([f"#{k}" for k in range(8)], fontsize=9)
    off = Sim[~np.eye(8, dtype=bool)]
    ax2.set_title(f"右：两两余弦相似度（非对角均值 {off.mean():.2f}，"
                  f"最低 {off.min():.2f}）", fontsize=10.8, pad=8)

    fig.suptitle("同一个数字的不同写法在隐藏层里稳定吗", fontsize=13.4, y=0.945)
    fig.text(0.5, 0.018,
             f"同一类别的不同写法给出相近的特征：两两相似度 {off.min():.2f}~{off.max():.2f}"
             f"（均值 {off.mean():.2f}）。说明隐藏层抓的是与笔画位置无关的形状。",
             ha="center", fontsize=9.8, color=GREY)
    save(fig, "12_same_digit.png")


if __name__ == "__main__":
    print("生成图表……")
    agg = load_agg()
    summ = load_summary()
    fig_width_vs_acc(agg)
    fig_width_vs_cost(agg)
    fig_params_vs_acc(agg, summ)
    fig_loss_curves()
    fig_acc_curves()
    fig_weight_evolution()
    fig_activation_heatmap()
    fig_pca()
    fig_errors()
    fig_confusion()
    fig_specialization()
    fig_same_digit()
    print("全部图表完成")
