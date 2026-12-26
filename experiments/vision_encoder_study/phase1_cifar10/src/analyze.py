"""Encoder 内部特征采集、卷积核权重、特征图可视化与推理性能测量。"""

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (ACT_DIR, CLASS_NAMES, CLASS_NAMES_ZH, CKPT_DIR, CONFIG_DIR,
                    EXTRA_RANDOM_TEST_COUNT, FIXED_TEST_INDICES, IMAGES_DIR,
                    METRICS_DIR, SPLIT_SEED, WEIGHTS_DIR)
from dataset import build_datasets
from model import SimpleCNN

STAT_LAYERS = ["Conv1", "ReLU1", "Pool1", "Conv2", "ReLU2", "Pool2"]


def check_device():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用：按实验纪律停止运行。")
    return torch.device("cuda:0")


def channel_stats(tensor_4d):
    """[1,C,H,W] -> 每通道 mean/max/min/std/zero_ratio/l2。"""
    t = tensor_4d[0].detach().cpu().numpy()
    rows = []
    for c in range(t.shape[0]):
        a = t[c].astype(np.float64)
        rows.append({
            "channel": c,
            "mean": float(a.mean()), "max": float(a.max()), "min": float(a.min()),
            "std": float(a.std()), "zero_ratio": float((a == 0).mean()),
            "l2": float(np.linalg.norm(a)),
        })
    return rows, t


def collect_sample(net, device, x, y, idx):
    with torch.no_grad():
        layers = net.forward_layers(x)
    logits = layers["Logits"][0].cpu().numpy().astype(np.float64)
    probs = layers["Softmax"][0].cpu().numpy().astype(np.float64)
    pred = int(probs.argmax())
    order = np.argsort(probs)[::-1]
    flat = layers["Flatten"][0].cpu().numpy().astype(np.float64)
    rec = {
        "test_index": idx,
        "true_class": int(y), "true_name": CLASS_NAMES[int(y)],
        "pred_class": pred, "pred_name": CLASS_NAMES[pred],
        "pred_confidence": float(probs[pred]),
        "second_class": int(order[1]), "second_name": CLASS_NAMES[int(order[1])],
        "second_probability": float(probs[order[1]]),
        "is_correct": bool(pred == int(y)),
        "logits": logits.tolist(),
        "softmax": probs.tolist(),
        "flatten_2048": {
            "values": flat.tolist(),
            "min": float(flat.min()), "max": float(flat.max()),
            "mean": float(flat.mean()), "std": float(flat.std()),
            "l2": float(np.linalg.norm(flat)),
            "zero_ratio": float((flat == 0).mean()),
        },
        "layers": {},
    }
    matrices = {"test_index": idx, "layers": {}}
    for name in STAT_LAYERS:
        rows, arr = channel_stats(layers[name])
        rec["layers"][name] = rows
        matrices["layers"][name] = arr.tolist()
    return rec, matrices, layers


def collect_weights(init_state, net):
    c1i = init_state["state_dict"]["encoder.0.weight"].detach().cpu().numpy().astype(np.float64)
    c1t = net.encoder[0].weight.detach().cpu().numpy().astype(np.float64)
    c1bi = init_state["state_dict"]["encoder.0.bias"].detach().cpu().numpy().astype(np.float64)
    c1bt = net.encoder[0].bias.detach().cpu().numpy().astype(np.float64)
    conv1 = []
    for k in range(16):
        conv1.append({
            "kernel": k,
            "init_matrix": c1i[k].tolist(),
            "trained_matrix": c1t[k].tolist(),
            "init_bias": float(c1bi[k]), "trained_bias": float(c1bt[k]),
            "init_l2": float(np.linalg.norm(c1i[k])),
            "trained_l2": float(np.linalg.norm(c1t[k])),
            "delta_l2": float(np.linalg.norm(c1t[k] - c1i[k])),
        })

    c2t = net.encoder[3].weight.detach().cpu().numpy().astype(np.float64)
    c2b = net.encoder[3].bias.detach().cpu().numpy().astype(np.float64)
    chosen_out = [0, 1, 2, 3]
    conv2 = []
    for oc in chosen_out:
        ch = []
        for ic in range(16):
            w = c2t[oc, ic]
            ch.append({"in_channel": ic, "matrix": w.tolist(),
                       "l2": float(np.linalg.norm(w))})
        conv2.append({"out_channel": oc, "bias": float(c2b[oc]),
                      "input_channel_weights": ch})
    return {
        "conv1": conv1,
        "conv1_all_bias_l2": {
            "init_bias": c1bi.tolist(), "trained_bias": c1bt.tolist(),
            "delta_bias_l2": float(np.linalg.norm(c1bt - c1bi)),
        },
        "conv2_shape": list(c2t.shape),
        "conv2_chosen_out_channels": chosen_out,
        "conv2": conv2,
    }


def _cmap_for(arr):
    if arr.min() >= 0 and (arr.max() - arr.min()) > 0:
        return "gray_r", (0.0, float(np.percentile(arr, 99.5)))
    v = float(np.max(np.abs(arr)))
    return "coolwarm", (-v if v > 0 else -1.0, v if v > 0 else 1.0)


def _panel(ax, img2d, title, cmap=None, vmin=None, vmax=None):
    if cmap is None:
        cmap, (vmin, vmax) = _cmap_for(img2d)
    ax.imshow(img2d, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_title(title, fontsize=6, pad=2)
    ax.axis("off")


def visualize_sample(idx, rgb, layers, rec):
    true_name = CLASS_NAMES[rec["true_class"]]
    pred_name = CLASS_NAMES[rec["pred_class"]]
    tag = f"test#{idx} | true={true_name} | pred={pred_name}"

    # 1) 原始 RGB
    fig, ax = plt.subplots(figsize=(3.2, 3.2))
    ax.imshow(rgb)
    ax.set_title(f"Original RGB | {tag}", fontsize=9)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(ACT_DIR / f"sample{idx:04d}_original_rgb.png", dpi=130)
    plt.close(fig)

    # Conv1 16 张 / Pool1 16 张 / Conv2 32 张 / Pool2 32 张
    for layer_name, ncols in [("Conv1", 4), ("ReLU1", 4), ("Pool1", 4),
                              ("Conv2", 8), ("ReLU2", 8), ("Pool2", 8)]:
        arr = layers[layer_name][0].detach().cpu().numpy()
        n = arr.shape[0]
        nrows = (n + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 2.3, nrows * 2.3))
        axes = np.atleast_1d(axes).ravel()
        for c in range(n):
            _panel(axes[c], arr[c], f"{layer_name} ch{c:02d} | {tag}")
        for c in range(n, len(axes)):
            axes[c].axis("off")
        fig.suptitle(f"{layer_name} feature maps | {tag}", fontsize=9)
        fig.tight_layout()
        fig.savefig(ACT_DIR / f"sample{idx:04d}_{layer_name.lower()}_maps.png", dpi=110)
        plt.close(fig)

    # 不同层特征图对比（每层取 4 个代表通道）
    sel = [("Conv1", 0), ("Conv1", 1), ("ReLU1", 0), ("Pool1", 0),
           ("Conv2", 0), ("Conv2", 1), ("ReLU2", 0), ("Pool2", 0)]
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.8))
    for ax, (ln, ch) in zip(axes.ravel(), sel):
        arr = layers[ln][0, ch].detach().cpu().numpy()
        _panel(ax, arr, f"{ln} ch{ch:02d} | {tag}")
    fig.suptitle(f"Cross-layer comparison | {tag}", fontsize=9)
    fig.tight_layout()
    fig.savefig(ACT_DIR / f"sample{idx:04d}_layer_comparison.png", dpi=120)
    plt.close(fig)


def visualize_kernels(weights):
    # encoder.0.weight: [16 输出通道, 3 输入通道, 3, 3]
    c1i = np.array([k["init_matrix"] for k in weights["conv1"]])
    c1t = np.array([k["trained_matrix"] for k in weights["conv1"]])
    for name, arr, suffix in [("init", c1i, "init"), ("trained", c1t, "trained"),
                              ("delta", c1t - c1i, "delta")]:
        fig, axes = plt.subplots(16, 3, figsize=(6.6, 22))
        v = float(np.max(np.abs(arr)))
        for k in range(16):
            for ic in range(3):
                ax = axes[k, ic]
                ax.imshow(arr[k, ic], cmap="coolwarm", vmin=-v, vmax=v, interpolation="nearest")
                if ic == 0:
                    ax.set_ylabel(f"out{k:02d}", fontsize=7)
                if k == 0:
                    ax.set_title(f"in_ch{ic}", fontsize=8)
                if name != "delta":
                    for yy in range(3):
                        for xx in range(3):
                            ax.text(xx, yy, f"{arr[k, ic, yy, xx]:.2f}", ha="center", va="center",
                                    fontsize=4.0, color="black")
                ax.set_xticks([])
                ax.set_yticks([])
        fig.suptitle(f"Conv1 kernel weights heatmap ({name}): 16 out x 3 in x 3x3", fontsize=10)
        fig.tight_layout()
        fig.savefig(ACT_DIR / f"conv1_kernel_heatmap_{suffix}.png", dpi=110)
        plt.close(fig)


def show_random20_train(train_ds):
    rng = np.random.default_rng(SPLIT_SEED)
    idx = rng.choice(len(train_ds), size=20, replace=False).tolist()
    fig, axes = plt.subplots(4, 5, figsize=(10, 8.5))
    rows = []
    for ax, i in zip(axes.ravel(), idx):
        x, y = train_ds[i]
        rgb = (x.numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
        ax.imshow(rgb)
        ax.set_title(f"#{i} {y}:{CLASS_NAMES[y]}", fontsize=7)
        ax.axis("off")
        rows.append({"train_subset_index": i, "class_id": y, "class_name": CLASS_NAMES[y]})
    fig.suptitle("20 random training images (split seed 20261226)", fontsize=10)
    fig.tight_layout()
    fig.savefig(IMAGES_DIR / "train_random20.png", dpi=120)
    plt.close(fig)
    return rows


def percentile_stats(vals):
    a = np.asarray(vals, dtype=np.float64)
    return {
        "mean_ms": float(a.mean()), "p50_ms": float(np.percentile(a, 50)),
        "p95_ms": float(np.percentile(a, 95)), "p99_ms": float(np.percentile(a, 99)),
        "std_ms": float(a.std(ddof=0)),
        "throughput_samples_per_s": float(1000.0 * (len(a) * int(BATCH_SIZE_INNER[0])) / a.sum()),
    }


BATCH_SIZE_INNER = [0]


def inference_benchmark(net, device):
    net.eval()
    net_cpu = SimpleCNN()
    net_cpu.load_state_dict({k: v.detach().cpu().clone() for k, v in net.state_dict().items()})
    net_cpu.eval()
    warmup, repeats = 20, 100
    results = []
    for bs in [1, 8, 32, 128]:
        BATCH_SIZE_INNER[0] = bs
        x_cpu = torch.randn(bs, 3, 32, 32, dtype=torch.float32)
        x_gpu = x_cpu.to(device)

        # 1) CPU 纯模型推理
        with torch.no_grad():
            for _ in range(5):
                net_cpu(x_cpu)
            ts = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                net_cpu(x_cpu)
                ts.append((time.perf_counter() - t0) * 1000.0)
        cpu_stats = percentile_stats(ts)

        # 2) CUDA 纯模型推理（GPU 张量，CUDA 同步计时）
        with torch.no_grad():
            for _ in range(warmup):
                net(x_gpu)
            torch.cuda.synchronize(device)
            ts = []
            for _ in range(repeats):
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                net(x_gpu)
                torch.cuda.synchronize(device)
                ts.append((time.perf_counter() - t0) * 1000.0)
        cuda_stats = percentile_stats(ts)

        # 3) CUDA 端到端（含 CPU->GPU 传输，CUDA 同步计时）
        with torch.no_grad():
            for _ in range(warmup):
                _ = net(x_cpu.to(device, non_blocking=False))
            torch.cuda.synchronize(device)
            ts = []
            for _ in range(repeats):
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                xg = x_cpu.to(device, non_blocking=False)
                net(xg)
                torch.cuda.synchronize(device)
                ts.append((time.perf_counter() - t0) * 1000.0)
        e2e_stats = percentile_stats(ts)

        # 峰值显存
        torch.cuda.reset_peak_memory_stats(device)
        with torch.no_grad():
            out = net(x_gpu)
            torch.cuda.synchronize(device)
        peak_mib = torch.cuda.max_memory_allocated(device) / 1024 ** 2

        results.append({
            "batch_size": bs, "warmup": warmup, "repeats": repeats,
            "cpu_pure": cpu_stats,
            "cuda_pure": cuda_stats,
            "cuda_e2e_with_transfer": e2e_stats,
            "transfer_overhead_ms_mean": e2e_stats["mean_ms"] - cuda_stats["mean_ms"],
            "gpu_peak_allocated_mib": float(peak_mib),
        })
    return {"warmup": warmup, "repeats": repeats, "results": results}


def main():
    device = check_device()
    ck = torch.load(CKPT_DIR / "s42_best.pt", map_location=device, weights_only=False)
    init_state = torch.load(WEIGHTS_DIR / "s42_init.pt", map_location=device, weights_only=False)
    net = SimpleCNN().to(device)
    net.load_state_dict(ck["model_state_dict"])
    net.eval()
    print("loaded best checkpoint seed=42 epoch=", ck["best_epoch"], "device=", device, flush=True)

    train_ds, val_ds, test_ds, _, _ = build_datasets()

    # 随机展示 20 张训练图片
    random20 = show_random20_train(train_ds)

    # 固定 10 张测试样本
    rng = np.random.default_rng(SPLIT_SEED)
    pool = [i for i in range(len(test_ds)) if i not in FIXED_TEST_INDICES]
    extra = sorted(rng.choice(pool, size=EXTRA_RANDOM_TEST_COUNT, replace=False).tolist())
    fixed_indices = FIXED_TEST_INDICES + extra
    print("fixed test indices:", fixed_indices, flush=True)

    samples, matrices_all, visualize_layers = [], {}, {}
    for idx in fixed_indices:
        x, y = test_ds[idx]
        xb = x.unsqueeze(0).to(device)
        rec, mat, layers = collect_sample(net, device, xb, y, idx)
        samples.append(rec)
        matrices_all[str(idx)] = mat
        visualize_layers[str(idx)] = layers
        rgb = (x.numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
        visualize_sample(idx, rgb, layers, rec)
        print(f"sample {idx}: true={rec['true_name']} pred={rec['pred_name']} "
              f"conf={rec['pred_confidence']:.6f}", flush=True)

    weights = collect_weights(init_state, net)
    visualize_kernels(weights)

    inference = inference_benchmark(net, device)

    out = {
        "checkpoint": {"seed": 42, "best_epoch": ck["best_epoch"],
                       "best_val_acc": ck["best_val_acc"], "best_val_loss": ck["best_val_loss"]},
        "random20_train": random20,
        "fixed_test_indices": fixed_indices,
        "extra_random_seed": SPLIT_SEED,
        "samples": samples,
        "weights": weights,
        "inference": inference,
    }
    (METRICS_DIR / "analysis.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    (METRICS_DIR / "feature_matrices.json").write_text(
        json.dumps(matrices_all, ensure_ascii=False), encoding="utf-8")
    (CONFIG_DIR / "analysis_config.json").write_text(json.dumps({
        "checkpoint_seed": 42,
        "fixed_indices": FIXED_TEST_INDICES,
        "extra_random_count": EXTRA_RANDOM_TEST_COUNT,
        "extra_random_seed": SPLIT_SEED,
        "extra_random_indices": extra,
        "all_fixed_indices": fixed_indices,
        "inference_warmup": inference["warmup"],
        "inference_repeats": inference["repeats"],
        "macs_definition": "1 multiply-add = 1 MAC; excludes ReLU/pool comparisons and bias adds",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("analysis done, files written.", flush=True)


if __name__ == "__main__":
    main()
