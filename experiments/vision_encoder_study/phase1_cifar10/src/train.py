"""在 RTX 2060 CUDA 上训练 SimpleCNN（支持断点续训、逐轮落盘）。"""

import argparse
import csv
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (BATCH_SIZE, CKPT_DIR, CONFIG_DIR, EPOCHS, LR, METRICS_DIR,
                    MOMENTUM, NUM_WORKERS, PIN_MEMORY, SEEDS, WEIGHT_DECAY,
                    WEIGHTS_DIR)
from dataset import build_datasets, make_epoch_train_loader, make_eval_loader
from model import build_model, layer_table


def get_env_info():
    import matplotlib
    import torchvision
    info = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "pytorch": torch.__version__,
        "torchvision": torchvision.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "numpy": np.__version__,
        "matplotlib": matplotlib.__version__,
        "os": platform.platform(),
        "os_pretty": subprocess.check_output(["bash", "-lc", ". /etc/os-release; echo $PRETTY_NAME"],
                                             text=True).strip(),
        "cpu_model": [l.split(":", 1)[1].strip() for l in
                      Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines()
                      if l.startswith("model name")][0],
        "cpu_logical_cores": os.cpu_count(),
    }
    with open("/proc/meminfo", encoding="utf-8") as f:
        for line in f:
            if line.startswith("MemTotal:"):
                info["system_ram_gb"] = round(int(line.split()[1]) / 1024 ** 2, 3)
                break
    info["nvidia_driver"] = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True).strip()
    info["gpu_name"] = torch.cuda.get_device_name(0)
    p = torch.cuda.get_device_properties(0)
    info["gpu_vram_gb"] = round(p.total_memory / 1024 ** 3, 6)
    info["gpu_vram_mib"] = round(p.total_memory / 1024 ** 2, 1)
    info["gpu_multiprocessors"] = p.multi_processor_count
    info["gpu_compute_capability"] = f"{p.major}.{p.minor}"
    info["dataloader_num_workers"] = NUM_WORKERS
    info["dataloader_pin_memory"] = PIN_MEMORY
    info["amp"] = False
    info["dtype"] = "float32"
    return info


def check_device():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用：按实验纪律停止运行，不静默切换 CPU。")
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    return dev


@torch.no_grad()
def evaluate_loss_acc(model, loader, device, criterion):
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        loss = criterion(logits, y)
        bs = y.size(0)
        total_loss += loss.item() * bs
        correct += (logits.argmax(dim=1) == y).sum().item()
        n += bs
    return total_loss / n, correct / n


def train_one_seed(seed, epochs=EPOCHS, batch_size=BATCH_SIZE, resume=False):
    device = check_device()
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    train_ds, val_ds, test_ds, train_idx, val_idx = build_datasets()
    val_loader = make_eval_loader(val_ds, batch_size=batch_size)
    test_loader = make_eval_loader(test_ds, batch_size=batch_size)

    cfg = {
        "seed": seed, "device": str(device), "dtype": "float32",
        "batch_size": batch_size, "epochs": epochs,
        "optimizer": "SGD", "lr": LR, "momentum": MOMENTUM,
        "weight_decay": WEIGHT_DECAY, "loss": "CrossEntropyLoss",
        "amp": False, "data_augmentation": False, "dropout": False,
        "batchnorm": False, "num_workers": NUM_WORKERS, "pin_memory": PIN_MEMORY,
        "cudnn_deterministic": True, "cudnn_benchmark": False,
        "split_seed": 20261226, "train_size": len(train_ds), "val_size": len(val_ds),
        "test_size": len(test_ds),
        "train_order": "RandomState(seed*1000+epoch).permutation(45000)",
        "init": {
            "conv": "kaiming_normal_(mode=fan_out, nonlinearity=relu, a=0), bias=0",
            "output_linear": "kaiming_uniform_(a=sqrt(5)) [PyTorch nn.Linear 默认], bias=0",
        },
        "best_criterion": "最高验证准确率；相同则取验证 Loss 更低者",
    }
    (CONFIG_DIR / f"train_config_s{seed}.json").write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    model = build_model(seed).to(device)
    init_path = WEIGHTS_DIR / f"s{seed}_init.pt"
    if not init_path.is_file():
        torch.save({"seed": seed, "state_dict": model.state_dict()}, init_path)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM,
                                weight_decay=WEIGHT_DECAY)

    csv_path = METRICS_DIR / f"s{seed}_epochs.csv"
    last_path = CKPT_DIR / f"s{seed}_last.pt"
    best_path = CKPT_DIR / f"s{seed}_best.pt"

    start_epoch = 1
    best_acc = -1.0
    best_loss = float("inf")
    best_epoch = -1
    history = []
    if resume and last_path.is_file():
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        start_epoch = ck["epoch"] + 1
        best_acc = ck["best_val_acc"]
        best_loss = ck["best_val_loss"]
        best_epoch = ck["best_epoch"]
        history = ck["history"]
        print(f"[resume] seed={seed} 从 epoch {start_epoch} 继续，best_epoch={best_epoch}", flush=True)
    elif csv_path.is_file():
        csv_path.unlink()

    t_total = time.perf_counter()
    for epoch in range(start_epoch, epochs + 1):
        t0 = time.perf_counter()
        torch.cuda.reset_peak_memory_stats(device)
        train_loader = make_epoch_train_loader(train_ds, seed, epoch, batch_size=batch_size)
        model.train()
        run_loss, correct, n = 0.0, 0, 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            bs = y.size(0)
            run_loss += loss.item() * bs
            correct += (logits.argmax(dim=1) == y).sum().item()
            n += bs
        train_loss = run_loss / n
        train_acc = correct / n
        val_loss, val_acc = evaluate_loss_acc(model, val_loader, device, criterion)
        epoch_sec = time.perf_counter() - t0
        peak_alloc = torch.cuda.max_memory_allocated(device) / 1024 ** 2
        peak_reserved = torch.cuda.max_memory_reserved(device) / 1024 ** 2

        is_best = (val_acc > best_acc) or (abs(val_acc - best_acc) < 1e-12 and val_loss < best_loss)
        if is_best:
            best_acc, best_loss, best_epoch = val_acc, val_loss, epoch

        row = {
            "epoch": epoch, "seed": seed,
            "train_loss": f"{train_loss:.8f}", "train_acc": f"{train_acc:.8f}",
            "val_loss": f"{val_loss:.8f}", "val_acc": f"{val_acc:.8f}",
            "epoch_seconds": f"{epoch_sec:.4f}",
            "gpu_peak_allocated_mib": f"{peak_alloc:.3f}",
            "gpu_peak_reserved_mib": f"{peak_reserved:.3f}",
            "is_best": int(is_best),
        }
        history.append(row)
        write_header = not csv_path.is_file()
        with csv_path.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header:
                w.writeheader()
            w.writerow(row)

        state = {
            "seed": seed, "epoch": epoch, "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_acc": best_acc, "best_val_loss": best_loss, "best_epoch": best_epoch,
            "history": history, "config": cfg,
        }
        torch.save(state, last_path)
        if is_best:
            torch.save(state, best_path)
        print(f"seed={seed} ep={epoch:02d} train_loss={train_loss:.5f} train_acc={train_acc:.4f} "
              f"val_loss={val_loss:.5f} val_acc={val_acc:.4f} t={epoch_sec:.2f}s "
              f"peak={peak_alloc:.1f}MiB best={best_epoch}", flush=True)

    total_sec = time.perf_counter() - t_total
    best_ck = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ck["model_state_dict"])
    test_loss, test_acc = evaluate_loss_acc(model, test_loader, device, criterion)
    summary = {
        "seed": seed, "config": cfg,
        "total_train_seconds": round(total_sec, 3),
        "best_epoch": best_epoch, "best_val_acc": best_acc, "best_val_loss": best_loss,
        "final_train_acc": float(history[-1]["train_acc"]),
        "final_train_loss": float(history[-1]["train_loss"]),
        "final_val_acc": float(history[-1]["val_acc"]),
        "final_val_loss": float(history[-1]["val_loss"]),
        "best_ckpt_test_loss": test_loss, "best_ckpt_test_acc": test_acc,
        "last_epoch_gpu_peak_allocated_mib": float(history[-1]["gpu_peak_allocated_mib"]),
        "last_epoch_gpu_peak_reserved_mib": float(history[-1]["gpu_peak_reserved_mib"]),
        "init_weights_file": str(init_path),
        "best_ckpt_file": str(best_path),
        "last_ckpt_file": str(last_path),
        "layer_table": layer_table(1),
    }
    (METRICS_DIR / f"s{seed}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] seed={seed} test_acc(best ckpt)={test_acc:.6f} best_epoch={best_epoch} "
          f"total={total_sec:.2f}s", flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    dev = check_device()
    env = get_env_info()
    (CONFIG_DIR / "environment.json").write_text(
        json.dumps(env, ensure_ascii=False, indent=2), encoding="utf-8")
    (CONFIG_DIR / "layer_table.json").write_text(
        json.dumps(layer_table(1), ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== ENVIRONMENT ===", flush=True)
    print(json.dumps(env, ensure_ascii=False, indent=2), flush=True)
    print("=== PRECHECK ON", dev, "===", flush=True)
    from model import verify_forward_shapes
    print(json.dumps(verify_forward_shapes(dev), indent=2), flush=True)

    seeds = SEEDS if args.all else ([args.seed] if args.seed is not None else SEEDS)
    for s in seeds:
        train_one_seed(s, epochs=args.epochs, batch_size=args.batch_size, resume=args.resume)


if __name__ == "__main__":
    main()
