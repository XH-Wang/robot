"""编排全部实验：9 个宽度 x 3 个种子，逐条落盘，可随时中断重跑。

已完成的实验会被自动跳过，所以中断后直接再跑一次即可。

用法：
    python run_all.py            # 跑全部，跳过已完成
    python run_all.py --force    # 全部重跑
"""

import csv
import json
import sys

import numpy as np

import config as C
from train import run_one

SUMMARY = C.DIR_METRICS / "summary.csv"
FIELDS = ["tag", "code", "width", "seed", "params", "best_epoch", "val_acc", "test_acc",
          "test_loss", "train_time_s", "epoch_time_avg", "infer_ms_median",
          "infer_ms_p90", "model_bytes", "zero_ratio",
          "final_train_loss", "final_val_loss"]


def append_summary(row: dict):
    exists = SUMMARY.exists()
    with open(SUMMARY, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if not exists:
            w.writeheader()
        w.writerow({k: row.get(k) for k in FIELDS})


def main(force: bool):
    if force and SUMMARY.exists():
        SUMMARY.unlink()

    done_tags = set()
    if SUMMARY.exists():
        with open(SUMMARY, encoding="utf-8") as f:
            done_tags = {r["tag"] for r in csv.DictReader(f)}

    for code, width in C.WIDTHS:
        for seed in C.SEEDS:
            tag = f"{code}_{seed}"
            if tag in done_tags:
                print(f"[skip] {tag}")
                continue
            row = run_one(width, seed, force=force)
            if not row.get("skipped"):
                append_summary(row)
                done_tags.add(tag)

    aggregate()


def aggregate():
    """按宽度聚合 3 个种子的均值和标准差，写 aggregate.json 供报告使用。"""
    if not SUMMARY.exists():
        return
    with open(SUMMARY, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r.get("width") not in (None, "")]
    out = {}
    for code, width in C.WIDTHS:
        grp = [r for r in rows if int(r["width"]) == width]
        if not grp:
            continue

        def to_f(x):
            try:
                return float(x)
            except (TypeError, ValueError):
                return np.nan

        def stat(key):
            v = np.array([to_f(r.get(key)) for r in grp], dtype=float)
            if np.all(np.isnan(v)):
                return None, None
            m = float(np.nanmean(v))
            sd = float(np.nanstd(v, ddof=1)) if np.sum(~np.isnan(v)) > 1 else 0.0
            return m, sd

        rec = {"code": code, "width": width, "n_seed": len(grp)}
        for key in ("params", "val_acc", "test_acc", "test_loss", "train_time_s",
                    "infer_ms_median", "model_bytes", "zero_ratio"):
            m, sd = stat(key)
            rec[key] = m
            rec[key + "_std"] = sd
        rec["test_acc_list"] = [to_f(r.get("test_acc")) for r in grp]
        out[code] = rec

    with open(C.DIR_METRICS / "aggregate.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 78)
    print(f"{'编号':<5}{'宽度':>6}{'参数量':>11}{'验证准确率':>14}{'测试准确率':>14}{'训练(s)':>9}")
    print("-" * 78)
    for code, r in out.items():
        print(f"{code:<5}{r['width']:>6}{int(r['params']):>11,}"
              f"{r['val_acc'] * 100:>10.2f} +-{r['val_acc_std'] * 100:>4.2f}"
              f"{r['test_acc'] * 100:>10.2f} +-{r['test_acc_std'] * 100:>4.2f}"
              f"{r['train_time_s']:>9.1f}")
    print("=" * 78)


if __name__ == "__main__":
    main(force="--force" in sys.argv)
