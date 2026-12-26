"""把散落在 out/ 里的所有真实结果汇总成 report_data.json，供 report.py 直接引用。

不在这里做任何新的训练，只做读取与统计，保证报告里的每个数字都能追溯到原始文件。
"""

import json
import os
import platform
import subprocess

import numpy as np

import config as C
from data import load


def sh(cmd: str) -> str:
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True,
                              timeout=10).stdout.strip()
    except Exception:
        return ""


def environment() -> dict:
    mem = sh("sysctl -n hw.memsize")
    return {
        "cpu": sh("sysctl -n machdep.cpu.brand_string") or "未知",
        "cores": os.cpu_count(),
        "mem_gb": round(int(mem) / 1024 ** 3, 1) if mem.isdigit() else None,
        "os": f"macOS {platform.mac_ver()[0]}",
        "arch": platform.machine(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "blas": "Accelerate（macOS 系统自带 BLAS）",
        "threads_env": os.environ.get("OMP_NUM_THREADS") or "未显式设置（NumPy 默认用满 8 核）",
    }


def main():
    agg = json.loads((C.DIR_METRICS / "aggregate.json").read_text(encoding="utf-8"))
    _, _, _, _, Xte, yte = load()
    rng = np.random.default_rng(0)
    sub = rng.choice(len(Xte), 3000, replace=False)

    out = {"env": environment(), "config": {
        "n_train": C.N_TRAIN, "n_val": C.N_VAL, "batch": C.BATCH, "lr": C.LR,
        "epochs": C.EPOCHS, "seeds": list(C.SEEDS), "split_seed": C.SPLIT_SEED,
    }, "widths": {}, "confusion": {}, "weights": {}, "pca": {}, "activation": {}}

    base_acc = agg["E00"]["test_acc"]

    for code, width in C.WIDTHS:
        a = agg[code]
        rec = {
            "code": code, "width": width,
            "params": int(a["params"]),
            "val_acc": a["val_acc"], "val_acc_std": a["val_acc_std"],
            "test_acc": a["test_acc"], "test_acc_std": a["test_acc_std"],
            "test_acc_list": a["test_acc_list"],
            "test_loss": a["test_loss"],
            "train_time": a["train_time_s"],
            "infer_ms": a["infer_ms_median"],
            "model_kb": a["model_bytes"] / 1024,
            "zero_ratio": a["zero_ratio"],
        }
        z = np.load(C.DIR_CKPT / f"{C.tag(width, 42)}.npz", allow_pickle=True)
        rec["best_epoch"] = int(z["best_epoch"]) if "best_epoch" in z else None

        hist = np.genfromtxt(C.DIR_METRICS / f"{C.tag(width, 42)}.csv",
                             delimiter=",", names=True)
        rec["final_train_loss"] = float(hist["train_loss"][-1])
        rec["final_val_loss"] = float(hist["val_loss"][-1])
        rec["val_loss_min"] = float(hist["val_loss"].min())
        rec["val_loss_min_epoch"] = int(hist["epoch"][hist["val_loss"].argmin()])
        rec["first_epoch_to_90"] = (int(hist["epoch"][hist["val_acc"] >= 0.90][0])
                                    if (hist["val_acc"] >= 0.90).any() else None)

        # ---- 冗余神经元：在验证集上几乎从不激活的比例（宽度 0 没有隐藏层，跳过）
        if width > 0:
            act = np.load(C.DIR_METRICS / f"{C.tag(width, 42)}_act.npz", allow_pickle=True)
            zr = act["zero_ratio_per_neuron"]
            rec["dead_ratio"] = float((zr > 0.95).mean())
            rec["low_act_ratio"] = float((zr > 0.80).mean())
            rec["mean_lit_ratio"] = float(1 - zr.mean())
        else:
            rec["dead_ratio"] = rec["low_act_ratio"] = rec["mean_lit_ratio"] = None

        # ---- 权重量化：投票集中度 + 模板相关性
        if width > 0:
            W1, W2 = z["best_W1"], z["best_W2"]
            V = np.abs(W2) / np.abs(W2).sum(axis=1, keepdims=True)
            top = V.max(axis=1)
            rec["vote_median"] = float(np.median(top))
            rec["vote_max"] = float(top.max())
            W1n = W1 / (np.linalg.norm(W1, axis=0, keepdims=True) + 1e-12)
            Cn = np.abs(W1n.T @ W1n)
            iu = np.triu_indices(len(Cn), k=1)
            rec["w1_corr_median"] = float(np.median(Cn[iu]))
        else:
            rec["vote_median"] = rec["vote_max"] = rec["w1_corr_median"] = None

        # ---- 边界收益
        rec["gain_over_base"] = (a["test_acc"] - base_acc) * 100
        rec["acc_per_100k"] = (a["test_acc"] - base_acc) * 100 / (a["params"] / 1e5) \
            if width > 0 else None

        out["widths"][code] = rec

        # ---- 混淆矩阵：按行准确率 + 最严重的混淆对
        if width > 0:
            a1 = np.maximum(Xte @ z["best_W1"] + z["best_b1"], 0.0)
            z2 = a1 @ z["best_W2"] + z["best_b2"]
        else:
            z2 = Xte @ z["best_W2"] + z["best_b2"]
        pred = z2.argmax(axis=1)
        cm = np.zeros((10, 10), dtype=np.int64)
        np.add.at(cm, (yte, pred), 1)
        cmn = cm / cm.sum(axis=1, keepdims=True)
        pairs = []
        for i in range(10):
            for j in range(10):
                if i != j and cmn[i, j] > 0.02:
                    pairs.append({"true": i, "pred": j, "pct": round(cmn[i, j] * 100, 1)})
        pairs.sort(key=lambda d: -d["pct"])
        out["confusion"][code] = {
            "row_acc": [round(v * 100, 2) for v in cmn.diagonal()],
            "top_pairs": pairs[:6],
            "acc": round((pred == yte).mean() * 100, 2),
        }

        # ---- PCA（与 08 图同一批 3000 样本，同一算法）
        if width > 0:
            a1s = np.maximum(Xte[sub] @ z["best_W1"] + z["best_b1"], 0.0)
            Ac = a1s - a1s.mean(axis=0)
            _, S, _ = np.linalg.svd(Ac, full_matrices=False)
            ev = (S ** 2) / np.sum(S ** 2)
            out["pca"][code] = {"pc1": float(ev[0] * 100), "pc2": float(ev[1] * 100),
                                "top2": float((ev[0] + ev[1]) * 100)}

    # ---- 宽度翻倍带来的边际收益
    margin = []
    for (c0, w0), (c1, w1) in zip(list(C.WIDTHS)[1:-1], list(C.WIDTHS)[2:]):
        a0, a1 = out["widths"][c0], out["widths"][c1]
        margin.append({
            "from": f"{c0}({w0})", "to": f"{c1}({w1})",
            "d_acc": round((a1["test_acc"] - a0["test_acc"]) * 100, 3),
            "d_params": a1["params"] - a0["params"],
            "d_train": round(a1["train_time"] - a0["train_time"], 2),
        })
    out["marginal"] = margin

    # ---- 达到各准确率门槛的最小宽度
    thresholds = {}
    for th in (0.92, 0.95, 0.96, 0.97, 0.975):
        hit = [w for c, w in C.WIDTHS
               if w > 0 and out["widths"][c]["test_acc"] >= th]
        thresholds[f"{th * 100:.1f}"] = min(hit) if hit else None
    out["thresholds"] = thresholds

    out["total_train_time"] = sum(v["train_time"] for v in out["widths"].values())

    path = C.DIR_METRICS / "report_data.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"写出 {path}")

    print(f"\n{'编号':<5}{'宽度':>5}{'参数':>10}{'测试acc':>10}{'死神经元':>9}"
          f"{'投票中位':>9}{'模板相关':>9}{'PC1+2':>8}")
    for code, w in C.WIDTHS:
        r = out["widths"][code]
        dr = f"{r['dead_ratio'] * 100:.1f}%" if r["dead_ratio"] is not None else "-"
        vm = f"{r['vote_median'] * 100:.1f}%" if r["vote_median"] is not None else "-"
        wc = f"{r['w1_corr_median'] * 100:.1f}%" if r["w1_corr_median"] is not None else "-"
        pc = f"{out['pca'][code]['top2']:.1f}%" if code in out["pca"] else "-"
        print(f"{code:<5}{w:>5}{r['params']:>10,}{r['test_acc'] * 100:>9.2f}%"
              f"{dr:>9}{vm:>9}{wc:>9}{pc:>8}")
    print("\n门槛最小宽度:", thresholds)
    print("总训练耗时: %.1f 秒" % out["total_train_time"])


if __name__ == "__main__":
    main()
