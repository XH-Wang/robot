"""跑完第二阶段全部实验并汇总。

A 组（MLP 32/128/256）直接复用第一阶段产物：
  - 逐 epoch 指标：../out/metrics/E0x_{seed}.csv
  - 最终指标    ：../out/metrics/summary.csv
  - 权重        ：../out/ckpt/E0x_{seed}.npz（含 best_W1/b1/W2/b2）
这些实验的数据划分、batch、lr、epoch、种子与本阶段完全一致，因此不必重训。

B/C/D 组共 10 个模型 × 3 种子 = 30 次训练在此执行。
"""

import csv
import json

import numpy as np

import config as C
import train

FIELDS_A = ["epoch", "train_loss", "val_loss", "train_acc", "val_acc", "epoch_time"]


def eval_phase1_mlp(p1code, seed, width):
    """直接从 checkpoint 重算第一阶段的 MLP 测试表现。

    为什么不用 summary.csv：那份汇总漏了 E06_42 一行（26/27 行），
    而 checkpoint 与逐 epoch CSV 都完整，重算更快也更一致。
    返回 (test_acc, test_loss)。
    """
    import data28
    from layers import cross_entropy
    d = np.load(C.PHASE1_OUT / "ckpt" / f"{p1code}_{seed}.npz")
    W1, b1 = d["best_W1"], d["best_b1"]
    W2, b2 = d["best_W2"], d["best_b2"]
    _, _, _, _, Xte, yte = data28.load()
    X = Xte.reshape(len(Xte), -1)                 # (10000,784)
    h = np.maximum(0.0, X @ W1 + b1)              # (10000,width)
    logits = h @ W2 + b2                          # (10000,10)
    loss, _ = cross_entropy(logits, yte)
    acc = float((logits.argmax(axis=1) == yte).mean())
    return acc, loss


def load_phase1(code, p1code, width, seed):
    """把第一阶段一个实验的记录整理成本阶段的统一结构。"""
    tg = f"{p1code}_{seed}"
    # 逐 epoch（第一阶段的 lr 列不用）
    rows = list(csv.DictReader(open(C.PHASE1_OUT / "metrics" / f"{tg}.csv")))
    hist = {k: [float(r[k]) for r in rows] for k in FIELDS_A}

    # 汇总行（可能缺失，见 eval_phase1_mlp 的注释）
    summary = {}
    for r in csv.DictReader(open(C.PHASE1_OUT / "metrics" / "summary.csv")):
        if r["tag"] == tg:
            summary = r
            break

    if summary:
        best_val = float(summary["val_acc"])
        best_ep = int(summary["best_epoch"])
        test_acc = float(summary["test_acc"])
        test_loss = float(summary["test_loss"])
        total_time = float(summary["train_time_s"])
        src = "phase1-summary"
    else:
        best_ep = int(np.argmax(hist["val_acc"])) + 1
        best_val = hist["val_acc"][best_ep - 1]
        test_acc, test_loss = eval_phase1_mlp(p1code, seed, width)
        total_time = float(np.sum(hist["epoch_time"]))
        src = "phase1-ckpt-recomputed"

    params = 784 * width + width + 10 * width + 10
    return {
        "code": code, "kind": "A", "cout": width, "seed": seed,
        "params_enc": 0,
        "params_head": int(params),                 # MLP 两层全部算 head
        "params_total": int(params),
        "macs": 784 * width + width * 10,
        "best_val_acc": float(best_val),
        "best_epoch": int(best_ep),
        "test_acc_best": float(test_acc),
        "test_loss_best": float(test_loss),
        "test_acc_final": None,                     # 第一阶段没单独记录最后一轮测试
        "test_loss_final": None,
        "final_val_acc": hist["val_acc"][-1],
        "total_time": float(total_time),
        "source": src,
        "hist": hist,
    }


def main():
    results = []

    print("=== A 组：复用第一阶段 ===", flush=True)
    for code, (p1code, width, _p) in C.A_SPECS.items():
        for seed in C.SEEDS:
            r = load_phase1(code, p1code, width, seed)
            results.append(r)
            print(f"  {code} s{seed}: test {r['test_acc_best']*100:.2f}%  "
                  f"params {r['params_total']:,}", flush=True)

    print("=== B/C/D 组：本阶段训练 ===", flush=True)
    for code, kind, cout in C.CNN_SPECS:
        for seed in C.SEEDS:
            r = train.run_one(code, kind, cout, seed, quiet=True)
            results.append(r)
            print(f"  {code} s{seed}: test {r['test_acc_best']*100:.2f}% "
                  f"val {r['best_val_acc']*100:.2f}% @ep{r['best_epoch']} "
                  f"params {r['params_total']:,} macs {r['macs']:,} "
                  f"{r['total_time']:.1f}s", flush=True)

    # ---------------------------------------------------------------- 汇总
    agg = {}
    for code in list(C.A_SPECS) + [s[0] for s in C.CNN_SPECS]:
        rows = [r for r in results if r["code"] == code]
        tests = [r["test_acc_best"] for r in rows]
        vals = [r["best_val_acc"] for r in rows]
        agg[code] = {
            "code": code,
            "kind": rows[0]["kind"],
            "cout": rows[0]["cout"],
            "params_enc": rows[0]["params_enc"],
            "params_head": rows[0]["params_head"],
            "params_total": rows[0]["params_total"],
            "macs": rows[0]["macs"],
            "test_list": [float(x) for x in tests],
            "test_mean": float(np.mean(tests)),
            "test_std": float(np.std(tests, ddof=1)),
            "val_list": [float(x) for x in vals],
            "val_mean": float(np.mean(vals)),
            "val_std": float(np.std(vals, ddof=1)),
            "best_epoch_list": [r["best_epoch"] for r in rows],
            "time_mean": float(np.mean([r["total_time"] for r in rows])),
            "final_train_loss": float(np.mean([r["hist"]["train_loss"][-1] for r in rows])),
            "final_val_loss": float(np.mean([r["hist"]["val_loss"][-1] for r in rows])),
        }

    (C.DIR_METRICS / "aggregate.json").write_text(
        json.dumps(agg, ensure_ascii=False, indent=1))
    (C.DIR_METRICS / "runs.json").write_text(
        json.dumps(results, ensure_ascii=False))

    with open(C.DIR_METRICS / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["code", "kind", "cout", "params_enc", "params_head", "params_total",
                    "macs", "test_mean", "test_std", "val_mean", "val_std",
                    "test_s42", "test_s123", "test_s2026", "time_mean"])
        for code in list(C.A_SPECS) + [s[0] for s in C.CNN_SPECS]:
            a = agg[code]
            w.writerow([code, a["kind"], a["cout"], a["params_enc"], a["params_head"],
                        a["params_total"], a["macs"], f"{a['test_mean']:.6f}",
                        f"{a['test_std']:.6f}", f"{a['val_mean']:.6f}", f"{a['val_std']:.6f}",
                        f"{a['test_list'][0]:.6f}", f"{a['test_list'][1]:.6f}",
                        f"{a['test_list'][2]:.6f}", f"{a['time_mean']:.2f}"])

    print("\n=== 汇总 ===")
    print(f"{'code':<5}{'参数':>10}{'MACs':>10}{'测试准确率':>12}{'标准差':>9}{'耗时s':>8}")
    for code in list(C.A_SPECS) + [s[0] for s in C.CNN_SPECS]:
        a = agg[code]
        print(f"{code:<5}{a['params_total']:>10,}{a['macs']:>10,}"
              f"{a['test_mean']*100:>11.2f}%{a['test_std']*100:>8.2f}"
              f"{a['time_mean']:>8.1f}")
    print("\n全部完成")


if __name__ == "__main__":
    main()
