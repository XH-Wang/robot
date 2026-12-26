"""单个 CNN 实验的训练循环：Mini-batch SGD、逐 epoch 指标、断点续训。

设计要点
--------
* 打乱顺序只由 (seed, epoch) 决定，与模型结构无关 —— 同种子下所有实验看到同样的数据顺序。
* 每个 epoch 结束把权重、历史、最优记录写进 out/state/{tag}.npz，重跑自动接着训。
* 测试集只在最后评估两次：最后一轮一次、最佳验证 checkpoint 一次。测试集不参与任何选择。
"""

import csv
import json
import time

import numpy as np

import config as C
import data28
import nets
from layers import cross_entropy

FIELDS = ["epoch", "train_loss", "val_loss", "train_acc", "val_acc", "epoch_time"]


# ------------------------------------------------------------------ 评估
def evaluate(net, X, y, batch=500):
    """返回 (平均交叉熵, 准确率)。loss 与训练使用同一套 logsumexp 定义。"""
    tot_loss, correct = 0.0, 0
    for i in range(0, len(X), batch):
        xb, yb = X[i:i + batch], y[i:i + batch]
        logits = net.forward(xb)
        loss, _ = cross_entropy(logits, yb)
        tot_loss += loss * len(xb)
        correct += int((logits.argmax(axis=1) == yb).sum())
    return tot_loss / len(X), correct / len(X)


def train_epoch(net, X, y, lr, rng):
    """一轮 Mini-batch SGD，返回 (平均 loss, 准确率)。"""
    idx = rng.permutation(len(X))
    tot_loss, correct = 0.0, 0
    for i in range(0, len(X), C.BATCH):
        sel = idx[i:i + C.BATCH]
        xb, yb = X[sel], y[sel]
        loss, prob = net.loss_and_grad(xb, yb)
        tot_loss += loss * len(sel)
        correct += int((prob.argmax(axis=1) == yb).sum())
        for _, p, g in net.named_params():          # p <- p - lr * dp
            p -= (lr * g).astype(p.dtype)
    return tot_loss / len(X), correct / len(X)


# ------------------------------------------------------------------ 主流程
def run_one(code, kind, cout, seed, force=False, epoch_limit=None, quiet=False):
    """训练一个实验并落盘。已完整跑完且非 force 时直接读缓存。"""
    tg = C.tag(code, seed)
    final_json = C.DIR_METRICS / f"{tg}_final.json"
    if final_json.exists() and not force:
        return json.loads(final_json.read_text())

    Xtr, ytr, Xva, yva, Xte, yte = data28.load()
    net = nets.build(kind, cout, seed=seed)
    params = net.named_params()

    hist = {k: [] for k in FIELDS}
    best = {"val_acc": -1.0, "epoch": 0, "state": None}
    start_epoch, t_prev = 1, 0.0

    state_path = C.DIR_STATE / f"{tg}.npz"
    if state_path.exists() and not force:
        st = np.load(state_path, allow_pickle=True)
        for name, p, _ in params:
            p[...] = st[f"p_{name}"]
        hist = {k: list(st[k]) for k in FIELDS}
        best = {"val_acc": float(st["best_val_acc"]), "epoch": int(st["best_epoch"]),
                "state": {n: st[f"best_{n}"] for n, _, _ in params}}
        start_epoch = len(hist["epoch"]) + 1
        if not quiet:
            print(f"  {tg} 从 epoch {start_epoch} 续训")

    total_epochs = epoch_limit or C.EPOCHS
    for ep in range(start_epoch, total_epochs + 1):
        rng = np.random.default_rng(seed * 1000 + ep)
        t0 = time.time()
        tr_loss, tr_acc = train_epoch(net, Xtr, ytr, C.LR, rng)
        va_loss, va_acc = evaluate(net, Xva, yva)
        dt = time.time() - t0

        for k, v in (("epoch", ep), ("train_loss", tr_loss), ("val_loss", va_loss),
                     ("train_acc", tr_acc), ("val_acc", va_acc), ("epoch_time", dt)):
            hist[k].append(float(v))
        if va_acc > best["val_acc"]:
            best = {"val_acc": float(va_acc), "epoch": ep,
                    "state": {n: p.copy() for n, p, _ in params}}

        payload = {k: np.array(v) for k, v in hist.items()}
        payload["best_val_acc"] = best["val_acc"]
        payload["best_epoch"] = best["epoch"]
        for n, p, _ in params:
            payload[f"p_{n}"] = np.array(p, copy=True)
            payload[f"best_{n}"] = best["state"][n]
        np.savez_compressed(state_path, **payload)

        if not quiet:
            print(f"  ep{ep:>2} loss {tr_loss:.4f}/{va_loss:.4f} "
                  f"acc {tr_acc:.4f}/{va_acc:.4f} {dt:.2f}s", flush=True)

    total_time = float(np.sum(hist["epoch_time"]))

    # ① 最后一轮的权重当前就在 net 里
    te_loss_final, te_acc_final = evaluate(net, Xte, yte)
    # ② 换回最佳验证 checkpoint 再评估一次
    for n, p, _ in params:
        p[...] = best["state"][n]
    te_loss_best, te_acc_best = evaluate(net, Xte, yte)

    np.savez_compressed(C.DIR_CKPT / f"{tg}.npz",
                        **{n: best["state"][n] for n, _, _ in params},
                        best_epoch=best["epoch"], best_val_acc=best["val_acc"])

    with open(C.DIR_METRICS / f"{tg}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for i in range(len(hist["epoch"])):
            w.writerow({k: hist[k][i] for k in FIELDS})

    enc, head, total = net.count_params()
    res = {
        "code": code, "kind": kind, "cout": cout, "seed": seed,
        "params_enc": int(enc), "params_head": int(head), "params_total": int(total),
        "macs": int(nets.macs(kind, cout)),
        "best_val_acc": float(best["val_acc"]), "best_epoch": int(best["epoch"]),
        "test_acc_best": float(te_acc_best), "test_loss_best": float(te_loss_best),
        "test_acc_final": float(te_acc_final), "test_loss_final": float(te_loss_final),
        "final_val_acc": float(hist["val_acc"][-1]),
        "total_time": total_time,
        "hist": {k: [float(x) for x in hist[k]] for k in FIELDS},
    }
    final_json.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    return res


if __name__ == "__main__":
    # 冒烟测试：1 个 epoch，看稳定性与耗时
    for code, kind, cout in (("B3", "B", 16), ("C3", "C", 16), ("D1", "D", 16)):
        print(f"=== {code} 冒烟 1 epoch ===", flush=True)
        t0 = time.time()
        r = run_one(code, kind, cout, seed=42, force=True, epoch_limit=1)
        print(f"  用时 {time.time()-t0:.1f}s  参数 {r['params_total']:,}  "
              f"MACs {r['macs']:,}  val_acc {r['best_val_acc']:.4f}", flush=True)
