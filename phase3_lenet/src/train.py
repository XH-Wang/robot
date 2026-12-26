"""训练 12 次（4 模型 × 3 种子）+ 逐 epoch 落盘 + 断点续跑 + 梯度探测。"""

import json
import time
import csv
import numpy as np
import torch
import torch.nn as nn

import config as C
import data as D
import models as M

torch.set_num_threads(C.THREADS)


def _acc(logits, y):
    return (logits.argmax(1) == y).sum().item()


@torch.no_grad()
def evaluate(model, X, y, bs=1000):
    model.eval()
    tot_loss, tot_corr = 0.0, 0
    crit = nn.CrossEntropyLoss(reduction="sum")
    for i in range(0, len(X), bs):
        xb, yb = X[i:i + bs], y[i:i + bs]
        z = model(xb)
        tot_loss += crit(z, yb).item()
        tot_corr += _acc(z, yb)
    n = len(X)
    model.train()
    return tot_loss / n, tot_corr / n


def grad_probe(model, xb, yb, init_state):
    """固定探测 batch 上额外一次 forward/backward，不 step、不改训练过程。"""
    model.zero_grad(set_to_none=True)
    z = model(xb)
    loss = nn.CrossEntropyLoss()(z, yb)
    loss.backward()
    rec = {}
    for name, p in model.named_parameters():
        g = p.grad
        rec[name] = dict(
            w_norm=float(p.detach().norm()),
            g_norm=float(g.norm()),
            g_rms=float(g.pow(2).mean().sqrt()),
            g_max_abs=float(g.abs().max()),
            g_zero_ratio=float((g == 0).float().mean()),
            ratio=float(g.norm() / (p.detach().norm() + 1e-12)),
            dist_init=float((p.detach() - init_state[name]).norm()),
        )
    rec["_loss"] = float(loss.item())
    model.zero_grad(set_to_none=True)
    return rec


def run_one(code, seed, Xtr, ytr, Xva, yva, Xte, yte, probe_x, probe_y, verbose=True):
    tag = C.tag(code, seed)
    last_path = C.DIR_CKPT / f"{tag}_last.pt"
    init_path = C.DIR_WEIGHTS / f"{tag}_init.pt"
    csv_path = C.DIR_METRICS / f"{tag}.csv"

    model = M.build_model(code, seed)
    if not init_path.exists():
        torch.save(model.state_dict(), init_path)
    init_state = {k: v.clone() for k, v in torch.load(init_path, weights_only=True).items()}

    opt = torch.optim.SGD(model.parameters(), lr=C.LR,
                          momentum=C.MOMENTUM, weight_decay=C.WEIGHT_DECAY)
    crit = nn.CrossEntropyLoss()

    hist = []
    best = dict(acc=-1.0, loss=1e9, epoch=0, state=None)
    t_start = time.perf_counter()
    start_epoch = 1

    if last_path.exists():                       # 断点续跑
        ck = torch.load(last_path, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        hist = ck["hist"]
        best = ck["best"]
        start_epoch = len(hist) + 1

    for epoch in range(start_epoch, C.EPOCHS + 1):
        t0 = time.perf_counter()
        model.train()
        perm = D.epoch_perm(seed, epoch, C.N_TRAIN)
        tot_loss, tot_corr = 0.0, 0
        for i in range(0, C.N_TRAIN, C.BATCH):
            idx = perm[i:i + C.BATCH]
            xb = Xtr[idx]
            yb = ytr[idx]
            opt.zero_grad(set_to_none=True)
            z = model(xb)
            loss = crit(z, yb)
            loss.backward()
            opt.step()
            tot_loss += loss.item() * len(idx)
            tot_corr += _acc(z, yb)
        tr_loss, tr_acc = tot_loss / C.N_TRAIN, tot_corr / C.N_TRAIN
        va_loss, va_acc = evaluate(model, Xva, yva)
        et = time.perf_counter() - t0

        hist.append(dict(epoch=epoch, train_loss=tr_loss, train_acc=tr_acc,
                         val_loss=va_loss, val_acc=va_acc, epoch_time=et))

        if va_acc > best["acc"] or (va_acc == best["acc"] and va_loss < best["loss"]):
            best = dict(acc=va_acc, loss=va_loss, epoch=epoch,
                        state={k: v.clone() for k, v in model.state_dict().items()})

        if epoch in C.GRAD_EPOCHS:
            gr = grad_probe(model, probe_x, probe_y, init_state)
            gr["epoch"] = epoch
            with open(C.DIR_GRAD / f"{tag}_e{epoch}.json", "w") as f:
                json.dump(gr, f, indent=1)

        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "epoch_time"])
            for h in hist:
                w.writerow([h["epoch"], f"{h['train_loss']:.6f}", f"{h['train_acc']:.6f}",
                            f"{h['val_loss']:.6f}", f"{h['val_acc']:.6f}", f"{h['epoch_time']:.4f}"])

        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(),
                        hist=hist, best=best), last_path)
        if verbose:
            print(f"  {tag} ep{epoch:02d} trL {tr_loss:.4f} trA {tr_acc:.4f} "
                  f"vaL {va_loss:.4f} vaA {va_acc:.4f} {et:.1f}s", flush=True)

    train_time = time.perf_counter() - t_start

    # 最终 checkpoint（第 30 轮）
    final_state = {k: v.clone() for k, v in model.state_dict().items()}
    torch.save(final_state, C.DIR_CKPT / f"{tag}_final.pt")
    torch.save(best["state"], C.DIR_CKPT / f"{tag}_best.pt")

    m_best = M.build_model(code, seed)
    m_best.load_state_dict(best["state"])
    best_te_loss, best_te_acc = evaluate(m_best, Xte, yte)
    final_te_loss, final_te_acc = evaluate(model, Xte, yte)

    last = hist[-1]
    row = dict(
        code=code, seed=seed, tag=tag,
        params=M.count_params(model),
        best_epoch=best["epoch"], best_val_acc=best["acc"], best_val_loss=best["loss"],
        final_train_acc=last["train_acc"], final_train_loss=last["train_loss"],
        final_val_acc=last["val_acc"], final_val_loss=last["val_loss"],
        best_test_acc=best_te_acc, best_test_loss=best_te_loss,
        final_test_acc=final_te_acc,
        final_test_loss=final_te_loss,
        train_time=train_time,
        epoch_time_mean=float(np.mean([h["epoch_time"] for h in hist])),
    )
    with open(C.DIR_METRICS / f"{tag}_result.json", "w") as f:
        json.dump(row, f, indent=1)
    return row


def main():
    Xtr, ytr, Xva, yva, Xte, yte = D.load_tensors()
    pidx = D.probe_indices()
    np.savetxt(C.DIR_GRAD / "probe_indices.txt", pidx, fmt="%d")
    probe_x, probe_y = Xtr[pidx], ytr[pidx]

    rows = []
    for code in C.MODELS:
        for seed in C.SEEDS:
            print(f"=== {code} seed {seed} ===", flush=True)
            rows.append(run_one(code, seed, Xtr, ytr, Xva, yva, Xte, yte, probe_x, probe_y))

    with open(C.DIR_METRICS / "runs.json", "w") as f:
        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
