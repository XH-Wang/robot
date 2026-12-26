"""单次实验：给定隐藏层宽度 + 随机种子，跑完 30 epoch 并落盘全部指标。

断点续训：每个 epoch 结束把完整状态写进 out/state/{tag}.npz；
重跑时若发现该文件且 epoch 未满，就从下一个 epoch 接着训练。
已完成的实验（metrics csv 行数 == EPOCHS）直接跳过。

指标落盘：
  out/metrics/{tag}.csv    逐 epoch 的 loss / acc / 耗时
  out/ckpt/{tag}.npz       最终权重 + 最佳权重 + 快照 + 激活统计
  out/metrics/{tag}_act.npz 隐藏层激活统计（大数组单独放）
"""

import json
import time
from pathlib import Path

import numpy as np

import config as C
from data import load
from model import MLP, softmax


def evaluate(net: MLP, X, y, bs: int = 2000):
    """返回 (mean_loss, accuracy)。"""
    tot, correct = 0.0, 0
    for i in range(0, len(X), bs):
        xb, yb = X[i : i + bs], y[i : i + bs]
        _, _, z2 = net.forward(xb)
        p = softmax(z2)
        tot += float(-np.log(p[np.arange(len(xb)), yb] + 1e-12).sum())
        correct += int((z2.argmax(1) == yb).sum())
    return tot / len(X), correct / len(X)


def measure_infer(net: MLP, X, warmup: int = 30, repeat: int = 200):
    """单张图片推理耗时（毫秒，取中位数）。固定设备/线程/warmup/重复次数。"""
    x1 = X[:1]
    for _ in range(warmup):
        net.predict(x1)
    ts = []
    for _ in range(repeat):
        t = time.perf_counter()
        net.predict(x1)
        ts.append((time.perf_counter() - t) * 1000.0)
    return float(np.median(ts)), float(np.percentile(ts, 90))


def activation_stats(net: MLP, X, y):
    """隐藏层激活统计：零激活比例、每神经元均值/标准差、每类平均激活。"""
    if not net.has_hidden:
        return None
    A = net.hidden_features(X)                      # (N_sample, width)
    zero_ratio_per_neuron = (A == 0).mean(axis=0)   # (width,)
    per_class = np.stack([A[y == c].mean(axis=0) for c in range(10)])  # (10,width)
    return {
        "A": A.astype(np.float32),
        "zero_ratio_per_neuron": zero_ratio_per_neuron.astype(np.float32),
        "mean_per_neuron": A.mean(axis=0).astype(np.float32),
        "per_class_mean": per_class.astype(np.float32),
        "overall_zero_ratio": float((A == 0).mean()),
    }


def run_one(width: int, seed: int, force: bool = False) -> dict:
    tag = C.tag(width, seed)
    csv_path = C.DIR_METRICS / f"{tag}.csv"
    state_path = C.DIR_STATE / f"{tag}.npz"

    Xtr, ytr, Xva, yva, Xte, yte = load()

    # ---------------- 已完成则跳过（若有 final.json 就把它交回去，保证汇总表不缺行）
    if csv_path.exists() and not force:
        rows = sum(1 for _ in open(csv_path)) - 1
        if rows >= C.EPOCHS:
            final_json = C.DIR_METRICS / f"{tag}_final.json"
            print(f"[skip] {tag} 已完成（{rows} epoch）")
            if final_json.exists():
                return json.loads(final_json.read_text(encoding="utf-8"))
            return {"tag": tag, "width": width, "seed": seed, "skipped": True}

    net = MLP(width, seed)
    rng = np.random.default_rng(seed)

    start_epoch, best_acc, best_epoch, best_state = 0, -1.0, -1, None
    history = []
    snapshots = {}

    # 初始化快照（epoch 0，训练前）
    if width in C.SNAP_WIDTHS and 0 in C.SNAP_EPOCHS:
        snapshots[0] = net.W1.copy() if net.has_hidden else net.W2.copy()

    # ---------------- 断点恢复
    if state_path.exists() and not force:
        st = np.load(state_path, allow_pickle=True)
        start_epoch = int(st["epoch"]) + 1
        net.W2[...] = st["W2"]
        net.b2[...] = st["b2"]
        if net.has_hidden:
            net.W1[...] = st["W1"]
            net.b1[...] = st["b1"]
        best_acc, best_epoch = float(st["best_acc"]), int(st["best_epoch"])
        if "best_W2" in st and net.has_hidden:
            best_state = {"W1": st["best_W1"], "b1": st["best_b1"],
                          "W2": st["best_W2"], "b2": st["best_b2"]}
        elif "best_W2" in st:
            best_state = {"W2": st["best_W2"], "b2": st["best_b2"]}
        for item in st["history"]:
            history.append(json.loads(str(item)))
        rng.bit_generator.state = json.loads(str(st["rng"]))
        if start_epoch > 0:
            print(f"[resume] {tag} 从 epoch {start_epoch + 1} 继续")

    # ---------------- 训练
    t_start = time.perf_counter()
    for epoch in range(1, C.EPOCHS + 1):
        if epoch <= start_epoch:
            continue
        t_ep = time.perf_counter()

        perm = rng.permutation(len(Xtr))       # 只依赖 (seed, epoch)，与宽度无关
        loss_sum, nb = 0.0, 0
        for i in range(0, len(Xtr), C.BATCH):
            idx = perm[i : i + C.BATCH]
            loss, grads = net.loss_and_grads(Xtr[idx], ytr[idx])
            net.step(grads, C.LR)
            loss_sum += loss
            nb += 1

        train_loss = loss_sum / nb
        val_loss, val_acc = evaluate(net, Xva, yva)
        _, train_acc = evaluate(net, Xtr[:5000], ytr[:5000])   # 训练准确率用前 5000 张估计，够用且省时
        ep_time = time.perf_counter() - t_ep

        if val_acc > best_acc:
            best_acc, best_epoch = val_acc, epoch
            best_state = {k: v.copy() for k, v in net.state().items()}

        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                        "train_acc": train_acc, "val_acc": val_acc,
                        "epoch_time": ep_time, "lr": C.LR})

        if width in C.SNAP_WIDTHS and epoch in C.SNAP_EPOCHS:
            snapshots[epoch] = net.W1.copy() if net.has_hidden else net.W2.copy()

        # 每个 epoch 落一次断点
        save = {"epoch": epoch, "W2": net.W2, "b2": net.b2,
                "best_acc": best_acc, "best_epoch": best_epoch,
                "history": np.array([json.dumps(h) for h in history]),
                "rng": np.array(json.dumps(rng.bit_generator.state))}
        if net.has_hidden:
            save.update({"W1": net.W1, "b1": net.b1})
        if best_state:
            for k, v in best_state.items():
                save[f"best_{k}"] = v
        np.savez(state_path, **save)

        print(f"  {tag} ep{epoch:02d}  train_loss {train_loss:.4f}  val_loss {val_loss:.4f}  "
              f"val_acc {val_acc * 100:5.2f}%  best {best_acc * 100:5.2f}%  {ep_time:4.2f}s")

    total_train = time.perf_counter() - t_start

    # ---------------- 落盘指标
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("epoch,train_loss,val_loss,train_acc,val_acc,epoch_time,lr\n")
        for h in history:
            f.write(f"{h['epoch']},{h['train_loss']:.6f},{h['val_loss']:.6f},"
                    f"{h['train_acc']:.6f},{h['val_acc']:.6f},{h['epoch_time']:.4f},{h['lr']}\n")

    # 用最佳 checkpoint 评测试集（测试集不参与任何选择）
    net.load_state(best_state)
    test_loss, test_acc = evaluate(net, Xte, yte)
    infer_med, infer_p90 = measure_infer(net, Xte)
    stats = activation_stats(net, Xva, yva)
    model_bytes = int(sum(p.nbytes for p in net.state().values()))

    ckpt = {"final_best_state": np.array(list(best_state.keys())),
            "width": width, "seed": seed, "best_epoch": best_epoch,
            "val_acc": best_acc, "test_acc": test_acc, "test_loss": test_loss}
    for k, v in best_state.items():
        ckpt[f"best_{k}"] = v
    ckpt["snap_epochs"] = np.array(sorted(snapshots.keys()))
    for e, arr in snapshots.items():
        ckpt[f"snap_{e}"] = arr
    np.savez(C.DIR_CKPT / f"{tag}.npz", **ckpt)

    if stats is not None:
        np.savez(C.DIR_METRICS / f"{tag}_act.npz",
                 zero_ratio_per_neuron=stats["zero_ratio_per_neuron"],
                 mean_per_neuron=stats["mean_per_neuron"],
                 per_class_mean=stats["per_class_mean"],
                 overall_zero_ratio=np.array([stats["overall_zero_ratio"]]))

    row = {
        "tag": tag, "code": tag.split("_")[0], "width": width, "seed": seed,
        "params": net.n_params(), "best_epoch": best_epoch,
        "val_acc": best_acc, "test_acc": test_acc, "test_loss": test_loss,
        "train_time_s": total_train, "epoch_time_avg": float(np.mean([h["epoch_time"] for h in history])),
        "infer_ms_median": infer_med, "infer_ms_p90": infer_p90,
        "model_bytes": model_bytes,
        "zero_ratio": (stats["overall_zero_ratio"] if stats else None),
        "final_train_loss": history[-1]["train_loss"], "final_val_loss": history[-1]["val_loss"],
    }
    (C.DIR_METRICS / f"{tag}_final.json").write_text(
        json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[done] {tag}  params {row['params']:,}  val {best_acc * 100:.2f}%  "
          f"test {test_acc * 100:.2f}%  train {total_train:.1f}s  infer {infer_med:.3f}ms")
    return row


if __name__ == "__main__":
    import sys
    w = int(sys.argv[1]) if len(sys.argv) > 1 else 128
    s = int(sys.argv[2]) if len(sys.argv) > 2 else 42
    run_one(w, s, force="--force" in sys.argv)
