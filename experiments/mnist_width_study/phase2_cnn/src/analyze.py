"""第二阶段分析：推理性能、卷积核数值、手算卷积、特征图、冗余、平移鲁棒性。

所有输出写进 out/metrics/analysis.json，同时在终端打印成可读文本。
报告里的每一个数字都来自这里，不手填。
"""

import json
import resource
import time

import numpy as np

import config as C
import data28
import nets
from layers import cross_entropy, softmax


# ==================================================================== 模型加载
class Phase1MLP:
    """把第一阶段的 MLP 包成与 nets.Net 一致的接口，便于统一测量。"""

    def __init__(self, W1, b1, W2, b2):
        self.W1, self.b1, self.W2, self.b2 = W1, b1, W2, b2

    def forward(self, X):
        X = X.reshape(len(X), -1)                 # (B,1,28,28) -> (B,784)
        h = np.maximum(0.0, X @ self.W1 + self.b1)
        return h @ self.W2 + self.b2

    def predict_proba(self, X, batch=500):
        out = []
        for i in range(0, len(X), batch):
            out.append(softmax(self.forward(X[i:i + batch])))
        return np.concatenate(out)


def load_model(code, seed=42):
    """返回 (model, meta)。meta 含 kind / cout / params / macs / bytes。"""
    if code in C.A_SPECS:
        p1code, width, _ = C.A_SPECS[code]
        d = np.load(C.PHASE1_OUT / "ckpt" / f"{p1code}_{seed}.npz")
        m = Phase1MLP(d["best_W1"], d["best_b1"], d["best_W2"], d["best_b2"])
        params = 784 * width + width + 10 * width + 10
        return m, {"kind": "A", "cout": width, "params": int(params),
                   "enc": 0, "head": int(params),
                   "macs": int(784 * width + width * 10),
                   "bytes": int(params * 4)}
    # 代号 B1..B4 / C1..C4 / D1..D2 的卷积核数是 4/8/16/32，不能从编号直接解析
    spec = {c: (k, n) for c, k, n in C.CNN_SPECS}
    kind, cout = spec[code]
    net = nets.build(kind, cout, seed=seed)
    ck = np.load(C.DIR_CKPT / f"{C.tag(code, seed)}.npz")
    for n, p, _ in net.named_params():
        p[...] = ck[n]
    enc, head, total = net.count_params()
    return net, {"kind": kind, "cout": cout, "params": int(total),
                 "enc": int(enc), "head": int(head),
                 "macs": int(nets.macs(kind, cout)), "bytes": int(total * 4)}


# ==================================================================== 推理性能
def bench(model, X, n_warm=30, n_run=400, n_batch=40):
    """batch=1 逐张延迟（中位数/P95）与 batch=128 批量耗时、吞吐。"""
    x1 = X[:1]
    for _ in range(n_warm):
        model.forward(x1)
    ts = np.empty(n_run)
    for i in range(n_run):
        t = time.perf_counter()
        model.forward(x1)
        ts[i] = (time.perf_counter() - t) * 1000.0      # ms

    xb = X[:128]
    for _ in range(5):
        model.forward(xb)
    tb = np.empty(n_batch)
    for i in range(n_batch):
        t = time.perf_counter()
        model.forward(xb)
        tb[i] = (time.perf_counter() - t) * 1000.0

    b_ms = float(np.median(tb))
    return {
        "lat_median_ms": float(np.median(ts)),
        "lat_p95_ms": float(np.percentile(ts, 95)),
        "batch128_ms": b_ms,
        "throughput_ips": float(128 / (b_ms / 1000.0)),
    }


# ==================================================================== 平移测试
def shift(X, dy, dx):
    """把图像整体平移 (dy,dx)，移出的部分用 0 填充，不做循环移位。"""
    H, W = X.shape[2], X.shape[3]
    out = np.zeros_like(X)
    ys0, ys1 = max(0, -dy), H - max(0, dy)
    yd0, yd1 = max(0, dy), H + min(0, dy)
    xs0, xs1 = max(0, -dx), W - max(0, dx)
    xd0, xd1 = max(0, dx), W + min(0, dx)
    out[:, :, yd0:yd1, xd0:xd1] = X[:, :, ys0:ys1, xs0:xs1]
    return out


def foreground_bbox(X):
    """每张图前景（像素 > 0.1）的 (r0, r1, c0, c1)。"""
    m = X.reshape(len(X), 28, 28) > 0.1
    rows, cols = m.any(axis=2), m.any(axis=1)
    r0 = rows.argmax(axis=1)
    r1 = 27 - rows[:, ::-1].argmax(axis=1)
    c0 = cols.argmax(axis=1)
    c1 = 27 - cols[:, ::-1].argmax(axis=1)
    return r0, r1, c0, c1


def shift_suite(model, Xte, yte):
    """返回 {方向: {偏移: (准确率, 相对原始下降)}}，以及无裁剪子集上的结果。"""
    base_logits = model.forward(Xte)
    base_acc = float((base_logits.argmax(1) == yte).mean())
    r0, r1, c0, c1 = foreground_bbox(Xte)

    dirs = {"左": (0, -1), "右": (0, 1), "上": (-1, 0), "下": (1, 0)}
    table, safe_table = {}, {}
    for name, (sy, sx) in dirs.items():
        table[name], safe_table[name] = {}, {}
        for k in (1, 2, 4):
            dy, dx = sy * k, sx * k
            Xs = shift(Xte, dy, dx)
            acc = float((model.forward(Xs).argmax(1) == yte).mean())
            table[name][k] = acc
            # 前景不越界的子集（平移不裁掉有效笔画）
            ok = (r0 + dy >= 0) & (r1 + dy <= 27) & (c0 + dx >= 0) & (c1 + dx <= 27)
            if ok.sum() > 0:
                acc_s = float((model.forward(Xs[ok]).argmax(1) == yte[ok]).mean())
                safe_table[name][k] = {"acc": acc_s, "n": int(ok.sum()),
                                       "base": float((base_logits[ok].argmax(1) == yte[ok]).mean())}
    dir_mean = {name: float(np.mean(list(table[name].values()))) for name in dirs}
    all_mean = float(np.mean([v for name in dirs for v in table[name].values()]))
    return {"base_acc": base_acc, "by_dir": table, "dir_mean": dir_mean,
            "all_mean": all_mean, "safe_subset": safe_table,
            "safe_count_1px": int(((r0 + 1 <= 27) & (r1 - 1 >= 0)).sum())}


# ==================================================================== 卷积核
def kernel_report(code="B3", seed=42, top=4):
    """挑 4 个有代表性的卷积核，给出初始化/训练后矩阵与响应统计。"""
    net, meta = load_model(code, seed)
    kind, cout = meta["kind"], meta["cout"]
    init = nets.build(kind, cout, seed=seed).layers[0]     # 同样种子的初始权重
    W0 = init.W[:, 0].copy()                               # (Cout,3,3)
    W1 = net.layers[0].W[:, 0].copy()
    b0, b1_ = init.b.copy(), net.layers[0].b.copy()

    # 训练后的全量特征响应
    Xtr, ytr, Xva, yva, Xte, yte = data28.load()
    Xs = Xte[:2000]
    z = net.layers[0].forward(Xs)                          # (2000,Cout,28,28) pre-activation
    a = np.maximum(z, 0)                                   # ReLU 后
    mean_act = a.mean(axis=(0, 2, 3))                      # (Cout,)
    zero_ratio = (a <= 0).mean(axis=(0, 2, 3))
    norm = np.linalg.norm(W1.reshape(cout, -1), axis=1)
    change = np.linalg.norm((W1 - W0).reshape(cout, -1), axis=1) / (norm + 1e-12)

    order = np.argsort(-mean_act)                          # 按平均激活从高到低
    picks = [int(order[0]), int(order[len(order) // 3]),
             int(order[2 * len(order) // 3]), int(order[-1])][:top]

    rows = []
    for i in picks:
        rows.append({
            "idx": i,
            "W_init": np.round(W0[i], 4).tolist(),
            "W_trained": np.round(W1[i], 4).tolist(),
            "b_init": float(round(b0[i], 4)),
            "b_trained": float(round(b1_[i], 4)),
            "norm": float(round(norm[i], 4)),
            "rel_change": float(round(change[i], 4)),
            "mean_act": float(round(mean_act[i], 5)),
            "zero_ratio": float(round(zero_ratio[i], 4)),
        })

    sim = (W1.reshape(cout, -1) / (norm[:, None] + 1e-12))
    wcorr = sim @ sim.T
    off = wcorr[~np.eye(cout, dtype=bool)]
    return {"code": code, "rows": rows,
            "norm_mean": float(norm.mean()), "norm_min": float(norm.min()),
            "norm_max": float(norm.max()),
            "w_corr_median": float(np.median(off)), "w_corr_max": float(off.max()),
            "act_mean_overall": float(mean_act.mean()),
            "zero_overall": float(zero_ratio.mean())}


# ==================================================================== 手算卷积
def manual_conv(code="B3", seed=42, digit=7, pick=0):
    """取一张真实测试图的一个 3x3 区域，用真实权重走一遍完整计算。"""
    Xtr, ytr, Xva, yva, Xte, yte = data28.load()
    idx = int(np.where(yte == digit)[0][pick])
    img = Xte[idx:idx + 1]                                 # (1,1,28,28)

    net, meta = load_model(code, seed)
    conv = net.layers[0]
    k = int(np.argmax(np.linalg.norm(conv.W[:, 0].reshape(meta["cout"], -1), axis=1)))
    Wk = conv.W[k, 0]                                       # (3,3)
    bk = float(conv.b[k])

    # 选一个前景像素为中心的 3x3 区域（避开边界）
    g = img[0, 0]
    rr, cc = np.unravel_index(np.argmax(g), g.shape)
    rr = int(np.clip(rr, 1, 26)); cc = int(np.clip(cc, 1, 26))
    patch = g[rr - 1:rr + 2, cc - 1:cc + 2]

    prod = patch * Wk
    s = float(prod.sum())
    z = s + bk
    out_relu = max(0.0, z)

    full = conv.forward(img)                                # (1,Cout,28,28)
    prog = float(full[0, k, rr, cc])

    return {"code": code, "kernel_idx": k, "digit": digit, "test_index": idx,
            "center": [rr, cc],
            "patch": np.round(patch, 4).tolist(),
            "kernel": np.round(Wk, 4).tolist(),
            "product": np.round(prod, 4).tolist(),
            "sum": round(s, 6), "bias": round(bk, 6), "pre_relu": round(z, 6),
            "relu": round(out_relu, 6), "program": round(prog, 6),
            "match": bool(abs(out_relu - prog) < 1e-6)}


# ==================================================================== 特征图
def featuremap_report(code="B3", seed=42, digits=(3, 8)):
    """同一模型对数字 3 和 8 的每通道响应统计。"""
    Xtr, ytr, Xva, yva, Xte, yte = data28.load()
    net, meta = load_model(code, seed)
    conv = net.layers[0]
    out = {"code": code, "cout": meta["cout"], "per_digit": {}}
    for d in digits:
        idx = int(np.where(yte == d)[0][0])
        img = Xte[idx:idx + 1]
        a = np.maximum(conv.forward(img), 0)[0]             # (Cout,28,28)
        stats = {
            "test_index": idx,
            "mean": np.round(a.mean(axis=(1, 2)), 4).tolist(),
            "max": np.round(a.max(axis=(1, 2)), 4).tolist(),
            "std": np.round(a.std(axis=(1, 2)), 4).tolist(),
            "zero_ratio": np.round((a <= 0).mean(axis=(1, 2)), 4).tolist(),
            "sum": np.round(a.sum(axis=(1, 2)), 4).tolist(),
        }
        out["per_digit"][str(d)] = stats
    return out


def pool_demo(code="C3", seed=42, digit=3):
    """展示一张真实特征图上 4x4 区域池化前后的实际矩阵。"""
    Xtr, ytr, Xva, yva, Xte, yte = data28.load()
    net, meta = load_model(code, seed)
    conv, relu, pool = net.layers[0], net.layers[1], net.layers[2]
    idx = int(np.where(yte == digit)[0][0])
    img = Xte[idx:idx + 1]
    a = relu.forward(conv.forward(img))                     # (1,C,28,28)
    c = int(np.argmax(a.mean(axis=(2, 3))[0]))              # 平均激活最强的通道
    # 选一个 4x4 且落在偶数格上的区域，保证池化窗口对齐
    m = a[0, c]
    best, best_rc = -1.0, (0, 0)
    for r in range(0, 25, 2):
        for cc in range(0, 25, 2):
            v = m[r:r + 4, cc:cc + 4].sum()
            if v > best:
                best, best_rc = v, (r, cc)
    r, cc = best_rc
    patch = m[r:r + 4, cc:cc + 4]
    pooled = patch.reshape(2, 2, 2, 2).max(axis=(1, 3))
    return {"code": code, "channel": c, "digit": digit, "test_index": idx,
            "origin": [r, cc],
            "before": np.round(patch, 4).tolist(),
            "after": np.round(pooled, 4).tolist(),
            "loss_ratio": float(round(1 - pooled.sum() / (patch.sum() + 1e-12), 4))}


# ==================================================================== 冗余
def redundancy(code="B3", seed=42, n_img=2000):
    """权重相关、特征相关、SVD 有效秩三层分析。"""
    Xtr, ytr, Xva, yva, Xte, yte = data28.load()
    net, meta = load_model(code, seed)
    conv = net.layers[0]
    cout = meta["cout"]

    W = conv.W[:, 0].reshape(cout, -1)
    Wn = W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-12)
    wcorr = Wn @ Wn.T
    w_off = wcorr[~np.eye(cout, dtype=bool)]

    A = np.maximum(conv.forward(Xte[:n_img]), 0)            # (n,C,28,28)
    # 特征相关：每个通道在所有图的所有位置上的响应序列
    F = A.transpose(1, 0, 2, 3).reshape(cout, -1)
    Fc = F - F.mean(axis=1, keepdims=True)
    Fn = Fc / (np.linalg.norm(Fc, axis=1, keepdims=True) + 1e-12)
    fcorr = Fn @ Fn.T
    f_off = fcorr[~np.eye(cout, dtype=bool)]

    # SVD：响应矩阵是 (Cout, n*784)，通道数远小于样本维度。
    # 直接对 Cout×Cout 的协方差矩阵求特征值，等价于求奇异值平方，但快几个数量级。
    G = (Fc @ Fc.T) / Fc.shape[1]                     # (Cout,Cout) 协方差
    ev = np.linalg.eigvalsh(G.astype(np.float64))[::-1]
    ev = np.maximum(ev, 0.0)
    s = np.sqrt(ev * Fc.shape[1])                     # 与真实奇异值同尺度
    energy = np.cumsum(s ** 2) / np.sum(s ** 2)

    def rank_at(p):
        return int(np.searchsorted(energy, p) + 1)

    return {
        "code": code, "cout": cout, "n_img": n_img,
        "w_corr_median": float(np.median(w_off)), "w_corr_max": float(w_off.max()),
        "w_corr_min": float(w_off.min()),
        "f_corr_median": float(np.median(f_off)), "f_corr_max": float(f_off.max()),
        "f_corr_min": float(f_off.min()),
        "sv": np.round(s, 3).tolist()[:12],
        "energy": np.round(energy, 4).tolist()[:12],
        "rank90": rank_at(0.90), "rank95": rank_at(0.95), "rank99": rank_at(0.99),
        "cond": float(s[0] / (s[-1] + 1e-12)),
    }


# ==================================================================== 资源
def resources():
    return {
        "cpu_count": int(__import__("os").cpu_count()),
        "peak_rss_mb": float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024),
        "numpy": np.__version__,
        "python": __import__("sys").version.split()[0],
    }


# ==================================================================== 主流程
def main():
    t_all = time.time()
    Xtr, ytr, Xva, yva, Xte, yte = data28.load()
    out = {"env": resources(), "models": {}, "bench": {}, "shift": {},
           "kernel": {}, "manual": {}, "fm": {}, "pool": {}, "redundancy": {}}

    print("=== 模型结构 ===", flush=True)
    for code in ["A0", "A1", "A2", "B1", "B2", "B3", "B4", "C1", "C2", "C3", "C4", "D1", "D2"]:
        m, meta = load_model(code)
        out["models"][code] = meta
        print(f"  {code} kind={meta['kind']} cout={meta['cout']:>3} "
              f"enc={meta['enc']:>7,} head={meta['head']:>8,} "
              f"total={meta['params']:>8,} MACs={meta['macs']:>9,}", flush=True)

    print("=== 推理性能（batch=1 中位数/P95，batch=128） ===", flush=True)
    for code in ["A0", "A1", "A2", "B1", "B2", "B3", "B4", "C1", "C2", "C3", "C4", "D1", "D2"]:
        m, _ = load_model(code)
        b = bench(m, Xte)
        out["bench"][code] = b
        print(f"  {code} {b['lat_median_ms']*1000:>7.1f}us  p95 {b['lat_p95_ms']*1000:>7.1f}us  "
              f"b128 {b['batch128_ms']:>6.2f}ms  {b['throughput_ips']:>8.0f} img/s", flush=True)

    print("=== 平移鲁棒性 ===", flush=True)
    for code in ["A1", "B3", "C3", "D1", "A2", "B4", "C4"]:
        m, _ = load_model(code)
        s = shift_suite(m, Xte, yte)
        out["shift"][code] = s
        print(f"  {code} base {s['base_acc']*100:.2f}%  全体平均 {s['all_mean']*100:.2f}%  "
              f"方向均值 " + " ".join(f"{k}{v*100:.2f}" for k, v in s["dir_mean"].items()),
              flush=True)

    print("=== 卷积核 ===", flush=True)
    for code in ["B3", "C3"]:
        out["kernel"][code] = kernel_report(code)
        k = out["kernel"][code]
        print(f"  {code} 范数 {k['norm_min']:.3f}~{k['norm_max']:.3f} "
              f"权重相关中位 {k['w_corr_median']:.3f} 平均激活 {k['act_mean_overall']:.4f}", flush=True)

    print("=== 手算卷积 ===", flush=True)
    out["manual"] = manual_conv("B3")
    m = out["manual"]
    print(f"  kernel {m['kernel_idx']} at {m['center']} sum={m['sum']:.6f} "
          f"+b={m['pre_relu']:.6f} relu={m['relu']:.6f} 程序={m['program']:.6f} "
          f"一致={m['match']}", flush=True)

    print("=== 特征图 ===", flush=True)
    out["fm"] = featuremap_report("B3")
    out["pool"] = pool_demo("C3")
    print(f"  pool 通道 {out['pool']['channel']} 区域 {out['pool']['origin']}", flush=True)

    print("=== 冗余与有效秩 ===", flush=True)
    for code in ["B3", "C3"]:
        out["redundancy"][code] = redundancy(code)
        r = out["redundancy"][code]
        print(f"  {code} 权重相关 {r['w_corr_median']:.3f} 特征相关 {r['f_corr_median']:.3f} "
              f"有效秩 90%={r['rank90']} 95%={r['rank95']} 99%={r['rank99']}", flush=True)

    out["analysis_seconds"] = round(time.time() - t_all, 1)
    out["peak_rss_mb"] = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024)
    (C.DIR_METRICS / "analysis.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"\n分析完成 {out['analysis_seconds']}s 峰值内存 {out['peak_rss_mb']:.0f}MB")


if __name__ == "__main__":
    main()
