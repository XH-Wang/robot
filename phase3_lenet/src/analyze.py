"""第三阶段全部数据采集：结构/计算量、推理性能、卷积核、多通道卷积、
第三层卷积与 Linear 对照、逐层特征、相关性/SVD、梯度、平移鲁棒性、混淆矩阵。

只采集并保存原始测量数据，不做任何结论性分析。
"""

import json
import time
import csv
import resource
import numpy as np
import torch
import torch.nn as nn

import config as C
import data as D
import models as M

torch.set_num_threads(C.THREADS)
EPS = 1e-12


def load_best(code, seed=42):
    m = M.build_model(code, seed)
    m.load_state_dict(torch.load(C.DIR_CKPT / f"{C.tag(code, seed)}_best.pt", weights_only=True))
    m.eval()
    return m


def load_init(code, seed=42):
    m = M.build_model(code, seed)
    st = torch.load(C.DIR_WEIGHTS / f"{C.tag(code, seed)}_init.pt", weights_only=True)
    m.load_state_dict(st)
    return m


def peak_rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2)


# ==================================================================== 1. 结构
def structure():
    out = {}
    for code in C.MODELS:
        rows = M.layer_table(code)
        ps = M.param_split(code)
        eo = M.extra_ops(code)
        model = M.build_model(code, 42)
        out[code] = dict(rows=rows, split=ps, macs=M.macs_total(code),
                         extra_ops=eo,
                         params_actual=M.count_params(model),
                         params_theory=C.THEORY_PARAMS[code],
                         params_match=M.count_params(model) == C.THEORY_PARAMS[code],
                         macs_row_sum=int(sum(r["macs"] for r in rows)),
                         elem_sum=int(sum(r["out_numel"] for r in rows if r["type"] != "relu")),
                         bytes_sum=int(sum(r["out_bytes"] for r in rows)))
    return out


# ================================================================ 2. 推理性能
def bench_one(model, batch_sizes=(1, 8, 32, 128)):
    res = []
    x_full = torch.randn(256, 1, 28, 28)
    plan = {1: (20, 200), 8: (20, 100), 32: (10, 100), 128: (10, 100)}
    with torch.inference_mode():
        for bs in batch_sizes:
            warm, meas = plan[bs]
            x = x_full[:bs]
            for _ in range(warm):
                model(x)
            ts = []
            for _ in range(meas):
                t0 = time.perf_counter()
                model(x)
                ts.append(time.perf_counter() - t0)
            a = np.array(ts) * 1000.0                       # ms
            res.append(dict(batch=bs, warmup=warm, measure=meas,
                            mean_ms=float(a.mean()), p50_ms=float(np.percentile(a, 50)),
                            p95_ms=float(np.percentile(a, 95)), p99_ms=float(np.percentile(a, 99)),
                            std_ms=float(a.std(ddof=1)),
                            img_per_s=float(bs / (a.mean() / 1000.0))))
    return res


def bench_all():
    out = {}
    for code in C.MODELS:
        m = load_best(code)
        out[code] = dict(rows=bench_one(m), peak_rss_mb=peak_rss_mb(),
                         threads=torch.get_num_threads())
    return out


# =========================================================== 3. 第一层卷积核
@torch.no_grad()
def activations_first_layer(model, X, bs=500):
    """返回第一层 ReLU 后每个通道在给定图片集合上的 mean/max/std/zero 比例。"""
    relu_mod = [m for m in model.modules() if isinstance(m, nn.ReLU)][0]
    relu_out = []
    h = relu_mod.register_forward_hook(lambda m, i, o: relu_out.append(o))
    acts = []
    for i in range(0, len(X), bs):
        relu_out.clear()
        model(X[i:i + bs])
        acts.append(relu_out[0].clone())
    h.remove()
    A = torch.cat(acts, 0)                                  # (N,C,H,W)
    N = A.shape[0]
    r = dict(
        mean=A.mean(dim=(0, 2, 3)).tolist(),
        max=A.amax(dim=(0, 2, 3)).tolist(),
        std=A.std(dim=(0, 2, 3)).tolist(),
        zero_ratio=(A == 0).float().mean(dim=(0, 2, 3)).tolist(),
        shape=list(A.shape),
    )
    return r


def first_layer_kernels(X2000):
    out = {}
    for code in C.MODELS:
        m = load_best(code)
        mi = load_init(code)
        conv = [x for x in m.modules() if isinstance(x, nn.Conv2d)][0]
        convi = [x for x in mi.modules() if isinstance(x, nn.Conv2d)][0]
        act = activations_first_layer(m, X2000)
        W = conv.weight.detach().numpy()
        Wi = convi.weight.detach().numpy()
        b = conv.bias.detach().numpy()
        bi = convi.bias.detach().numpy()
        rows = []
        for c in range(W.shape[0]):
            d = W[c] - Wi[c]
            rows.append(dict(
                idx=c,
                W_init=Wi[c].tolist(), W_trained=W[c].tolist(),
                b_init=float(bi[c]), b_trained=float(b[c]),
                w_norm=float(np.linalg.norm(W[c])),
                w_norm_init=float(np.linalg.norm(Wi[c])),
                change=float(np.linalg.norm(d)),
                rel_change=float(np.linalg.norm(d) / (np.linalg.norm(Wi[c]) + EPS)),
                mean_act=float(act["mean"][c]), max_act=float(act["max"][c]),
                std_act=float(act["std"][c]), zero_ratio=float(act["zero_ratio"][c]),
            ))
        order = np.argsort([-r["mean_act"] for r in rows])
        k = len(rows)
        pick = [int(order[0]), int(order[max(0, k // 3)]), int(order[min(k - 1, (2 * k) // 3)]), int(order[-1])]
        out[code] = dict(rows=rows, representative=pick,
                         act_shape=act["shape"],
                         norm_range=[float(min(r["w_norm"] for r in rows)),
                                     float(max(r["w_norm"] for r in rows))],
                         mean_act_overall=float(np.mean([r["mean_act"] for r in rows])),
                         rel_change_mean=float(np.mean([r["rel_change"] for r in rows])))
    return out


# ================================================= 4. 第二层多通道卷积核
def second_layer_kernels(X2000):
    out = {}
    for code in ("L1", "L3"):
        m = load_best(code)
        convs = [x for x in m.modules() if isinstance(x, nn.Conv2d)]
        c2 = convs[1]
        W = c2.weight.detach().numpy()                      # (Cout,Cin,k,k)
        b = c2.bias.detach().numpy()
        # 选平均激活最高的输出通道
        store = []
        h = c2.register_forward_hook(lambda mo, i, o: store.append(o))
        with torch.no_grad():
            for i in range(0, len(X2000), 500):
                m(X2000[i:i + 500])
        h.remove()
        A = torch.cat(store, 0)
        act = A.mean(dim=(0, 2, 3)).numpy()
        maxact = A.amax(dim=(0, 2, 3)).numpy()
        oc = int(np.argmax(act))
        rows = []
        for ic in range(W.shape[1]):
            rows.append(dict(input_channel=ic, W=W[oc, ic].tolist(),
                             w_norm=float(np.linalg.norm(W[oc, ic])),
                             mean_act=None))
        out[code] = dict(w_shape=list(W.shape), out_channel=oc,
                         bias=float(b[oc]), in_channels=rows,
                         act_mean_all=[float(x) for x in act],
                         act_max_all=[float(x) for x in maxact])
    return out


# ============================================ 5. 多通道卷积手动验证（L3 conv2）
@torch.no_grad()
def manual_conv_l3(Xte, img_idx=0, row=4, col=4):
    m = load_best("L3")
    mods = list(m)
    # 逐层跑，取 conv2 的输入（pool1 输出）与 conv2 权重
    x = Xte[img_idx:img_idx + 1]
    trace = {}
    for layer in mods:
        x = layer(x)
        n = type(layer).__name__
        trace[f"{n}_{len(trace)}"] = x
    # 重新逐层取值
    x = Xte[img_idx:img_idx + 1]
    feats = {}
    for i, layer in enumerate(mods):
        x = layer(x)
        feats[i] = x
    names = [type(l).__name__ for l in mods]
    conv_idx = [i for i, l in enumerate(mods) if isinstance(l, nn.Conv2d)]
    i2 = conv_idx[1]
    inp = feats[i2 - 1]                                   # relu1->pool1 后
    # 精确取 pool1 输出
    pool1_out = feats[i2 - 1]
    conv2 = mods[i2]
    W = conv2.weight.detach().numpy()
    b = conv2.bias.detach().numpy()
    oc = 0
    k = W.shape[2]
    pad = conv2.padding[0]; st = conv2.stride[0]
    r0, c0 = row * st - pad, col * st - pad
    patch = pool1_out[0, :, r0:r0 + k, c0:c0 + k].numpy()   # (6,5,5)
    kern = W[oc]                                                # (6,5,5)
    prod = patch * kern
    ch_sum = prod.reshape(prod.shape[0], -1).sum(axis=1)
    total = float(ch_sum.sum())
    pre = total + float(b[oc])
    relu = max(0.0, pre)
    with torch.inference_mode():
        y = conv2(pool1_out)
    actual = float(y[0, oc, row, col])
    return dict(model="L3", test_index=img_idx, out_channel=oc, row=row, col=col,
                input_shape=list(pool1_out.shape), conv_out_shape=list(y.shape),
                patches=patch.tolist(), kernels=kern.tolist(), products=prod.tolist(),
                channel_sums=[float(v) for v in ch_sum], sum_total=total,
                bias=float(b[oc]), pre_relu=pre, post_relu=relu, program=actual,
                abs_err=abs(pre - actual))


@torch.no_grad()
def manual_conv_l1(Xte, img_idx=0, row=5, col=5):
    m = load_best("L1")
    mods = list(m)
    x = Xte[img_idx:img_idx + 1]
    feats = {}
    for i, layer in enumerate(mods):
        x = layer(x)
        feats[i] = x
    conv_idx = [i for i, l in enumerate(mods) if isinstance(l, nn.Conv2d)]
    i2 = conv_idx[1]
    inp = feats[i2 - 1]
    conv2 = mods[i2]
    W = conv2.weight.detach().numpy()
    b = conv2.bias.detach().numpy()
    oc = 0
    k = W.shape[2]
    pad = conv2.padding[0]; st = conv2.stride[0]
    r0, c0 = row * st - pad, col * st - pad
    patch = inp[0, :, r0:r0 + k, c0:c0 + k].numpy()
    kern = W[oc]
    prod = patch * kern
    ch_sum = prod.reshape(prod.shape[0], -1).sum(axis=1)
    total = float(ch_sum.sum())
    pre = total + float(b[oc])
    with torch.inference_mode():
        y = conv2(inp)
    actual = float(y[0, oc, row, col])
    return dict(model="L1", test_index=img_idx, out_channel=oc, row=row, col=col,
                input_shape=list(inp.shape), conv_out_shape=list(y.shape), pad=pad, stride=st,
                channel_sums=[float(v) for v in ch_sum], sum_total=total,
                bias=float(b[oc]), pre_relu=pre, post_relu=max(0.0, pre),
                program=actual, abs_err=abs(pre - actual),
                patch_norms=[float(np.linalg.norm(patch[c])) for c in range(patch.shape[0])],
                kernel_norms=[float(np.linalg.norm(kern[c])) for c in range(kern.shape[0])])


# ===================================== 6. L3 第三层卷积 vs Linear(400,120) 对照
@torch.no_grad()
def conv_vs_linear(Xte, n=128):
    m = load_best("L3")
    mods = list(m)
    conv_idx = [i for i, l in enumerate(mods) if isinstance(l, nn.Conv2d)]
    i3 = conv_idx[2]
    conv3 = mods[i3]
    x = Xte[:n]
    feats = None
    for i, layer in enumerate(mods):
        x = layer(x)
        if i == i3 - 1:
            feats = x                                   # (n,16,5,5)
    conv_out = conv3(feats)                             # (n,120,1,1)
    W = conv3.weight.detach()                           # (120,16,5,5)
    b = conv3.bias.detach()
    lin = nn.Linear(400, 120, bias=True)
    with torch.no_grad():
        lin.weight.copy_(W.reshape(120, 400))
        lin.bias.copy_(b)
    lin_out = lin(feats.reshape(n, 400)).reshape(n, 120, 1, 1)
    diff = (conv_out - lin_out).abs()

    def timeit(fn, reps=50):
        for _ in range(10):
            fn()
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            ts.append(time.perf_counter() - t0)
        return float(np.mean(ts) * 1000), float(np.percentile(ts, 95) * 1000)

    cm, cp = timeit(lambda: conv3(feats))
    lm, lp = timeit(lambda: lin(feats.reshape(n, 400)))
    return dict(n_images=n, conv_out_shape=list(conv_out.shape), lin_out_shape=list(lin_out.shape),
                max_abs_err=float(diff.max()), mean_abs_err=float(diff.mean()),
                mse=float((diff ** 2).mean()),
                conv_params=int(W.numel() + b.numel()), lin_params=int(lin.weight.numel() + lin.bias.numel()),
                conv_macs=int(120 * 400 * n), lin_macs=int(120 * 400 * n),
                conv_mean_ms=cm, conv_p95_ms=cp, lin_mean_ms=lm, lin_p95_ms=lp,
                conv_macs_per_img=120 * 400, lin_macs_per_img=120 * 400)


# ================================================== 7. 逐层特征统计
PROBE_IDX = (0, 18, 61)


@torch.no_grad()
def layer_features(Xte, yte):
    out = {}
    for code in C.MODELS:
        m = load_best(code)
        mods = list(m)
        out[code] = {}
        for idx in PROBE_IDX:
            x = Xte[idx:idx + 1]
            recs = []
            xin = x
            for i, layer in enumerate(mods):
                xout = layer(xin)
                nm = type(layer).__name__
                v = xout.reshape(-1)
                rec = dict(index=i, layer=f"{nm}_{i}", type=nm,
                           in_shape=list(xin.shape), out_shape=list(xout.shape),
                           min=float(v.min()), max=float(v.max()), mean=float(v.mean()),
                           std=float(v.std(unbiased=False)), l2=float(v.norm()),
                           zero_ratio=float((v == 0).float().mean()))
                if xout.dim() == 4:
                    Cc = xout.shape[1]
                    A = xout[0]
                    rec["per_channel"] = [dict(
                        ch=c,
                        mean=float(A[c].mean()), max=float(A[c].max()),
                        std=float(A[c].std(unbiased=False)),
                        zero_ratio=float((A[c] == 0).float().mean()),
                        l2=float(A[c].norm())) for c in range(Cc)]
                recs.append(rec)
                xin = xout
            logits = xin.reshape(-1)
            prob = torch.softmax(logits, 0)
            out[code][str(idx)] = dict(true_label=int(yte[idx]),
                                      pred_label=int(logits.argmax()),
                                      layers=recs,
                                      logits=[float(t) for t in logits],
                                      probs=[float(t) for t in prob])
    return out


@torch.no_grad()
def lenet_detail(Xte, yte, idx=0):
    """L3 额外展示：conv1 中心 5x5（6 张）、conv2 10x10（4 张代表）、pool2 5x5（同 4 张）、
    conv3 120 维、fc1 84 维、logits、softmax。"""
    m = load_best("L3")
    mods = list(m)
    x = Xte[idx:idx + 1]
    feats = {}
    for i, layer in enumerate(mods):
        x = layer(x)
        feats[i] = x
    conv_idx = [i for i, l in enumerate(mods) if isinstance(l, nn.Conv2d)]
    c1, c2, c3 = conv_idx
    r1, p1 = c1 + 1, c1 + 2
    r2, p2 = c2 + 1, c2 + 2
    r3 = c3 + 1
    # conv1 relu 后 6 张中心 5x5
    A1 = feats[r1][0]
    center1 = [[float(v) for v in A1[c, 12:17, 12:17].reshape(-1).tolist()] for c in range(6)]
    center1 = [A1[c, 12:17, 12:17].tolist() for c in range(6)]
    # conv2 relu 后 16 张，取 4 张代表（按均值排序取 1、1/3、2/3、末）
    A2 = feats[r2][0]
    means = [float(A2[c].mean()) for c in range(A2.shape[0])]
    order = np.argsort([-v for v in means])
    k = A2.shape[0]
    pick = [int(order[0]), int(order[max(0, k // 3)]), int(order[min(k - 1, (2 * k) // 3)]), int(order[-1])]
    maps10 = {str(c): A2[c].tolist() for c in pick}
    A2p = feats[p2][0]
    maps5 = {str(c): A2p[c].tolist() for c in pick}
    # 第三层输出 120 维（conv3 relu 后）
    v120 = feats[r3].reshape(-1)
    fc1_idx = [i for i, l in enumerate(mods) if isinstance(l, nn.Linear)][0]
    v84 = feats[fc1_idx + 1].reshape(-1)
    logits = feats[len(mods) - 1].reshape(-1)
    prob = torch.softmax(logits, 0)
    return dict(test_index=idx, true_label=int(yte[idx]),
                conv1_relu_center5x5=center1,
                conv2_pick_channels=pick, conv2_channel_means=means,
                conv2_relu_10x10=maps10, pool2_5x5=maps5,
                conv3_relu_120=[float(t) for t in v120],
                fc1_relu_84=[float(t) for t in v84],
                logits=[float(t) for t in logits],
                probs=[float(t) for t in prob],
                pred=int(logits.argmax()))


# ============================================ 8. 特征相关性与 SVD
def corr_svd(A):
    """A: (N, C) numpy。返回相关系数统计与 SVD 数据。"""
    mu = A.mean(axis=0)
    sd = A.std(axis=0)
    zero_ch = np.where(sd < 1e-9)[0].tolist()
    Ac = A - mu
    Cn = Ac.T @ Ac / max(1, A.shape[0] - 1)
    d = np.sqrt(np.diag(Cn)).clip(EPS)
    R = Cn / np.outer(d, d)
    iu = np.triu_indices(R.shape[0], 1)
    off = R[iu]
    abs_off = np.abs(off)
    mx = int(np.argmax(abs_off)) if abs_off.size else 0
    rows = np.where(np.triu(np.ones_like(R, dtype=bool), 1))[0]
    cols = np.where(np.triu(np.ones_like(R, dtype=bool), 1))[1]
    sv = np.linalg.svd(Ac, compute_uv=False)
    energy = sv ** 2
    etot = energy.sum()
    cum = np.cumsum(energy) / (etot + EPS)
    dim = len(sv)
    ce = {}
    for k in (1, 2, 4, 8, 16):
        ce[str(k)] = float(cum[k - 1]) if k <= dim else None
    def need(th):
        idx = int(np.searchsorted(cum, th) + 1)
        return idx if idx <= dim else None
    return dict(n_samples=int(A.shape[0]), n_channels=int(A.shape[1]),
                zero_var_channels=zero_ch,
                corr_signed_median=float(np.median(off)) if off.size else None,
                corr_abs_median=float(np.median(abs_off)) if abs_off.size else None,
                corr_max_abs=float(abs_off[mx]) if abs_off.size else None,
                corr_max_pair=[int(rows[mx]), int(cols[mx])] if abs_off.size else None,
                singular_values=[float(v) for v in sv],
                cum_energy=ce, dim90=need(0.90), dim95=need(0.95), dim99=need(0.99))


@torch.no_grad()
def redundancy(X, n=2000):
    Xs = X[:n]
    out = {}
    for code in C.MODELS:
        m = load_best(code)
        mods = list(m)
        conv_idx = [i for i, l in enumerate(mods) if isinstance(l, nn.Conv2d)]
        rec = {}
        for ci in conv_idx:
            store = []
            h = mods[ci].register_forward_hook(lambda mo, i, o: store.append(o))
            for i in range(0, n, 500):
                m(Xs[i:i + 500])
            h.remove()
            A = torch.cat(store, 0)                      # (N,C,H,W)
            relu_idx = ci + 1
            store2 = []
            h2 = mods[relu_idx].register_forward_hook(lambda mo, i, o: store2.append(o))
            for i in range(0, n, 500):
                m(Xs[i:i + 500])
            h2.remove()
            Ar = torch.cat(store2, 0)
            # pool 后（若紧跟 pool）
            Ap = None
            if relu_idx + 1 < len(mods) and isinstance(mods[relu_idx + 1], nn.MaxPool2d):
                store3 = []
                h3 = mods[relu_idx + 1].register_forward_hook(lambda mo, i, o: store3.append(o))
                for i in range(0, n, 500):
                    m(Xs[i:i + 500])
                h3.remove()
                Ap = torch.cat(store3, 0)
            conv_name = f"conv{ci}"
            for tag, T in (("relu", Ar), ("pool", Ap)):
                if T is None:
                    continue
                B, Cc, H, Wd = T.shape
                arr = T.permute(0, 2, 3, 1).reshape(-1, Cc).numpy()
                key = f"conv{conv_idx.index(ci) + 1}_{tag}"
                rec[key] = corr_svd(arr)
        out[code] = rec
    return out


# ==================================================== 9. 平移鲁棒性
def shift_tensor(X, dy, dx):
    """零填充平移，不循环。"""
    out = torch.zeros_like(X)
    H, W = X.shape[2], X.shape[3]
    ys, yd = (0, dy) if dy >= 0 else (-dy, 0)
    xs, xd = (0, dx) if dx >= 0 else (-dx, 0)
    hh = H - abs(dy)
    ww = W - abs(dx)
    out[:, :, yd:yd + hh, xd:xd + ww] = X[:, :, ys:ys + hh, xs:xs + ww]
    return out


def bbox_table(X):
    """一次性计算每张图前景（>0.1）的 bbox，返回 (has, y0, y1, x0, x1)。"""
    A = X.numpy()[:, 0]
    n = len(A)
    has = np.zeros(n, dtype=bool)
    y0 = np.zeros(n, int); y1 = np.zeros(n, int)
    x0 = np.zeros(n, int); x1 = np.zeros(n, int)
    for i in range(n):
        ys, xs = np.where(A[i] > 0.1)
        if len(ys) == 0:
            continue
        has[i] = True
        y0[i], y1[i], x0[i], x1[i] = ys.min(), ys.max(), xs.min(), xs.max()
    return has, y0, y1, x0, x1


@torch.no_grad()
def predict(model, X, bs=1000):
    model.eval()
    outs = []
    for i in range(0, len(X), bs):
        outs.append(model(X[i:i + bs]))
    return torch.cat(outs, 0)


def robustness(Xte, yte):
    dirs = [("左", 0, -1), ("右", 0, 1), ("上", -1, 0), ("下", 1, 0)]
    mags = (1, 2, 4)
    has, y0, y1, x0, x1 = bbox_table(Xte)
    H = W = 28

    models = {}
    for code in C.MODELS:
        for seed in C.SEEDS:
            models[f"{code}_s{seed}"] = load_best(code, seed)

    out = {k: dict(shifts={}, safe={}) for k in models}

    # 基础准确率
    base_correct = {}
    for k, m in models.items():
        base_correct[k] = (predict(m, Xte).argmax(1) == yte).numpy()
        out[k]["base_acc"] = float(base_correct[k].mean())

    for dn, dy, dx in dirs:
        for mg in mags:
            key = f"{dn}{mg}"
            sy, sx = dy * mg, dx * mg
            Xs = shift_tensor(Xte, sy, sx)
            ok = has & (y0 + sy >= 0) & (y1 + sy <= H - 1) & (x0 + sx >= 0) & (x1 + sx <= W - 1)
            for k, m in models.items():
                corr = (predict(m, Xs).argmax(1) == yte).numpy()
                out[k]["shifts"][key] = dict(acc=float(corr.mean()), n=int(len(corr)),
                                             correct=int(corr.sum()))
                bc = base_correct[k]
                out[k]["safe"][key] = dict(
                    n=int(ok.sum()), before_acc=float(bc[ok].mean()),
                    after_acc=float(corr[ok].mean()),
                    delta=float(corr[ok].mean() - bc[ok].mean()))

    for k, rec in out.items():
        vals = [v["acc"] for v in rec["shifts"].values()]
        rec["mean12"] = float(np.mean(vals))
        rec["by_mag"] = {str(mg): float(np.mean([rec["shifts"][f"{dn}{mg}"]["acc"] for dn, _, _ in dirs]))
                         for mg in mags}
        rec["by_dir"] = {dn: float(np.mean([rec["shifts"][f"{dn}{mg}"]["acc"] for mg in mags]))
                         for dn, _, _ in dirs}
        rec["safe_mean_before"] = float(np.mean([v["before_acc"] for v in rec["safe"].values()]))
        rec["safe_mean_after"] = float(np.mean([v["after_acc"] for v in rec["safe"].values()]))
    return out


# ================================================ 10. 混淆矩阵与错误样本
@torch.no_grad()
def errors(Xte, yte):
    res = {}
    preds = {}
    confs = {}
    for code in C.MODELS:
        m = load_best(code, 42)
        logits = predict(m, Xte)
        prob = torch.softmax(logits, 1)
        pred = logits.argmax(1)
        preds[code] = pred
        confs[code] = prob
        cm = torch.zeros(10, 10, dtype=torch.int64)
        for t, p in zip(yte.tolist(), pred.tolist()):
            cm[t, p] += 1
        per_class = []
        for c in range(10):
            tot = int(cm[c].sum())
            corr = int(cm[c, c])
            per_class.append(dict(cls=c, total=tot, correct=corr, errors=tot - corr,
                                  acc=corr / tot if tot else None))
        wrong = (pred != yte)
        idx_wrong = torch.where(wrong)[0]
        p_wrong = prob[idx_wrong, pred[idx_wrong]]
        top = idx_wrong[torch.argsort(p_wrong, descending=True)[:10]]
        top_list = [dict(index=int(i), true=int(yte[i]), pred=int(pred[i]),
                         conf=float(prob[i, pred[i]]),
                         all_probs=[float(v) for v in prob[i]]) for i in top]
        res[code] = dict(confusion=cm.tolist(), per_class=per_class,
                         n_correct=int((pred == yte).sum()), n_total=int(len(yte)),
                         test_acc=float((pred == yte).float().mean()),
                         top_confident_errors=top_list)
    l0, l3 = preds["L0"], preds["L3"]
    cls = dict(
        l0_wrong_l3_right=int(((l0 != yte) & (l3 == yte)).sum()),
        l0_right_l3_wrong=int(((l0 == yte) & (l3 != yte)).sum()),
        both_wrong=int(((l0 != yte) & (l3 != yte)).sum()),
        both_right=int(((l0 == yte) & (l3 == yte)).sum()),
    )
    groups = {}
    mask = {
        "l0_wrong_l3_right": (l0 != yte) & (l3 == yte),
        "l0_right_l3_wrong": (l0 == yte) & (l3 != yte),
        "both_wrong": (l0 != yte) & (l3 != yte),
    }
    for k, mk in mask.items():
        idx = torch.where(mk)[0][:10]
        groups[k] = [dict(index=int(i), true=int(yte[i]),
                          l0_pred=int(l0[i]), l0_conf=float(confs["L0"][i, l0[i]]),
                          l3_pred=int(l3[i]), l3_conf=float(confs["L3"][i, l3[i]])) for i in idx]
    return dict(per_model=res, cross=cls, cross_samples=groups)


# ==================================================== 11. 梯度汇总
def gradients():
    out = {}
    for code in C.MODELS:
        for seed in C.SEEDS:
            tag = C.tag(code, seed)
            ep = {}
            for e in C.GRAD_EPOCHS:
                p = C.DIR_GRAD / f"{tag}_e{e}.json"
                if p.exists():
                    ep[str(e)] = json.load(open(p))
            out[tag] = ep
    return out


# ==================================================== 主流程
def main():
    t_all = time.perf_counter()
    Xtr, ytr, Xva, yva, Xte, yte = D.load_tensors()
    X2000 = Xte[:2000]

    res = {}
    res["env"] = dict(torch=torch.__version__, threads=torch.get_num_threads(),
                      interop=torch.get_num_interop_threads(),
                      device=C.DEVICE, numpy=np.__version__,
                      peak_rss_mb=peak_rss_mb())

    print("[1/10] structure", flush=True)
    res["structure"] = structure()

    print("[2/10] bench", flush=True)
    res["bench"] = bench_all()

    print("[3/10] first layer kernels", flush=True)
    res["kernels"] = first_layer_kernels(X2000)

    print("[4/10] second layer kernels", flush=True)
    res["second_kernels"] = second_layer_kernels(X2000)

    print("[5/10] manual conv", flush=True)
    res["manual"] = dict(l3=manual_conv_l3(Xte), l1=manual_conv_l1(Xte))

    print("[6/10] conv3 vs linear", flush=True)
    res["conv3_vs_linear"] = conv_vs_linear(Xte, 128)

    print("[7/10] layer features", flush=True)
    res["features"] = layer_features(Xte, yte)
    res["lenet_detail"] = lenet_detail(Xte, yte, 0)

    print("[8/10] redundancy", flush=True)
    res["redundancy"] = redundancy(Xte, 2000)

    print("[9/10] robustness", flush=True)
    res["robustness"] = robustness(Xte, yte)

    print("[10/10] errors", flush=True)
    res["errors"] = errors(Xte, yte)

    res["gradients"] = gradients()
    res["runtime_s"] = time.perf_counter() - t_all
    res["peak_rss_mb"] = peak_rss_mb()

    with open(C.DIR_METRICS / "analysis.json", "w") as f:
        json.dump(res, f)
    print("done", res["runtime_s"], "s peak", res["peak_rss_mb"], "MB", flush=True)


if __name__ == "__main__":
    main()
