"""把 analysis.json + 训练结果整理成报告用的紧凑文本摘要。"""

import json
import numpy as np

import config as C

A = json.load(open(C.DIR_METRICS / "analysis.json"))
RUNS = json.load(open(C.DIR_METRICS / "runs.json"))
AGG = json.load(open(C.DIR_METRICS / "aggregate.json"))
CK = json.load(open(C.DIR_METRICS / "checks.json"))

P = print


def mat(m, nd=4, label=""):
    if label:
        P(label)
    a = np.asarray(m, dtype=float)
    while a.ndim > 2:
        a = a[0]
    if a.ndim == 1:
        P("  [" + ", ".join(f"{v:.{nd}f}" for v in a) + "]")
        return
    for row in a:
        P("  [" + ", ".join(f"{v:.{nd}f}" for v in row) + "]")


def vec(v, nd=4, per=10):
    s = []
    for i in range(0, len(v), per):
        s.append("  " + ", ".join(f"{x:.{nd}f}" for x in v[i:i + per]))
    P("\n".join(s))


def sec(t):
    P("\n" + "=" * 70)
    P(t)
    P("=" * 70)


# ---------------------------------------------------------------- 1 环境
sec("1 环境")
P(json.dumps(A["env"], ensure_ascii=False))
P("peak_rss_mb", round(A["peak_rss_mb"], 1), "runtime_s", round(A["runtime_s"], 1))
P("checkpoint对峰值", "analysis.json 单进程测量")

# ---------------------------------------------------------------- 2 结构
sec("2 结构")
for code in C.MODELS:
    s = A["structure"][code]
    P(f"--- {code} 实际参数 {s['params_actual']} 理论 {s['params_theory']} 匹配 {s['params_match']} "
      f"MACs {s['macs']} 额外 {s['extra_ops']}")
    P(f"    拆分 {s['split']}")
    for r in s["rows"]:
        P("  %-8s %-7s %-20s %-20s w=%-16s b=%-8s p=%-6d macs=%-7d rf=%-3d j=%d numel=%-6d B=%d" % (
            r["name"], r["type"], str(r["in_shape"]), str(r["out_shape"]),
            str(r["w_shape"]), str(r["b_shape"]), r["params"], r["macs"],
            r["rf"], r["eff_stride"], r["out_numel"], r["out_bytes"]))

# ---------------------------------------------------------------- 3 结果
sec("3 训练结果")
P("code seed params best_ep best_val_acc best_val_loss f_tr_acc f_tr_loss f_va_acc f_va_loss best_te final_te time_s ep_mean_s")
for r in sorted(RUNS, key=lambda x: (C.MODELS.index(x["code"]), C.SEEDS.index(x["seed"]))):
    P(f"{r['code']} {r['seed']} {r['params']} {r['best_epoch']} {r['best_val_acc']:.6f} {r['best_val_loss']:.6f} "
      f"{r['final_train_acc']:.6f} {r['final_train_loss']:.6f} {r['final_val_acc']:.6f} {r['final_val_loss']:.6f} "
      f"{r['best_test_acc']:.6f} {r['final_test_acc']:.6f} {r['train_time']:.1f} {r['epoch_time_mean']:.3f}")
P("--- 汇总")
for code in C.MODELS:
    a = AGG[code]
    P(code, "best_val", f"{a['best_val_acc']['mean']:.6f}±{a['best_val_acc']['std']:.6f}",
      f"max {a['best_val_acc']['max']:.6f} min {a['best_val_acc']['min']:.6f}",
      "| best_test", f"{a['best_test_acc']['mean']:.6f}±{a['best_test_acc']['std']:.6f}",
      f"max {a['best_test_acc']['max']:.6f} min {a['best_test_acc']['min']:.6f}",
      "| time", f"{a['train_time']['mean']:.1f}±{a['train_time']['std']:.1f}")
    P("   final_val", f"{a['final_val_acc']['mean']:.6f}±{a['final_val_acc']['std']:.6f}",
      "final_train", f"{a['final_train_acc']['mean']:.6f}±{a['final_train_acc']['std']:.6f}",
      "final_val_loss", f"{a['final_val_loss']['mean']:.6f}",
      "best_epoch", [int(x) for x in a["best_epoch"]["values"]])

# ---------------------------------------------------------------- 4 曲线
sec("4 逐轮（种子均值 / 标准差）")
import csv as _csv
EP = [1, 2, 3, 5, 10, 15, 20, 25, 30]
for code in C.MODELS:
    arr = {}
    for seed in C.SEEDS:
        rows = list(_csv.DictReader(open(C.DIR_METRICS / f"{code}_s{seed}.csv")))
        for r in rows:
            e = int(r["epoch"])
            arr.setdefault(e, []).append([float(r[k]) for k in
                                          ("train_loss", "train_acc", "val_loss", "val_acc", "epoch_time")])
    P(f"--- {code}")
    P("ep  train_loss        train_acc         val_loss         val_acc          epoch_time")
    for e in EP:
        a = np.array(arr[e])
        P(f"{e:2d}  {a[:,0].mean():.4f}±{a[:,0].std(ddof=1):.4f}  {a[:,1].mean():.4f}±{a[:,1].std(ddof=1):.4f}  "
          f"{a[:,2].mean():.4f}±{a[:,2].std(ddof=1):.4f}  {a[:,3].mean():.4f}±{a[:,3].std(ddof=1):.4f}  "
          f"{a[:,4].mean():.3f}")

# ---------------------------------------------------------------- 5 推理
sec("5 推理性能")
for code in C.MODELS:
    b = A["bench"][code]
    P(f"--- {code} peak_rss {b['peak_rss_mb']:.0f}MB threads {b['threads']}")
    for r in b["rows"]:
        P(f"  bs={r['batch']:<3d} warm{r['warmup']:<3d} meas{r['measure']:<3d} "
          f"mean {r['mean_ms']:.4f}ms p50 {r['p50_ms']:.4f} p95 {r['p95_ms']:.4f} p99 {r['p99_ms']:.4f} "
          f"std {r['std_ms']:.4f} {r['img_per_s']:.0f} img/s")

# ---------------------------------------------------------------- 6 第一层核
sec("6 第一层卷积核")
for code in C.MODELS:
    k = A["kernels"][code]
    P(f"--- {code} 代表核 {k['representative']} 范数范围 {k['norm_range'][0]:.4f}~{k['norm_range'][1]:.4f} "
      f"平均激活 {k['mean_act_overall']:.5f} 平均相对变化 {k['rel_change_mean']:.4f} act_shape {k['act_shape']}")
    for i in k["representative"]:
        r = k["rows"][i]
        P(f"  K{i:02d} b_init {r['b_init']:.6f} b {r['b_trained']:.6f} |W| {r['w_norm']:.4f} "
          f"|ΔW| {r['change']:.4f} rel {r['rel_change']:.4f} mean_act {r['mean_act']:.5f} "
          f"max_act {r['max_act']:.4f} std {r['std_act']:.4f} zero {r['zero_ratio']:.4f}")
        mat(r["W_init"], 4, "   init:")
        mat(r["W_trained"], 4, "   trained:")
    P("  全部通道: idx  |W| rel_chg mean_act max_act std zero b")
    for r in k["rows"]:
        P(f"   K{r['idx']:02d} {r['w_norm']:.4f} {r['rel_change']:.4f} {r['mean_act']:.5f} "
          f"{r['max_act']:.3f} {r['std_act']:.3f} {r['zero_ratio']:.3f} {r['b_trained']:+.4f}")

# ---------------------------------------------------------------- 7 第二层核
sec("7 第二层多通道核")
for code in ("L1", "L3"):
    k = A["second_kernels"][code]
    P(f"--- {code} W{k['w_shape']} 选中输出通道 {k['out_channel']} bias {k['bias']:.6f}")
    for r in k["in_channels"]:
        P(f"  输入通道{r['input_channel']} |W| {r['w_norm']:.4f}")
        mat(r["W"], 4)
    P("  该层全部输出通道平均激活:", [round(v, 5) for v in k["act_mean_all"]])
    P("  该层全部输出通道最大激活:", [round(v, 4) for v in k["act_max_all"]])

# ---------------------------------------------------------------- 8 手动卷积
sec("8 手动多通道卷积")
m3 = A["manual"]["l3"]
P(f"--- L3 第二层 图#{m3['test_index']} 输出通道{m3['out_channel']} 位置({m3['row']},{m3['col']}) "
  f"输入{m3['input_shape']} 输出{m3['conv_out_shape']}")
for c in range(len(m3["patches"])):
    P(f"  输入通道{c} 5x5 patch:")
    mat(m3["patches"][c], 6)
    P(f"  卷积核通道{c}:")
    mat(m3["kernels"][c], 6)
    P(f"  逐元素乘积{c}:")
    mat(m3["products"][c], 6)
P("  各通道乘积和:", [round(v, 6) for v in m3["channel_sums"]])
P(f"  6通道总和 {m3['sum_total']:.6f} bias {m3['bias']:.6f} pre_relu {m3['pre_relu']:.6f} "
  f"relu {m3['post_relu']:.6f} program {m3['program']:.6f} |err| {m3['abs_err']:.3e}")
m1 = A["manual"]["l1"]
P(f"--- L1 第二层 图#{m1['test_index']} 输出通道{m1['out_channel']} 位置({m1['row']},{m1['col']}) "
  f"输入{m1['input_shape']}")
P("  16通道乘积和:", [round(v, 6) for v in m1["channel_sums"]])
P(f"  总和 {m1['sum_total']:.6f} bias {m1['bias']:.6f} pre {m1['pre_relu']:.6f} "
  f"relu {m1['post_relu']:.6f} program {m1['program']:.6f} |err| {m1['abs_err']:.3e}")
P("  patch范数:", [round(v, 4) for v in m1["patch_norms"]])
P("  kernel范数:", [round(v, 4) for v in m1["kernel_norms"]])

# ---------------------------------------------------------------- 9 conv3 vs linear
sec("9 conv3 vs Linear")
P(json.dumps(A["conv3_vs_linear"], ensure_ascii=False, indent=1))

# ---------------------------------------------------------------- 10 逐层特征
sec("10 逐层特征统计")
for code in C.MODELS:
    for idx in ("0", "18", "61"):
        f = A["features"][code][idx]
        P(f"--- {code} 图#{idx} 真实 {f['true_label']} 预测 {f['pred_label']} "
          f"logits {[round(v,3) for v in f['logits']]} probs {[round(v,4) for v in f['probs']]}")
        for r in f["layers"]:
            P(f"  {r['layer']:<10s} {str(r['out_shape']):<18s} min {r['min']:+.4f} max {r['max']:+.4f} "
              f"mean {r['mean']:+.5f} std {r['std']:.5f} L2 {r['l2']:.3f} zero {r['zero_ratio']:.4f}")
            if "per_channel" in r:
                P("     per-ch mean:", [round(c["mean"], 4) for c in r["per_channel"]])
                P("     per-ch max :", [round(c["max"], 3) for c in r["per_channel"]])
                P("     per-ch std :", [round(c["std"], 4) for c in r["per_channel"]])
                P("     per-ch zero:", [round(c["zero_ratio"], 3) for c in r["per_channel"]])

# ---------------------------------------------------------------- 11 L3 细节
sec("11 L3 细节（图#0）")
d = A["lenet_detail"]
P(f"真实 {d['true_label']} 预测 {d['pred']} 通道选择 {d['conv2_pick_channels']}")
P("conv2 全部通道均值:", [round(v, 5) for v in d["conv2_channel_means"]])
for c in range(6):
    mat(d["conv1_relu_center5x5"][c], 4, f"conv1 relu 通道{c} 中心5x5:")
for c, m10 in d["conv2_relu_10x10"].items():
    mat(m10, 4, f"conv2 relu 通道{c} 10x10:")
for c, m5 in d["pool2_5x5"].items():
    mat(m5, 4, f"pool2 通道{c} 5x5:")
P("conv3 relu 120维:")
vec(d["conv3_relu_120"], 4, 12)
P("fc1 relu 84维:")
vec(d["fc1_relu_84"], 4, 12)
P("logits:", [round(v, 6) for v in d["logits"]])
P("probs :", [round(v, 8) for v in d["probs"]])

# ---------------------------------------------------------------- 12 冗余
sec("12 相关性与SVD")
for code in C.MODELS:
    for k, v in A["redundancy"][code].items():
        P(f"--- {code} {k} n={v['n_samples']} C={v['n_channels']} zero_var={v['zero_var_channels']}")
        P(f"  signed_med {v['corr_signed_median']:+.5f} abs_med {v['corr_abs_median']:.5f} "
          f"max_abs {v['corr_max_abs']:.5f} pair {v['corr_max_pair']}")
        P(f"  cum_energy {v['cum_energy']} dim90 {v['dim90']} dim95 {v['dim95']} dim99 {v['dim99']}")
        P("  sv:", [round(x, 3) for x in v["singular_values"]])

# ---------------------------------------------------------------- 13 梯度
sec("13 梯度")
G = A["gradients"]
for code in C.MODELS:
    for seed in C.SEEDS:
        tag = C.tag(code, seed)
        P(f"--- {tag}")
        for e in map(str, C.GRAD_EPOCHS):
            g = G[tag][e]
            P(f"  ep{e} loss {g['_loss']:.4f}")
            for name, v in g.items():
                if name.startswith("_") or name == "epoch":
                    continue
                P(f"    {name:<8s} |W| {v['w_norm']:.4f} |g| {v['g_norm']:.6f} rms {v['g_rms']:.6f} "
                  f"gmax {v['g_max_abs']:.6f} gzero {v['g_zero_ratio']:.4f} |g|/|W| {v['ratio']:.6f} "
                  f"dist_init {v['dist_init']:.4f}")

# ---------------------------------------------------------------- 14 平移
sec("14 平移")
for k, v in A["robustness"].items():
    sh = v["shifts"]
    line = " ".join(f"{d}{m}:{sh[f'{d}{m}']['acc']*100:.2f}" for d in ("左", "右", "上", "下") for m in (1, 2, 4))
    P(f"{k} base {v['base_acc']*100:.2f} mean12 {v['mean12']*100:.2f} | {line}")
    P(f"   by_mag {[round(x*100,2) for x in [v['by_mag']['1'], v['by_mag']['2'], v['by_mag']['4']]]} "
      f"by_dir {[(d, round(x*100,2)) for d, x in v['by_dir'].items()]}")
for k, v in A["robustness"].items():
    P(f"--- safe {k} safe_before {v['safe_mean_before']*100:.2f} safe_after {v['safe_mean_after']*100:.2f}")
    for kk, s in v["safe"].items():
        P(f"   {kk} n={s['n']} before {s['before_acc']*100:.2f} after {s['after_acc']*100:.2f} "
          f"delta {(s['delta']*100):+.2f}")

# ---------------------------------------------------------------- 15 错误
sec("15 混淆矩阵与错误样本")
for code in C.MODELS:
    e = A["errors"]["per_model"][code]
    P(f"--- {code} acc {e['test_acc']:.6f} correct {e['n_correct']}/{e['n_total']}")
    mat(e["confusion"], 0, "混淆矩阵(行=真值,列=预测):")
    P("  每类:", [(c["cls"], c["total"], c["correct"], c["errors"], round(c["acc"], 6)) for c in e["per_class"]])
    P("  高置信错误:")
    for t in e["top_confident_errors"]:
        P(f"   #{t['index']} true {t['true']} pred {t['pred']} conf {t['conf']:.6f} "
          f"probs {[round(v,6) for v in t['all_probs']]}")
P("--- L0 vs L3 交叉", json.dumps(A["errors"]["cross"], ensure_ascii=False))
for k, v in A["errors"]["cross_samples"].items():
    P(f"  {k}:")
    for s in v:
        P(f"   #{s['index']} true {s['true']} L0 {s['l0_pred']}({s['l0_conf']:.6f}) "
          f"L3 {s['l3_pred']}({s['l3_conf']:.6f})")

sec("16 一致性检查")
for c in CK:
    P(("PASS" if c["ok"] else "FAIL"), c["item"], c["actual"], c["theory"])
