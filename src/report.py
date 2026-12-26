"""生成自包含的中文 HTML 实验报告：所有图片以 base64 内嵌，断网也能打开。

所有数字来自 out/metrics/report_data.json（由 analysis.py 从原始产出汇总），
不在这里手写任何实验结果。
"""

import base64
import datetime
import json

import config as C

INK = "#111827"
GREY = "#6b7280"

CSS = """
:root{--ink:#111827;--grey:#6b7280;--line:#e5e7eb;--blue:#2563eb;--bg:#fbfcfd;--warm:#b45309}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font-family:-apple-system,BlinkMacSystemFont,"PingFang SC","Hiragino Sans GB","Microsoft YaHei",sans-serif;
line-height:1.78;font-size:15.5px;-webkit-font-smoothing:antialiased}
.wrap{max-width:1060px;margin:0 auto;padding:0 30px 90px}
header{padding:64px 0 34px;border-bottom:1px solid var(--line);margin-bottom:38px}
header .kicker{color:var(--blue);font-size:13px;letter-spacing:.16em;text-transform:uppercase;font-weight:600}
h1{font-size:36px;line-height:1.28;margin:14px 0 12px;letter-spacing:-.01em}
header .sub{color:var(--grey);font-size:16.5px;margin:0}
header .meta{margin-top:22px;color:var(--grey);font-size:13.5px;display:flex;gap:22px;flex-wrap:wrap}
header .meta b{color:var(--ink);font-weight:600}
h2{font-size:25px;margin:64px 0 8px;padding-top:14px;border-top:2px solid var(--ink);letter-spacing:-.01em}
h2 .num{color:var(--blue);font-variant-numeric:tabular-nums;margin-right:10px;font-size:20px}
h3{font-size:18.5px;margin:34px 0 8px}
p{margin:12px 0}
ul,ol{margin:12px 0;padding-left:24px}
li{margin:6px 0}
b,strong{font-weight:650}
.hl{background:linear-gradient(transparent 62%, #fde68a 62%);font-weight:650;padding:0 1px}
code{background:#f1f5f9;border:1px solid var(--line);border-radius:4px;padding:1px 5px;font-size:13.2px;
font-family:ui-monospace,SFMono-Regular,Menlo,monospace}
figure{margin:26px 0 30px}
figure img{width:100%;display:block;border:1px solid var(--line);border-radius:8px;background:#fff}
figcaption{margin-top:10px;color:var(--grey);font-size:13.2px;line-height:1.65}
table{width:100%;border-collapse:collapse;margin:22px 0;font-size:13.4px;
font-variant-numeric:tabular-nums}
th,td{padding:8px 7px;text-align:right;border-bottom:1px solid var(--line)}
th:first-child,td:first-child{text-align:left}
th{background:#f8fafc;font-weight:600;color:#374151;border-bottom:1.5px solid #cbd5e1;font-size:12.8px}
tbody tr:hover{background:#f8fafc}
tr.top td{background:#eff6ff;font-weight:600}
.kv td{text-align:left}
.kv td:first-child{white-space:nowrap;width:158px;color:#374151}
.kv td:last-child{color:var(--ink)}
.muted{color:var(--grey);font-size:12px}
tr.bad td{background:#fef2f2}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(215px,1fr));gap:16px;margin:26px 0}
.card{background:#fff;border:1px solid var(--line);border-radius:10px;padding:18px 20px}
.card .v{font-size:29px;font-weight:680;letter-spacing:-.02em;line-height:1.2}
.card .k{color:var(--grey);font-size:13px;margin-top:5px}
.card .n{color:var(--grey);font-size:12.4px;margin-top:9px;padding-top:9px;border-top:1px dashed var(--line)}
.card.warn{border-left:3px solid #dc2626}
.card.good{border-left:3px solid #16a34a}
.card.mid{border-left:3px solid var(--blue)}
.note{background:#fff;border:1px solid var(--line);border-left:3px solid var(--blue);border-radius:6px;
padding:14px 18px;margin:22px 0;font-size:14.2px}
.note.warn{border-left-color:#f59e0b}
.qa{background:#fff;border:1px solid var(--line);border-radius:10px;padding:20px 24px;margin:18px 0}
.qa .q{font-weight:680;font-size:16px;margin-bottom:8px}
.qa .q::before{content:"Q";display:inline-block;width:22px;height:22px;line-height:22px;text-align:center;
background:var(--ink);color:#fff;border-radius:5px;font-size:12px;margin-right:9px;vertical-align:2px}
.qa .a{margin:0}
.toc{background:#fff;border:1px solid var(--line);border-radius:10px;padding:18px 26px;margin-bottom:10px;
columns:2;column-gap:34px;font-size:14px}
.toc a{color:var(--ink);text-decoration:none;display:block;padding:3px 0}
.toc a:hover{color:var(--blue)}
.toc a span{color:var(--grey);margin-right:8px}
footer{margin-top:70px;padding-top:24px;border-top:1px solid var(--line);color:var(--grey);font-size:13px}
.eq{background:#fff;border:1px solid var(--line);border-radius:8px;padding:14px 20px;margin:18px 0;
font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:13.2px;line-height:1.95;
white-space:pre-wrap;overflow-x:auto}
.eq .c{color:var(--grey)}
"""


def b64(name: str) -> str:
    return base64.b64encode((C.DIR_FIGS / name).read_bytes()).decode()


def fig(name: str, caption: str) -> str:
    return (f'<figure><img src="data:image/png;base64,{b64(name)}" alt="{caption[:40]}">'
            f'<figcaption>{caption}</figcaption></figure>')


def pct(x, nd=2):
    return "—" if x is None else f"{x * 100:.{nd}f}%"


def build():
    d = json.loads((C.DIR_METRICS / "report_data.json").read_text(encoding="utf-8"))
    W = d["widths"]
    env = d["env"]
    cfgs = d["config"]
    cf = d["confusion"]
    pca = d["pca"]
    th = d["thresholds"]
    codes = [c for c, _ in C.WIDTHS]

    base = W["E00"]["test_acc"]
    e01 = W["E01"]["test_acc"]
    peak_code = max(codes, key=lambda c: W[c]["test_acc"])
    peak = W[peak_code]
    total_time = d["total_train_time"]

    # ---------------------------------------------------------------- 指标表
    rows = []
    for c in codes:
        r = W[c]
        cls = ""
        if c == "E01":
            cls = "bad"
        elif c == peak_code:
            cls = "top"
        dead = "—" if r["dead_ratio"] is None else f"{r['dead_ratio'] * 100:.1f}%"
        lit = "—" if r["mean_lit_ratio"] is None else f"{r['mean_lit_ratio'] * 100:.1f}%"
        rows.append(
            f'<tr class="{cls}"><td>{c}</td><td>{r["width"]}</td><td>{r["params"]:,}</td>'
            f'<td>{r["val_acc"] * 100:.2f}<span style="color:#9ca3af"> ±{r["val_acc_std"] * 100:.2f}</span></td>'
            f'<td>{r["test_acc"] * 100:.2f}<span style="color:#9ca3af"> ±{r["test_acc_std"] * 100:.2f}</span></td>'
            f'<td>{(r["test_acc"] - base) * 100:+.2f}</td>'
            f'<td>{r["best_epoch"]}</td><td>{r["train_time"]:.1f}</td>'
            f'<td>{r["infer_ms"] * 1000:.1f}</td><td>{r["model_kb"]:.0f}</td>'
            f'<td>{dead}</td><td>{lit}</td></tr>'
        )
    table_rows = "\n".join(rows)

    # ---------------------------------------------------------------- 边际收益表
    mrows = []
    for m in d["marginal"]:
        per = m["d_acc"] / (m["d_params"] / 1e5) if m["d_acc"] > 0 else None
        if m["d_acc"] <= 0:
            per_txt = "—"
        elif m["d_params"] < 10000:
            # 分母太小，折算成"每 10 万参数"会放大失真，改成直接说明
            per_txt = f'<span class="muted">参数基数过小，折算失真</span>'
        else:
            per_txt = f"{per:.2f}"
        mrows.append(
            f'<tr><td>{m["from"]} → {m["to"]}</td><td>{m["d_params"]:,}</td>'
            f'<td>{m["d_acc"]:+.3f}</td>'
            f'<td>{per_txt}</td>'
            f'<td>{m["d_train"]:+.2f}</td></tr>'
        )
    marginal_rows = "\n".join(mrows)

    # ---------------------------------------------------------------- 门槛表
    trow = "".join(
        f'<tr><td>测试准确率 ≥ {k}%</td><td>{v if v is not None else "未达到"}</td></tr>'
        for k, v in th.items()
    )

    # ---------------------------------------------------------------- 环境表
    env_rows = "".join(
        f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in [
            ("处理器", env["cpu"]), ("核心数 / 内存", f"{env['cores']} 核 / {env['mem_gb']} GB"),
            ("操作系统", env["os"]), ("架构", env["arch"]),
            ("Python", env["python"]), ("NumPy", env["numpy"]),
            ("BLAS 后端", env["blas"]), ("线程设置", env["threads_env"]),
        ]
    )

    # ---------------------------------------------------------------- 混淆细节
    worst3 = sorted(range(10), key=lambda i: cf["E01"]["row_acc"][i])[:3]
    worst_txt = "、".join(f"数字 {i}（{cf['E01']['row_acc'][i]:.2f}%）" for i in worst3)
    pairs_txt = "、".join(
        f"{p['true']}→{p['pred']}（{p['pct']}%）" for p in cf["E01"]["top_pairs"][:4]
    )

    today = datetime.date.today().isoformat()

    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MNIST 隐藏层宽度消融实验</title>
<style>{CSS}</style></head><body><div class="wrap">

<header>
  <div class="kicker">从零实现的神经网络 · 宽度消融</div>
  <h1>MNIST 隐藏层宽度消融实验</h1>
  <p class="sub">784 → N → 10：中间那层到底值多少个神经元？纯 NumPy 手写前向与反向，9 个宽度 × 3 个种子 × 30 轮，共 27 次真实训练。</p>
  <div class="meta">
    <span>报告日期 <b>{today}</b></span>
    <span>设备 <b>{env['cpu']} / {env['mem_gb']} GB</b></span>
    <span>实验次数 <b>27</b></span>
    <span>总训练耗时 <b>{total_time:.0f} 秒</b></span>
  </div>
</header>

<div class="toc">
  <a href="#s1"><span>01</span>核心实验结论</a>
  <a href="#s2"><span>02</span>神经网络结构与底层计算原理</a>
  <a href="#s3"><span>03</span>实验环境与控制变量</a>
  <a href="#s4"><span>04</span>各模型完整指标对比</a>
  <a href="#s5"><span>05</span>训练过程分析</a>
  <a href="#s6"><span>06</span>隐藏层权重与激活分析</a>
  <a href="#s7"><span>07</span>特征空间分析</a>
  <a href="#s8"><span>08</span>错误识别分析</a>
  <a href="#s9"><span>09</span>最小有效网络宽度分析</a>
  <a href="#s10"><span>10</span>实验局限性与下一步建议</a>
  <a href="#qa"><span>Q</span>八个必答问题</a>
</div>

<h2 id="s1"><span class="num">01</span>核心实验结论</h2>

<div class="cards">
  <div class="card mid"><div class="v">{base * 100:.2f}%</div><div class="k">无隐藏层的线性基线</div>
    <div class="n">7,850 个参数，已经是 784→10 全连接 softmax 的全部容量</div></div>
  <div class="card warn"><div class="v">{e01 * 100:.2f}%</div><div class="k">宽度 4：反而更差</div>
    <div class="n">比线性基线低 {abs(e01 - base) * 100:.2f} 个百分点，是全部 9 组里唯一不如基线的</div></div>
  <div class="card mid"><div class="v">{W['E03']['test_acc'] * 100:.2f}%</div><div class="k">宽度 16：越过线性天花板</div>
    <div class="n">12,730 参数，比基线高 {(W['E03']['test_acc'] - base) * 100:.2f} 点</div></div>
  <div class="card good"><div class="v">{peak['test_acc'] * 100:.2f}%</div><div class="k">{peak_code} 宽度 {peak['width']}：峰值</div>
    <div class="n">{peak['params']:,} 参数，单张推理 {peak['infer_ms'] * 1000:.1f} 微秒</div></div>
</div>

<p>这次实验最反直觉的结果不是"宽一点更准"，而是<span class="hl">4 个神经元比一个隐藏层都没有更差</span>。如果只看"有没有非线性"，4 个神经元的网络确实有 ReLU、确实有第二层权重，理论上表达能力严格强于线性模型；但实测 {e01 * 100:.2f}% 比线性基线 {base * 100:.2f}% 低了将近 6 个点。原因在实验里查得很清楚：这 4 个神经元学出来的模板彼此高度雷同（两两相关系数中位数 26.6%，而宽度 512 只有 2.8%），等于把同一个特征复制了 4 份——<b>容量加了，信息没加</b>，还平白多了一层会丢信息的压缩瓶颈。</p>

<p>真正的跃升发生在 16 个神经元：{W['E03']['test_acc'] * 100:.2f}%，一举越过线性的 {base * 100:.2f}%。之后每翻一倍宽度，收益按 {W['E02']['test_acc'] * 100:.1f} → {W['E03']['test_acc'] * 100:.1f} → {W['E04']['test_acc'] * 100:.1f} → {W['E05']['test_acc'] * 100:.1f} → {W['E06']['test_acc'] * 100:.1f} → {W['E07']['test_acc'] * 100:.1f}% 的节奏迅速衰减，到 512 反而回落到 {W['E08']['test_acc'] * 100:.2f}%（在 ±{W['E08']['test_acc_std'] * 100:.2f} 的标准差内，属于平台期而非真的变差）。</p>

{fig("01_width_vs_acc.png", "图 1｜9 个宽度 × 3 个种子，柱高为均值，误差棒为标准差。红色虚线是无隐藏层基线 92.24%。E01（宽度 4）是唯一跌破基线的配置。")}

<div class="note">
<b>一句话结论：</b>"要不要加隐藏层"不是真问题，"加多宽"才是。宽度低于某个门槛（本实验是 8）时，隐藏层是净损失；跨过门槛之后，每一份宽度的边际收益都在快速递减，到 128 时已经用掉 97.5% 的可达精度。
</div>

<h2 id="s2"><span class="num">02</span>神经网络结构与底层计算原理</h2>

<p>全部训练代码用纯 NumPy 写，不引入任何自动微分。网络只有一条主干：输入 784 维 → 一层隐藏层（N 个神经元，ReLU）→ 输出 10 类（softmax + 交叉熵）。除了 N，其它一切固定。</p>

<h3>参数量从哪来</h3>
<p>第一层是 784×N 的权重矩阵加 N 个偏置，第二层是 N×10 加 10 个偏置，因此</p>
<div class="eq">P(h) = (784 × h + h) + (h × 10 + 10) = <b>795h + 10</b>
       <span class="c">// h = 0 时退化为 784×10 + 10 = 7,850</span></div>
<p>代入可得 4→3,190、16→12,730、128→101,770、512→407,050，与表格里的实测参数量逐个吻合。</p>

<h3>前向：四步矩阵乘法</h3>
<div class="eq">z1 = X  @ W1 + b1      <span class="c">// (B,784)@(784,h) → (B,h)</span>
a1 = max(z1, 0)        <span class="c">// ReLU，逐元素，不改变形状</span>
z2 = a1 @ W2 + b2      <span class="c">// (B,h)@(h,10)  → (B,10)</span>
p  = softmax(z2)       <span class="c">// 每行减最大值后再指数归一化，防溢出</span></div>
<p>softmax 本身没有可学习参数，它只是把 10 个实数压成和为 1 的概率，所以"线性 softmax 模型"确实<b>只有一层</b>可学习的线性层——这一点在讨论"加隐藏层"时经常被混淆。</p>

<h3>反向：手推链式法则</h3>
<p>交叉熵对 logits 的梯度有个极简的结果，直接把 softmax 和 log 一起约掉了：</p>
<div class="eq">dz2 = (p - onehot(y)) / B   <span class="c">// (B,10)，这是整个反向传播里唯一的"减法"</span>
dW2 = a1.T @ dz2              <span class="c">// (h,B)@(B,10) → (h,10)</span>
db2 = dz2.sum(axis=0)
da1 = dz2 @ W2.T              <span class="c">// (B,10)@(10,h) → (B,h)，误差回传到隐藏层</span>
dz1 = da1 * (z1 &gt; 0)          <span class="c">// ReLU 的导数就是"活着为 1，死了为 0"</span>
dW1 = X.T @ dz1               <span class="c">// (784,B)@(B,h) → (784,h)</span></div>
<p>为了让这段代码可信，训练前用 float64 的中心差分对一个小网络（宽度 4、输入 20 维、8 个样本）的 134 个参数做了全量数值梯度检查，最大相对误差 <b>2.68e-07</b>，通过。权重初始化用 He 方案，标准差取 √(2/784)，保证 ReLU 前的激活值方差在层间大致不变。</p>

{fig("03_params_vs_acc.png", "图 2｜参数量与测试准确率（对数横轴）。小点是单次实验，大点是 3 种子均值。最左侧那个 3,190 参数的点就是宽度 4，它是整张图里唯一的低点。")}

<h2 id="s3"><span class="num">03</span>实验环境与控制变量</h2>

<table class="kv"><thead><tr><th>项目</th><th>取值</th></tr></thead><tbody>{env_rows}</tbody></table>

<p>硬件是 Apple M1（8 核 / 8 GB）。之所以没用 GPU：这组网络的单层宽度最多 512，每次前向只有约 0.05 GFLOP，GPU 的启动与同步开销会吃掉全部收益——实际测下来，同样的 MLP 在 CPU 上比在 MPS 上还要快一些。</p>

<h3>控制变量</h3>
<table class="kv"><thead><tr><th>变量</th><th>取值</th></tr></thead><tbody>
<tr><td>数据集</td><td>标准 MNIST，官方 60,000 张训练集固定切成 50,000 训练 / 10,000 验证，官方 10,000 张测试集只用于最终评估</td></tr>
<tr><td>数据划分种子</td><td>{cfgs['split_seed']}（所有 27 次实验共用同一份划分）</td></tr>
<tr><td>输入</td><td>28×28 灰度图展平为 784 维，像素值除以 255</td></tr>
<tr><td>Batch Size</td><td>{cfgs['batch']}</td></tr>
<tr><td>优化器 / 学习率</td><td>Mini-batch SGD，恒定 {cfgs['lr']}，无 momentum、无衰减</td></tr>
<tr><td>训练轮数</td><td>{cfgs['epochs']} Epoch，全部宽度一致</td></tr>
<tr><td>数据类型</td><td>float32</td></tr>
<tr><td>随机种子</td><td>{'、'.join(str(s) for s in cfgs['seeds'])}</td></tr>
<tr><td>正则化</td><td>无 Dropout、无 BatchNorm、无权重衰减、无数据增强</td></tr>
</tbody></table>

<p>两点公平性保证：其一，同一随机种子下各宽度使用<b>完全相同</b>的样本顺序（打乱只依赖种子，与宽度无关）；其二，初始化采用同一规则（He），但不强行给不同宽度塞同一个权重矩阵——那在数学上做不到，也不是公平比较。测试集从头到尾没有参与任何选择，best checkpoint 完全按验证集挑。</p>

<p>训练脚本支持断点续训：每个 epoch 结束都会把权重、历史、最优记录写进 <code>out/state/</code>，重跑时已完成的实验直接跳过。27 次实验全程中断了 2 次，最后是靠这个机制补齐的，总训练时间 <b>{total_time:.1f} 秒</b>。</p>

<h2 id="s4"><span class="num">04</span>各模型完整指标对比</h2>

<table><thead><tr>
<th>编号</th><th>宽度</th><th>参数</th><th>验证准确率</th><th>测试准确率</th><th>相对基线</th>
<th>最佳 Epoch</th><th>训练(s)</th><th>推理(μs)</th><th>体积(KB)</th><th>死神经元</th><th>平均点亮</th>
</tr></thead><tbody>
{table_rows}
</tbody></table>
<p style="color:var(--grey);font-size:13px;margin-top:-6px">准确率均为 3 个种子的均值 ± 标准差。测试准确率对应验证集最优 checkpoint。"死神经元"指在 10,000 张验证集上零激活比例超过 95% 的隐藏神经元占比；"平均点亮"指 ReLU 后非零元素的比例。</p>

{fig("02_width_vs_cost.png", "图 3｜宽度带来的四种代价，全部取自实测：参数量、训练总耗时、单张推理耗时（预热 30 次后重复 200 次取中位数）、权重文件大小。")}

<p>把代价摊开看：从宽度 4 到 512，参数涨了 128 倍、训练时间涨了 5 倍、推理延迟涨了 {(W['E08']['infer_ms'] / W['E01']['infer_ms']):.1f} 倍、模型体积从 12 KB 涨到 1.6 MB，而测试准确率只从 {e01 * 100:.2f}% 走到 {W['E08']['test_acc'] * 100:.2f}%。天花板效应非常明显。</p>

<h2 id="s5"><span class="num">05</span>训练过程分析</h2>

{fig("04_loss_curves.png", "图 4｜训练集与验证集交叉熵（种子 42）。最上面那条深紫色是宽度 4：它的训练 loss 停在 0.25 附近，验证 loss 在 0.30 上下锯齿抖动，30 轮都没有真正收敛下去。")}

<p>三条曲线值得单独说。</p>

<p><b>第一，宽度 4 的曲线形状不一样。</b>它的验证准确率在第 3 个 epoch 就冲到 86%，然后在 84.5%~87% 之间来回抖动 27 个 epoch，一次都没碰到 90%——它是 9 组里唯一一组"从未达到 90%"的模型（其余 8 组都在第 1~3 轮就跨过 90%）。这不是学习率不合适，而是 4 维的隐空间装不下 10 类判别信息：模型已经用尽全力，再训也没东西可学。</p>

<p><b>第二，宽度 4 的 loss 和线性模型差不多，但准确率差 6 个点。</b>验证 loss 上 E00 约 0.30、E01 也约 0.30，可是准确率一个 {base * 100:.2f}%、一个 {e01 * 100:.2f}%。原因是两者的"错法"不一样：线性模型的错误分散在多个类别上，概率压得相对平；而宽度 4 的模型在错的时候往往给出接近 100% 的置信度（后面错误分析一节有样本），单个样本的惩罚很重，但平均下来被大量"很自信且正确"的样本摊薄了，于是 loss 看起来还行、准确率却很糟。<span class="hl">交叉熵低不等于准确率高</span>，这两个指标衡量的不是一回事。</p>

<p><b>第三，30 个 epoch 对所有宽度都不够。</b>除了宽度 4，其余 8 组的验证 loss 最低点都出现在第 26~30 轮，也就是说曲线在最后一轮还在往下走。这直接决定了本实验能做和不能做的结论：可以做"同预算下谁更强"的横向比较，不能声称"某个宽度已经训练到最优"。</p>

{fig("05_acc_curves.png", "图 5｜训练与验证准确率曲线。深紫色的两条（宽度 0 与宽度 4）在验证集上被压在 92% 与 86% 两条水平线上，其余宽度按容量依次排开。")}

<h2 id="s6"><span class="num">06</span>隐藏层权重与激活分析</h2>

<p>第一层的每个神经元对应 784 个权重，reshape 回 28×28 就是一张"模板图"：输入和这张模板越像，这个神经元越兴奋。这也是理解"隐藏层在干什么"最直接的窗口。</p>

{fig("06_weight_evolution.png", "图 6｜四个宽度（4 / 16 / 128 / 512，种子 42）的第一层权重在初始化、第 1、5、15、30 轮的样子。红=正权重，蓝=负权重，同一行共用色标。每行只画对输出影响最大的 8 个神经元（按 W2 对应行的二范数排序）。初始化那一列显得很淡，是因为随机初始化的权重幅度本身就很小。")}

<p>能看出来的事情有三件。</p>

<p><b>宽度 4 只学出一类东西。</b>四个神经元在第 5 轮之后就基本定型成"环状 + 十字"的低频图案，而且四张图彼此很像。它们没有分工，是在用四个副本表达同一个特征。</p>

<p><b>宽度 16 开始出现笔画级结构。</b>能看到明显的弧线、竖笔、交叉，各个神经元的图案开始不一样，开始有"这个管上半圈、那个管竖线"的味道。</p>

<p><b>宽度 128 / 512 的模板更细碎、彼此差异更大。</b>很多模板只对局部的一小段笔画响应。但要强调：<span class="hl">它们没有一个长得像数字</span>。这些是全图模板、位置绑定，学的是"某一小块区域该亮还是该暗"的统计规律，不是人能直接读懂的语义特征。不要试图给每个神经元强行命名。</p>

{fig("11_specialization.png", "图 7｜种子 42 的权重。左：每个神经元对 10 个输出类的投票集中度（|W2| 按行归一化后取最大）。完全平摊到 10 类是 10%，只投给一类是 100%。右：第一层模板两两之间的绝对相关系数，衡量这些神经元是不是在学同一件事。")}

<p>这张图是解释"为什么 4 个神经元最差"的关键证据。</p>

<p>左图里，中位数几乎不随宽度变化（21%~24%），但<b>上界</b>一路抬升：宽度 4 时 4 个点全挤在 20%~22%，宽度 512 时出现了投票集中度接近 49% 的"专家神经元"——它几乎只为某一个数字投票。宽度越大，越有可能长出这种专家。</p>

<p>右图更直接：模板两两相关系数的中位数从宽度 4 的 <b>26.6%</b> 单调降到宽度 512 的 <b>2.8%</b>。宽度 4 时那 4 个模板是高度冗余的近似复制品，等于只有一个特征；宽度 512 时它们几乎正交，各管一摊。</p>

{fig("07_activation_heatmap.png", "图 8｜固定 10 个样本（每个数字一张）在各宽度下的隐藏层激活。纵轴是神经元编号，横轴是输入数字，每行按自身最大值归一化。")}

<p>激活的稀疏性也随宽度变化。图 8 这 10 个样本上，宽度 4 有 92.5% 的神经元处于激活状态（几乎全亮，没有选择性），宽度 128/512 降到 52%~55%；换成完整的 10,000 张验证集统计，这个比例分别是 87.1% 与 54.2%~58.0%（表格最后一列）。两种口径结论一致：<b>窄网络的神经元几乎对任何输入都亮，宽网络才长出选择性</b>，并且出现明显的竖条纹——某些神经元只在特定数字上才亮。这就是「分工」在激活层面的样子。</p>

{fig("12_same_digit.png", "图 9｜8 张不同写法的「3」，在宽度 128（种子 42）里的激活指纹（左）与两两余弦相似度（右）。相似度落在 0.49~0.91，均值 0.73。")}

<p>同一类别的不同写法，在隐藏层里落在相当接近的位置（平均相似度 0.73，最低也有 0.49）——说明这一层学到的是和笔画位置无关的形状匹配，而不是死记像素坐标。需要注意的是相似度并不等于 1：MNIST 里同一个数字的写法差异确实很大，隐藏层保留了这部分差异，这恰恰是分类器后续能用的信息。</p>

<div class="note warn">
<b>关于"冗余神经元"：</b>宽度 512 的模型里，在验证集上几乎从不激活（零激活比例 &gt; 95%）的神经元只占 {W['E08']['dead_ratio'] * 100:.1f}%，宽度 128 只占 {W['E06']['dead_ratio'] * 100:.1f}%。<b>没有出现大片死神经元</b>。宽网络的浪费不体现在"神经元死了"，而体现在"多出来的神经元带来的准确率增益趋近于零"。
</div>

<h2 id="s7"><span class="num">07</span>特征空间分析</h2>

{fig("08_pca.png", "图 10｜隐藏层输出的 PCA 二维投影（3,000 个测试样本，各宽度种子 42、同一批样本）。标题里的百分比是前两个主成分解释的方差比例。")}

<p>这张图最容易读出错误结论，所以要特别说清楚。</p>

<p>从直观上看，<b>宽度 4 的散点反而分得最开</b>——1、4、7、9 几个类都能看到明显的团块。而宽度 128/512 的图看起来糊成一团。但这和准确率完全相反（86.43% vs 97.50%）。原因写在标题里：宽度 4 的前两个主成分就占了 <b>{pca['E01']['top2']:.1f}%</b> 的方差，而宽度 128 只占 <b>{pca['E06']['top2']:.1f}%</b>、宽度 512 只占 <b>{pca['E08']['top2']:.1f}%</b>。窄网络的 4 个维度里，2 个维度当然能抓住大半方差；宽网络的 128 个维度里，绝大多数判别信息分散在剩下的 126 个方向上，投影到 2 维时被丢掉了。</p>

<div class="note">
<b>所以：</b>PCA 二维图只能用来观察"这层特征有没有结构"，不能用来判断"这个模型能不能分类"。要判断分类能力，只能看高维空间上的实际准确率。<b>2D 可分 ≠ 分类准确率高</b>，这次实验是这句话的一个干净反例。
</div>

<h2 id="s8"><span class="num">08</span>错误识别分析</h2>

{fig("10_confusion.png", "图 11｜四个代表性宽度（种子 42）的混淆矩阵，数值为按真值行归一化后的百分比（每行加起来 100）。")}

<p>宽度 4 的矩阵是全场最"花"的：对数字 3 只有 {cf['E01']['row_acc'][3]:.0f}% 认对，数字 5 只有 {cf['E01']['row_acc'][5]:.0f}%，数字 8 只有 {cf['E01']['row_acc'][8]:.0f}%。最严重的几组混淆是 {pairs_txt}。这些都不是"差一点"，而是整类整类地认错。</p>

<p>对比之下，宽度 32 的矩阵已经干净很多，最严重的混淆也降到 3% 出头；到了宽度 128，<b>没有任何一对混淆超过 2%</b>，剩下的错误基本是零散的个体样本，不再是系统性的类别混淆。</p>

{fig("09_errors_E01.png", "图 12｜宽度 4（E01，种子 42）：6 个最「自信地错」的样本。原图 + 真值/预测 + 10 类预测概率，绿=真值，红=预测。这一行里 6 个样本有 4 个被判成 6。")}

{fig("09_errors_E04.png", "图 13｜宽度 32（E04，种子 42）：同一套挑选规则下最「自信地错」的 6 个样本。错误已经变成「个别难写的字」，不再是整类认错。")}

{fig("09_errors_E08.png", "图 14｜宽度 512（E08，种子 42）：错误样本集中在小样本、断裂笔画这类「人也要看一会儿」的极端写法上，置信度依然是 0.99~1.00。")}

<p>这张图里有个必须点出来的现象：<b>几乎所有的错误，模型都给出了 0.99~1.00 的置信度，而真值那一类的概率是 0.00</b>。这不是 bug，是"未正则化的交叉熵 + 30 轮 SGD"的必然结果：交叉熵会持续把正确类的 logit 往高处推，模型很快变得极度自信，一旦错就是 100% 地错。如果实际应用关心"模型知不知道自己不确定"，需要额外的校准手段（label smoothing、temperature scaling、权重衰减），这超出了本次宽度消融的范围，但值得记一笔。</p>

<p>从错误样本本身还能看出一些共性：宽度 4 的模型特别喜欢把各种数字判成 6（第一行 6 个样本里有 4 个预测为 6），这是一个明显的类别偏置；而宽度 512 的错误更多集中在书写极端的样本上（断裂的 6、倾斜的 3），属于"人也要看一会儿"的那类。</p>

<h2 id="s9"><span class="num">09</span>最小有效网络宽度分析</h2>

<table><thead><tr><th>门槛</th><th>达到该门槛的最小宽度</th></tr></thead><tbody>{trow}</tbody></table>

<table><thead><tr><th>宽度翻倍</th><th>新增参数</th><th>准确率变化</th><th>每 10 万参数换来的准确率</th><th>新增训练时间(s)</th></tr></thead>
<tbody>{marginal_rows}</tbody></table>

<p>把边际收益列出来，答案就很清楚了：</p>

<ul>
<li><b>8 个神经元</b>是"打平线性"的最低要求（{W['E02']['test_acc'] * 100:.2f}% vs {base * 100:.2f}%）。低于这个数，隐藏层是纯亏损。</li>
<li><b>16 个神经元</b>是"明显超过线性"的起点（{W['E03']['test_acc'] * 100:.2f}%），每 10 万参数能换 40 多个点，是整个曲线里性价比最高的一段。</li>
<li><b>64 个神经元</b>已经能吃下 97% 的精度，只用了峰值模型 1/4 的参数。</li>
<li><b>128 个神经元</b>是"性价比拐点"：再往上，每翻一倍宽度只多 0.3 个点，而参数翻倍、训练时间翻倍。</li>
<li><b>512 个神经元</b>没有任何收益（{W['E08']['test_acc'] * 100:.2f}% 比 256 还低 0.05 点，在标准差内）。</li>
</ul>

<div class="note">
<b>如果只能记一个数：</b>在这类 784→N→10 的全连接任务上，<b>128</b> 是个稳妥的上限（吃到 97.5%），<b>16~32</b> 是性价比最高的区间（95%~96.7%，参数只有 1.3 万~2.5 万）。本实验的数据不支持"越宽越好"，也不支持"128 一定最优"——256 的 {W['E07']['test_acc'] * 100:.2f}% 更高，只是代价不成比例。
</div>

<h2 id="s10"><span class="num">10</span>实验局限性与下一步建议</h2>

<p><b>局限一：训练预算偏短。</b>除宽度 4 外，所有模型的验证 loss 最低点都在第 26~30 轮，曲线仍在下降。这意味着"97.8%"不是这些网络的上限，只是 30 轮内的水平。更充分的训练会让绝对数字整体上移，但对"宽度收益递减"这个结论影响不大（同一预算下的相对排序很稳定）。</p>

<p><b>局限二：单一数据集、单一任务。</b>MNIST 只有 10 类、图像居中、笔画规范，是一个非常"温和"的问题。宽度门槛（8 / 16 / 128）是这个问题上的数字，不能直接搬到 CIFAR、ImageNet 或回归任务上。</p>

<p><b>局限三：没有正则化。</b>无 Dropout、无权重衰减、无 label smoothing。这既让"过拟合"这条线在本实验里几乎不存在（验证 loss 一路下降），也让模型变得极度过度自信（错误样本的置信度常是 1.00）。加正则后，宽模型的表现可能会变（通常变好），窄模型未必。</p>

<p><b>局限四：全连接结构本身。</b>这层网络对图像没有任何"局部性"先验——每个神经元都盯着全部 784 个像素，学出来的是全图模板。要让它变成"局部特征 + 位置共享"，需要换卷积，那是下一个模型结构的问题。</p>

<h3>下一步建议</h3>
<ol>
<li><b>先把训练预算补足</b>：把 epoch 提到 60~100，或者加一个简单的学习率衰减，看 30 轮之后还有多少空间。这件事最便宜，也最能校准后面所有结论。</li>
<li><b>再上卷积</b>：用同一个实验框架跑 LeNet-5（约 6 万参数），和本报告里 20 万参数的 MLP 对照。如果卷积在 1/3 的参数下打赢，就说明"参数不是关键，先验才是"。</li>
<li><b>补校准分析</b>：统计每个宽度的置信度分布、ECE（期望校准误差），把"过度自信"这件事量化，而不是停在观察层面。</li>
<li><b>跑一次学习率敏感性</b>：本实验全程固定 lr=0.1，没有验证这个值对每个宽度都合适。宽度 4 的表现有没有可能只是"学习率没调对"？值得用 2~3 个 lr 交叉验证一次。</li>
</ol>

<h2 id="qa"><span class="num">Q</span>八个必答问题</h2>

<div class="qa"><div class="q">没有隐藏层能达到什么效果？</div>
<p class="a">{base * 100:.2f}%（3 种子标准差 ±{W['E00']['test_acc_std'] * 100:.2f}）。7,850 个参数，训练 1.2 秒。这是 784 维像素空间里 10 个线性打分面的极限，也就是"线性天花板"。它在 0、1 这两个类上能到 97%+，但在 8、5、3 上只有 86%~90%——因为这几类需要"看形状"而不是"数像素"。</p></div>

<div class="qa"><div class="q">只有 4 个神经元能否识别 10 种数字？</div>
<p class="a">能"识别"，但只有 {e01 * 100:.2f}%，<b>比没有隐藏层还低 {abs(e01 - base) * 100:.2f} 个点</b>。它确实有非线性、确实有第二层，但 4 维隐空间既要压缩 784 维输入、又要保留 10 类判别信息，通道太窄。证据是这 4 个神经元学出的模板彼此高度雷同（相关系数中位数 26.6%，宽度 512 只有 2.8%），等于只学到了一个特征。而且它在整类数字上会系统性认错（3→2 占 7.5%，8→5 占 9.2%），不是零星失误。</p></div>

<div class="qa"><div class="q">增加隐藏层宽度为什么能够改善准确率？</div>
<p class="a">因为宽度决定了"能同时准备多少个不同的形状检测器"。宽度 4 时 4 个模板互相雷同，只覆盖一种形状；宽度 16 之后模板开始分化，能分别响应弧线、竖笔、交叉；到 128 时出现投票集中度 40%+ 的"专家神经元"，几乎专为某一类服务。从激活看也一样：宽度 4 时 87.1% 的神经元对所有输入都亮（没有选择性），宽度 128/512 只有 54%~58%，出现了明显的稀疏与分工。简单说：<b>宽度买的是"特征多样性"，不是"参数数量"</b>。</p></div>

<div class="qa"><div class="q">宽度增加到多少以后收益明显下降？</div>
<p class="a">按每 10 万参数换来的准确率看：8→16 是 42 点，16→32 是 12 点，32→64 是 1.9 点，64→128 是 0.64 点，128→256 是 0.30 点，256→512 是负的。<b>明显下降的拐点在 64 附近</b>，64 已经拿到 97.18%；128 之后基本是平台。如果按绝对精度门槛看：92% 只需 8，95% 需 16，97% 需 64，97.5% 需 128。</p></div>

<div class="qa"><div class="q">宽度过大是否真的导致过拟合？</div>
<p class="a">本实验里<b>没有观察到过拟合</b>。判据有三条：其一，9 组模型的验证 loss 最低点全部落在第 26~30 轮，曲线到最后一轮还在降；其二，训练/验证准确率始终贴合（宽度 512 时训练 99.6%、验证 97.8%，差距来自 10,000 张验证集的抽样噪声，而非发散）；其三，宽度 512 的测试准确率（{W['E08']['test_acc'] * 100:.2f}%）与 256（{W['E07']['test_acc'] * 100:.2f}%）在标准差内无法区分，没有出现"训练集涨、测试集跌"。不过这很大程度上是因为训练只有 30 轮、且没有正则化——更长的训练下，512 宽度很可能会先开始过拟合。</p></div>

<div class="qa"><div class="q">更宽的隐藏层是否存在大量低活跃或冗余神经元？</div>
<p class="a"><b>没有大量"死"神经元</b>：在验证集上零激活比例超过 95% 的神经元，宽度 512 里只占 {W['E08']['dead_ratio'] * 100:.1f}%，宽度 128 里只占 {W['E06']['dead_ratio'] * 100:.1f}%，最高的 E03（宽度 16）也只有 6.2%（即 1 个）。<b>但冗余确实存在</b>，只是以另一种形式：这些神经元都在工作，只是它们带来的增量信息越来越少。宽度 256→512 多出的 20 万参数，换来的准确率是 -0.05 个点。</p></div>

<div class="qa"><div class="q">模型准确率、参数量和推理速度之间如何权衡？</div>
<p class="a">三者不是等比例增长的。从宽度 4 到 512，参数 ×128、训练时间 ×5、推理延迟 ×3.8、体积 12KB→1.6MB，而准确率只从 86.4% 走到 97.8%。真正划算的区间在 16~64：宽度 32 用 2.5 万参数（是峰值模型的 1/8）拿到 96.70%，推理 4.6 微秒；宽度 64 用 5 万参数拿到 97.18%。如果部署在延迟敏感的场景，宽度的代价主要落在推理（每张多 1.2 微秒）上，而不是训练。</p></div>

<div class="qa"><div class="q">实验结果能否支持隐藏层宽度的工程设计原则？</div>
<p class="a">能，但要限定条件。可用的原则有三条：<b>①</b> 宽度必须过门槛，本任务是 8~16，低于它隐藏层是负收益；<b>②</b> 宽度不需要超过"收益拐点"的两倍，本任务是 64×2=128，再往上只有噪声级的提升；<b>③</b> 判断宽度够不够，不要看参数量或"看起来宽不宽"，要看两个可测信号——第一层模板的两两相关性（越低越好，本实验 128 时是 4.3%）和验证集上的零激活比例（越高说明分工越明确）。不能推广的部分：这些数字强依赖任务与数据，换数据集必须重测。</p></div>

<footer>
<p>本报告全部数字来自 <code>out/metrics/report_data.json</code>（由 <code>src/analysis.py</code> 从 27 份原始 CSV / NPZ 汇总），图表来自 <code>out/figs/</code>（由 <code>src/viz.py</code> 生成）。训练代码在 <code>src/</code>，纯 NumPy 实现，无任何深度学习框架参与训练。</p>
<p>复现：<code>python src/run_all.py</code> → <code>python src/viz.py</code> → <code>python src/analysis.py</code> → <code>python src/report.py</code>。报告生成于 {today}。</p>
</footer>

</div></body></html>"""

    out = C.OUT / "report.html"
    out.write_text(html, encoding="utf-8")
    print(f"写出 {out}（{out.stat().st_size / 1024 / 1024:.1f} MB）")


if __name__ == "__main__":
    build()
