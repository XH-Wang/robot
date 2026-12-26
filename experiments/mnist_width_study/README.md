# MNIST 三阶段系列实验（宽度消融 → CNN → LeNet）

> 位置：`robot/experiments/mnist_width_study/`
> 定位：用 MNIST 这个「可完全复现的小问题」把神经网络从底层算术一路推到现代 CNN 结构，
> 每一阶段都要求：**先手推公式 → 再写代码 → 再出对照数据**，结论只写有数据支撑的部分。
> 来源：本地独立仓库 `~/mnist_width_study`（main @ `b8485b0`），以子树合并方式并入本仓库，保留原始提交历史。

---

## 一、三阶段一览

| 阶段 | 目录 | 核心问题 | 实现方式 | 实验规模 | 主产物 |
|---|---|---|---|---|---|
| 一 | `phase1_width/` | 隐藏层宽度 → 准确率的收益曲线，边际收益何时消失 | **纯 NumPy**，两层 MLP，梯度手推 + 数值校验，无任何框架、无自动微分 | 9 档宽度（0/4/8/16/32/64/128/256/512）× 3 种子 = **27 次训练** | `out/report.html`（3.5 MB 自包含中文报告，14 图内嵌）+ `out/figs/` 14 张图 |
| 二 | `phase2_cnn/` | 卷积相对全连接到底赚在哪里：参数量效率、样本效率、平移敏感性 | 纯 NumPy `im2col` 手写单卷积层 CNN，与 MLP 基线同口径对比 | 13 模型（A0–A2 MLP 基线 + B/C/D 组 10 个）× 3 种子 = **39 次训练** | `out/metrics/`（aggregate / analysis / 逐 run CSV）+ `out/train.log` |
| 三 | `phase3_lenet/` | 单层 CNN → 双层 CNN → 加 MLP head → 现代 LeNet-5，每一步的结构收益 | **PyTorch 2.15（CPU）**，`nn.Sequential` 逐层描述，参数量与理论值自动核对 | 4 模型（L0/L1/L2/L3）× 3 种子 × 30 epoch = **12 次训练** | `report.md`（16 节数据报告）+ `configs/` + 全量 `analysis.json` |

三种子统一为 `42 / 123 / 2026`；数据划分自第一阶段起固定（`default_rng(20260101)` 前 50000 训练 / 后 10000 验证，官方测试集 10000），三阶段共用同一套索引。

---

## 二、三阶段的关键对照数据

### 第一阶段：宽度收益（纯 NumPy，测试集 10000，三种子均值）

| 代号 | 隐藏层宽度 | 参数量 | test_acc | std | 训练耗时(s) |
|---|---|---|---|---|---|
| E00 | 0（线性基线） | 7,850 | 0.9224 | 0.0010 | 1.21 |
| E01 | 4 | 3,190 | 0.8643 | 0.0074 | 1.34 |
| E02 | 8 | 6,370 | 0.9244 | 0.0025 | 1.40 |
| E03 | 16 | 12,730 | 0.9513 | 0.0003 | 1.44 |
| E04 | 32 | 25,450 | 0.9670 | 0.0009 | 1.48 |
| E05 | 64 | 50,890 | 0.9718 | 0.0004 | 1.79 |
| E06 | 128 | 101,770 | 0.9750 | 0.0011 | 2.44 |
| E07 | 256 | 203,530 | 0.9781 | 0.0007 | 3.68 |
| E08 | 512 | 407,050 | 0.9776 | 0.0006 | 6.19 |

数据事实：宽度 4 档（86.43%）低于 0 档线性基线（92.24%）；16→64 档每档增益 2.15 / 1.57 / 0.48 个百分点；64 档之后单档增益 ≤0.32 个百分点；256→512 档为 −0.05 个百分点。参数量从 3,190 增至 407,050（约 128 倍）时，准确率区间为 86.43%–97.81%。逐档曲线与 14 张图见 `phase1_width/out/report.html`。

### 第二阶段：CNN vs MLP（纯 NumPy im2col，测试集三种子均值）

| 代号 | 组 | 参数量 | MACs（单图） | test_acc | std | 训练耗时(s) |
|---|---|---|---|---|---|---|
| A0 | MLP 基线 | 25,450 | 25,408 | 0.9670 | 0.0009 | 1.5 |
| A1 | MLP 基线 | 101,770 | 101,632 | 0.9756 | 0.0012 | 2.5 |
| A2 | MLP 基线 | 203,530 | 203,264 | 0.9781 | 0.0007 | 3.7 |
| B1 | CNN | 31,410 | 59,584 | 0.9769 | 0.0022 | 78.5 |
| B2 | CNN | 62,810 | 119,168 | 0.9797 | 0.0011 | 97.4 |
| B3 | CNN | 125,610 | 238,336 | 0.9807 | 0.0008 | 127.3 |
| B4 | CNN | 251,210 | 476,672 | 0.9809 | 0.0010 | 209.0 |
| C1 | CNN | 7,890 | 36,064 | 0.9742 | 0.0016 | 123.6 |
| C2 | CNN | 15,770 | 72,128 | 0.9791 | 0.0005 | 185.6 |
| C3 | CNN | 31,530 | 144,256 | 0.9818 | 0.0012 | 302.0 |
| C4 | CNN | 63,050 | 288,512 | 0.9832 | 0.0007 | 558.2 |
| D1 | 极端对照 | 330 | 113,056 | 0.3606 | 0.0178 | 119.0 |
| D2 | 极端对照 | 650 | 226,112 | 0.3934 | 0.0204 | 175.0 |

数据事实：C3（31,530 参数 / 144,256 MACs）达 98.18%，参数量为其 3.2 倍的 A1（101,770 参数）为 97.56%；C4（63,050 参数）达 98.32%。同参数量级的 B1（31,410）为 97.69%。D1/D2 参数量仅 330/650、准确率 36%–39%，其配置定义见 `phase2_cnn/src/config.py` 的 `CNN_SPECS`，逐 run 明细见 `out/metrics/analysis.json`。纯 NumPy 实现下 CNN 训练耗时比同批 MLP 高 1–2 个数量级（im2col 无 GPU）。

### 第三阶段：结构演进（PyTorch，30 epoch，SGD lr=0.1 无 momentum）

| 模型 | 结构要点 | 参数量 | MACs（单图） | best test（三种子均值） |
|---|---|---|---|---|
| L0 | 3×3 conv(16) + ReLU + MaxPool + FC | 31,530 | 144,256 | 0.98123 |
| L1 | conv(16)→conv(32) + FC | 20,490 | 1,031,744 | 0.98790 |
| L2 | L1 + 64 维 MLP head | 105,866 | 1,117,056 | 0.98940 |
| L3 | 现代 LeNet-5（6→16→120 conv + 84 FC） | 61,706 | 416,520 | 0.98957 |

参数量与规格文档给定理论值逐项一致（`checks.json` 全 PASS）；L3 第三个 5×5 卷积（48,120 参数）与 `Linear(400,120)` 共用同一权重时最大绝对误差 8.58e−06、MACs 同为 48,000/图，是「卷积等价于权重受限的全连接」的可复算证据（第 9 节）。完整 16 节数据在 `phase3_lenet/report.md`。

---

## 三、目录说明

```text
mnist_width_study/
├── README.md                  # 本文件：三阶段索引与跨阶段数据
├── .gitignore                 # 统一忽略规则（数据、缓存）
├── phase1_width/              # 阶段一：纯 NumPy 宽度消融
│   ├── README.md              # 阶段一环境、目录、结论口径
│   ├── .gitignore             # 阶段一局部忽略（out/state、out/ckpt、data）
│   ├── src/                   # config / data / model / train / run_all / viz / analysis / report
│   └── out/
│       ├── figs/              # 14 张图（PNG）
│       ├── metrics/           # 逐实验 CSV + act.npz + aggregate.json（54 个文件）
│       └── report.html        # 自包含单文件报告
├── phase2_cnn/                # 阶段二：纯 NumPy im2col 单层 CNN 与 MLP 对比
│   ├── .gitignore
│   ├── src/                   # config / data28 / layers / grads / nets / train / run_all / analyze
│   └── out/
│       ├── metrics/           # aggregate.json、analysis.json、逐 run CSV/JSON（64 个文件）
│       └── train.log
└── phase3_lenet/              # 阶段三：PyTorch LeNet 与多层 CNN
    ├── README.md              # 四模型表、训练设置、目录树、运行命令
    ├── report.md              # 16 节数据报告（结构/12 次结果/逐轮/卷积核/梯度/平移/混淆矩阵…）
    ├── configs/               # models.json、train_config.json、layer_table.json
    ├── src/                   # config / data / models / train / summarize / analyze / digest
    └── out/
        ├── metrics/           # summary.csv、aggregate.json、analysis.json、checks.json、report_data.txt…
        ├── weights/           # 12 份初始权重（验证同种子同初始化）
        └── gradients/         # 60 份梯度探测 JSON + probe_indices.txt
```

> **路径提示**：各阶段自带的 `README.md` / `report.md` 写于并入前的独立仓库，其中路径形如 `~/mnist_width_study/src/...`。
> 在本仓库中对应为 `phase1_width/src/...`、`phase2_cnn/src/...`、`phase3_lenet/src/...`；产物同理把 `out/` 换成 `<阶段>/out/`。

---

## 四、如何复现

**数据**（三阶段共用，未入库）

```bash
cd experiments/mnist_width_study
mkdir -p data/MNIST/raw
# 从官方 mirrors 下载 4 个 idx 文件放入 data/MNIST/raw/
#   train-images-idx3-ubyte.gz  train-labels-idx1-ubyte.gz
#   t10k-images-idx3-ubyte.gz   t10k-labels-idx1-ubyte.gz
```

**阶段一（纯 NumPy，CPU 即可）**

```bash
cd phase1_width/src
python run_all.py      # 27 次训练 → out/metrics + out/figs
python analysis.py     # 汇总 report_data.json
python report.py       # 生成 out/report.html
```

**阶段二（纯 NumPy im2col）**

```bash
cd phase2_cnn/src
python run_all.py      # 39 次训练
python analyze.py      # 汇总 aggregate.json / analysis.json
```

**阶段三（PyTorch）**

```bash
cd phase3_lenet/src
python train.py        # 12 次训练，支持断点续跑（检测 out/ckpt/*_last.pt）
python summarize.py    # summary.csv / aggregate.json / checks.json
python analyze.py      # 十阶段采集 → analysis.json（约 47 s，峰值 RSS 1.6 GB）
python digest.py       # → out/metrics/report_data.txt
```

依赖：阶段一/二只需 `numpy` + `matplotlib`；阶段三需 `torch>=2.0`（实测 2.15.0 / Python 3.12 / Apple M1 CPU）。仓库根 `requirements.txt` 覆盖通用依赖。

---

## 五、产物与体积

| 入库 | 大小 | 说明 |
|---|---|---|
| `phase1_width/out/report.html` | 3.5 MB | 自包含报告，图片 base64 内嵌，可离线打开 |
| 三阶段 `out/metrics/` | ≈ 1.4 MB | 逐次训练 CSV / JSON，报告中所有数字的原始来源 |
| `phase3_lenet/out/weights/` | 2.6 MB | 12 份初始权重，用于验证「同种子同初始化」 |
| `phase3_lenet/out/gradients/` | 244 KB | 60 份梯度探测快照 |
| 未入库 | — | MNIST 原始数据（52 MB）、`out/ckpt/*.pt`（约 11 MB，可由同种子同代码复现）、`__pycache__` |

---

## 六、原始提交历史

并入前的独立仓库共 4 次提交（子树合并已保留）：

| 提交 | 内容 |
|---|---|
| `3836ebf` | 第一阶段：隐藏层宽度消融（纯 NumPy，27 次训练） |
| `cbcfcbf` | 第二阶段：极简 CNN 与 MLP 对比（纯 NumPy im2col，39 次训练） |
| `5f0cc6b` | 第三阶段：LeNet 与多层 CNN 对比（PyTorch，12 次训练 + 全量数据采集） |
| `b8485b0` | 第三阶段 `report.md` 补写提交记录 |

在 `robot` 仓库中查看合并提交 `merge(experiments): 并入 MNIST 三阶段学习实验` 即可追溯上述历史。
