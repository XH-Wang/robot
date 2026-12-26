# Phase 3：LeNet 与多层 CNN 对比实验（PyTorch）

本目录是 `~/mnist_width_study` 三阶段 MNIST 系列实验的第三阶段，也是本阶段起改用 **PyTorch** 的第一份代码（前两阶段为纯 NumPy 手写）。

本阶段只做四件事：代码实现、实验执行、数据采集、客观数据整理。**不做结果分析、不解释性能差异、不评价模型优劣、不给结论与下一阶段建议。**

## 四个模型

| 代号 | 结构 | 参数量（实测 / 文档理论） |
|---|---|---|
| L0 | Conv(1→16,3×3,pad1) → ReLU → MaxPool2 → Flatten → Linear(3136→10) | 31,530 / 31,530 |
| L1 | L0 的 conv1 后再接 Conv(16→32,3×3,pad1) → ReLU → MaxPool2 → Flatten → Linear(1568→10) | 20,490 / 20,490 |
| L2 | L1 的 Flatten 后接 Linear(1568→64) → ReLU → Linear(64→10) | 105,866 / 105,866 |
| L3 | LeNet-5：Conv(1→6,5×5) → ReLU → Pool → Conv(6→16,5×5) → ReLU → Pool → Conv(16→120,5×5) → ReLU → Linear(120→84) → ReLU → Linear(84→10) | 61,706 / 61,706 |

L3 用 ReLU + MaxPool 的现代写法（原版 LeNet-5 用 tanh + 平均池化 + 缩放层），保留 6/16/120/84/10 的通道与维度序列。

## 训练设置

SGD（momentum=0、weight_decay=0）、CrossEntropyLoss（logits 直入）、lr=0.1、batch=128、epochs=30、种子 42/123/2026、device=cpu、`torch.set_num_threads(4)`。

训练/验证/测试划分：`np.random.default_rng(20260101).permutation(60000)` 取前 50000 为训练、后 10000 为验证，测试集为官方 10000 张；该划分与前两阶段完全同一套索引。每轮样本顺序由 `RandomState(seed*1000+epoch).permutation` 决定，同种子下四个模型的每轮顺序完全一致。

## 目录

```
phase3_lenet/
├── README.md                 本文件
├── report.md                 16 节数据报告（与聊天中交付内容一致）
├── configs/                  模型结构、超参、逐层结构表的 JSON 快照
│   ├── models.json           MODEL_SPECS / THEORY_PARAMS / HEAD_LAYERS
│   ├── train_config.json     批大小、学习率、轮数、种子、线程、探测设置
│   └── layer_table.json      逐层 shape / 参数量 / MACs / 感受野 / 有效步长
├── src/
│   ├── config.py             模型规格、超参、路径、理论参数量、Encoder/Head 划分
│   ├── data.py               idx 解析、固定划分索引、每轮确定性 perm、探测索引
│   ├── models.py             建模、He 初始化、逐层结构表、MACs、额外算子计数
│   ├── train.py              12 次训练、逐 epoch 落盘、断点续跑、梯度探测、best/final 评估
│   ├── summarize.py          summary.csv / aggregate.json / checks.json
│   ├── analyze.py            10 个采集阶段 + 梯度汇总 → analysis.json
│   └── digest.py             analysis.json + 训练结果 → out/metrics/report_data.txt
└── out/
    ├── metrics/              summary.csv、aggregate.json、runs.json、analysis.json、
    │                         checks.json、report_data.txt、{code}_s{seed}.csv 等
    ├── ckpt/                 {tag}_{last,final,best}.pt（last 含 model/opt/hist/best，可续跑）
    ├── weights/              {tag}_init.pt（初始化权重）
    ├── gradients/            {tag}_e{1,5,10,20,30}.json + probe_indices.txt
    ├── activations/          预留（当前数据集中在 analysis.json）
    ├── robustness/           预留（当前数据集中在 analysis.json）
    ├── errors/               预留（当前数据集中在 analysis.json）
    ├── train.log             360 行逐 epoch 日志
    └── analyze.log           采集日志
```

## 运行

```bash
PY=~/ml-lab/.venv/bin/python
cd ~/mnist_width_study/phase3_lenet/src

$PY train.py        # 12 次训练，约 40 分钟（CPU，4 线程）；已完成的 run 自动跳过/续跑
$PY summarize.py    # 生成 summary.csv / aggregate.json / checks.json
$PY analyze.py      # 数据采集，约 45–50 秒，峰值内存约 1.6 GB
$PY digest.py       # 生成 out/metrics/report_data.txt
```

`train.py` 检测到 `out/ckpt/{tag}_last.pt` 时会从记录的下一个 epoch 继续，不会重复训练已完成的 epoch。

## 数据来源

MNIST idx 文件放在 `~/mnist_width_study/data/`（与前两阶段共用），本目录不重复存放。
