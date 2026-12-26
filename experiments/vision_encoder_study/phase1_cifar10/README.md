# 第四阶段：CIFAR-10 极简 CNN 图像分类与视觉 Encoder 基线实验

本目录为 `~/vision_encoder_study/phase1_cifar10/`，独立项目；不修改 `~/mnist_width_study`，不上传云端，不推送 GitHub / Gitee。

本阶段只做：下载并校验 CIFAR-10 官方数据集、检查与展示数据、实现极简 CNN、在 RTX 2060 CUDA 上完成训练/验证/测试、采集逐层权重/特征图/梯度相关数据/计算数据、直接在聊天窗口输出完整中文报告。不做 ResNet/Transformer、不做模型优化、不做复杂数据增强。

## 运行环境

- Python：`~/miniconda3/envs/robot/bin/python`（3.11.18）
- PyTorch 2.14.1+cu126，torchvision 0.29.1+cu126，CUDA 12.6，cuDNN 91002
- GPU：NVIDIA GeForce RTX 2060，6144 MiB（5.617 GiB），驱动 620.73.04
- 严格要求 `cuda:0`，CUDA 不可用时报错停止，不静默切换 CPU

## 运行顺序

```bash
PY=~/miniconda3/envs/robot/bin/python
cd ~/vision_encoder_study/phase1_cifar10/src

$PY download.py                 # 下载/校验官方数据集，写 configs/download_info.json
$PY train.py --all              # 三独立种子各 30 轮，逐轮落盘；可 --seed 42 --resume
$PY evaluate.py                 # 测试集评估、混淆矩阵、Top-20 错误样本
$PY analyze.py                  # 种子42最佳CKPT：逐层特征、卷积核、可视化、推理性能
$PY make_report.py              # 由真实落盘数据生成 report.md
```

## 目录

```text
phase1_cifar10/
├── data/                   官方压缩包与解压文件、固定划分索引 split_indices.npz
├── src/
│   ├── config.py           路径、类别、超参与下载常量
│   ├── download.py         官方下载、MD5/SHA256 校验、torchvision 加载核验
│   ├── dataset.py          45000/5000 固定划分、确定性每轮顺序、DataLoader
│   ├── model.py            SimpleCNN、显式初始化、逐层参数与 MACs
│   ├── train.py            CUDA 训练、逐轮 CSV、best/last Checkpoint、断点续训
│   ├── evaluate.py         测试评估、混淆矩阵、逐类统计、Top-20 错误样本
│   ├── analyze.py          Encoder 逐层数据采集、卷积核矩阵、可视化、推理基准
│   └── make_report.py      真实数据汇总生成 report.md
├── configs/                环境、下载、划分、逐层表、各训练配置 JSON
├── out/
│   ├── checkpoints/        s{42,123,2026}_{best,last}.pt
│   ├── weights/            s{42,123,2026}_init.pt
│   ├── metrics/            逐轮 CSV、summary/eval/aggregate/analysis/feature_matrices JSON
│   ├── activations/        特征图与卷积核热力图 PNG
│   ├── errors/             高置信度错误样本原图 PNG
│   └── images/             train_random20.png
├── README.md
└── report.md               16 节完整中文数据报告
```

## 关键口径

- 划分：`np.random.default_rng(20261226).permutation(50000)` 前 45000 训练、后 5000 验证；官方 10000 测试集仅最终评估。
- 预处理：仅转 Float32 并除以 255 归一化到 0~1，无标准化、无数据增强。
- 初始化：卷积层 Kaiming Normal(mode=fan_out, relu, a=0)、偏置 0；输出层 Linear 使用 PyTorch 默认 `kaiming_uniform_(a=sqrt(5))`、偏置显式置 0。
- MACs：一次乘加计 1 MAC，不包括 ReLU、池化比较与偏置加法。
- 推理计时：CUDA 纯模型与端到端均使用 `torch.cuda.synchronize()` 同步；峰值显存用 `reset_peak_memory_stats()` + `max_memory_allocated()`。
