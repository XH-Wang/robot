"""第三阶段全局配置：模型结构、训练超参、路径。

L0 : 单层 CNN（复现第二阶段 C3）
L1 : 双层 CNN
L2 : 双层 CNN + 一个全连接隐藏层
L3 : 现代版 LeNet-5

4 模型 × 3 种子 = 12 次训练。
"""

from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]        # phase3_lenet/
PROJ = ROOT.parent                                 # mnist_width_study/
DATA_RAW = PROJ / "data" / "MNIST" / "raw"

OUT = ROOT / "out"
DIR_METRICS = OUT / "metrics"
DIR_CKPT = OUT / "ckpt"
DIR_WEIGHTS = OUT / "weights"
DIR_ACT = OUT / "activations"
DIR_GRAD = OUT / "gradients"
DIR_ROB = OUT / "robustness"
DIR_ERR = OUT / "errors"
DIR_CONFIGS = ROOT / "configs"

for _d in (DIR_METRICS, DIR_CKPT, DIR_WEIGHTS, DIR_ACT,
           DIR_GRAD, DIR_ROB, DIR_ERR, DIR_CONFIGS):
    _d.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------ 数据
N_TRAIN = 50_000
N_VAL = 10_000
SPLIT_SEED = 20260101          # 与前两阶段完全一致
PIXEL_SCALE = 255.0

# ------------------------------------------------------------------ 训练
BATCH = 128
LR = 0.1
EPOCHS = 30
SEEDS = (42, 123, 2026)
DTYPE = torch.float32
DEVICE = "cpu"
THREADS = 4                    # 固定线程数，统一所有实验
MOMENTUM = 0.0
WEIGHT_DECAY = 0.0

PROBE_SEED = 777               # 梯度探测 batch 的抽样种子
PROBE_SIZE = 128
GRAD_EPOCHS = (1, 5, 10, 20, 30)

# ------------------------------------------------------------------ 结构定义
# type: conv / relu / pool / flatten / linear / relu_out(线性输出层前的 relu，同 relu)
MODEL_SPECS = {
    "L0": [
        dict(name="conv1", type="conv", cin=1, cout=16, k=3, stride=1, pad=1),
        dict(name="relu1", type="relu"),
        dict(name="pool1", type="pool", k=2, stride=2),
        dict(name="flatten", type="flatten"),
        dict(name="fc1", type="linear", nin=3136, nout=10),
    ],
    "L1": [
        dict(name="conv1", type="conv", cin=1, cout=16, k=3, stride=1, pad=1),
        dict(name="relu1", type="relu"),
        dict(name="pool1", type="pool", k=2, stride=2),
        dict(name="conv2", type="conv", cin=16, cout=32, k=3, stride=1, pad=1),
        dict(name="relu2", type="relu"),
        dict(name="pool2", type="pool", k=2, stride=2),
        dict(name="flatten", type="flatten"),
        dict(name="fc1", type="linear", nin=1568, nout=10),
    ],
    "L2": [
        dict(name="conv1", type="conv", cin=1, cout=16, k=3, stride=1, pad=1),
        dict(name="relu1", type="relu"),
        dict(name="pool1", type="pool", k=2, stride=2),
        dict(name="conv2", type="conv", cin=16, cout=32, k=3, stride=1, pad=1),
        dict(name="relu2", type="relu"),
        dict(name="pool2", type="pool", k=2, stride=2),
        dict(name="flatten", type="flatten"),
        dict(name="fc1", type="linear", nin=1568, nout=64),
        dict(name="relu3", type="relu"),
        dict(name="fc2", type="linear", nin=64, nout=10),
    ],
    "L3": [
        dict(name="conv1", type="conv", cin=1, cout=6, k=5, stride=1, pad=2),
        dict(name="relu1", type="relu"),
        dict(name="pool1", type="pool", k=2, stride=2),
        dict(name="conv2", type="conv", cin=6, cout=16, k=5, stride=1, pad=0),
        dict(name="relu2", type="relu"),
        dict(name="pool2", type="pool", k=2, stride=2),
        dict(name="conv3", type="conv", cin=16, cout=120, k=5, stride=1, pad=0),
        dict(name="relu3", type="relu"),
        dict(name="flatten", type="flatten"),
        dict(name="fc1", type="linear", nin=120, nout=84),
        dict(name="relu4", type="relu"),
        dict(name="fc2", type="linear", nin=84, nout=10),
    ],
}

MODELS = ["L0", "L1", "L2", "L3"]

# 理论参数量（文档给定，用于核对）
THEORY_PARAMS = {"L0": 31_530, "L1": 20_490, "L2": 105_866, "L3": 61_706}

# Encoder / Head 划分：L0/L1 卷积部分为 Encoder、最终 Linear 为 Head；
# L2/L3 输出 10 维 logits 的 Linear 为 Head，其余可学习层为 Encoder。
HEAD_LAYERS = {"L0": ("fc1",), "L1": ("fc1",), "L2": ("fc2",), "L3": ("fc2",)}


def tag(code, seed):
    return f"{code}_s{seed}"
