"""第二阶段全局配置：实验清单、超参、路径。

分组
----
A0/A1/A2 : 第一阶段已有 MLP（宽度 32/128/256），直接复用 checkpoint 与逐 epoch 指标
B1..B4   : 单卷积层、无池化，卷积核数 4/8/16/32
C1..C4   : 单卷积层 + 2x2 最大池化，卷积核数 4/8/16/32
D1/D2    : 单卷积层 + 全局平均池化，卷积核数 16/32

总计本阶段需新训练 10 个模型 × 3 种子 = 30 次。
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # phase2_cnn/
PROJ = ROOT.parent                                   # mnist_width_study/
DATA_RAW = PROJ / "data" / "MNIST" / "raw"
PHASE1_OUT = PROJ / "out"                            # 第一阶段产物

OUT = ROOT / "out"
DIR_METRICS = OUT / "metrics"
DIR_CKPT = OUT / "ckpt"
DIR_STATE = OUT / "state"
DIR_FIGS = OUT / "figs"
for _d in (DIR_METRICS, DIR_CKPT, DIR_STATE, DIR_FIGS):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- 数据与训练
N_TRAIN = 50_000
N_VAL = 10_000
SPLIT_SEED = 20260101
BATCH = 128
LR = 0.1
EPOCHS = 30
SEEDS = (42, 123, 2026)
DTYPE = "float32"

# ---------------------------------------------------------------- 实验清单
# (代号, 组别, 卷积核数)
CNN_SPECS = [
    ("B1", "B", 4), ("B2", "B", 8), ("B3", "B", 16), ("B4", "B", 32),
    ("C1", "C", 4), ("C2", "C", 8), ("C3", "C", 16), ("C4", "C", 32),
    ("D1", "D", 16), ("D2", "D", 32),
]

# A 组：代号 -> (第一阶段实验码, MLP 隐藏层宽度, 参数量)
A_SPECS = {
    "A0": ("E04", 32, 25_450),
    "A1": ("E06", 128, 101_770),
    "A2": ("E07", 256, 203_530),
}

# 报告里需要强调的四个核心实验
CORE = ["A1", "B3", "C3", "D1"]


def tag(code, seed):
    return f"{code}_s{seed}"
