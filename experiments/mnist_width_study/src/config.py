"""全局配置：一次实验的所有超参与路径都集中在这里。

改这里 = 改实验协议。任何一次正式实验跑完后，这个文件的内容会被
抄进报告的"实验环境与控制变量"章节，保证报告与代码一一对应。
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "MNIST" / "raw"
OUT = ROOT / "out"
DIR_METRICS = OUT / "metrics"
DIR_CKPT = OUT / "ckpt"
DIR_STATE = OUT / "state"
DIR_FIGS = OUT / "figs"
for d in (DIR_METRICS, DIR_CKPT, DIR_STATE, DIR_FIGS):
    d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- 数据划分
N_TRAIN = 50_000       # 从官方 60000 张训练集中固定切出
N_VAL = 10_000         # 剩余 10000 张做验证
SPLIT_SEED = 20260101  # 划分种子，与训练种子无关，保证所有实验用同一份划分

# ---------------------------------------------------------------- 训练协议
BATCH = 128
LR = 0.1               # Mini-batch SGD 的初始（也是恒定）学习率
EPOCHS = 30
SEEDS = (42, 123, 2026)
DTYPE = "float32"

# ---------------------------------------------------------------- 宽度阶梯
# (实验编号, 隐藏层宽度)；宽度 0 表示"无隐藏层"的线性基线
WIDTHS = [
    ("E00", 0),
    ("E01", 4),
    ("E02", 8),
    ("E03", 16),
    ("E04", 32),
    ("E05", 64),
    ("E06", 128),
    ("E07", 256),
    ("E08", 512),
]

# 权重演化快照要观察的宽度（文档指定 4/16/128/512）
SNAP_WIDTHS = (4, 16, 128, 512)
# 在第几个 epoch 结束后存 W1 快照（0 表示初始化，即训练前）
SNAP_EPOCHS = (0, 1, 5, 15, 30)

# 需要做深入可视化分析的宽度（PCA / 错误样本 / 激活）
ANALYZE_WIDTHS = (4, 16, 128, 512)

N_CLASS = 10
D_IN = 784


def tag(width: int, seed: int) -> str:
    """实验的唯一标签，例如 E08_42。"""
    for code, w in WIDTHS:
        if w == width:
            return f"{code}_{seed}"
    return f"W{width}_{seed}"
