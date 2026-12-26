"""全局路径与固定常量。"""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CONFIG_DIR = PROJECT_ROOT / "configs"
OUT_DIR = PROJECT_ROOT / "out"
CKPT_DIR = OUT_DIR / "checkpoints"
METRICS_DIR = OUT_DIR / "metrics"
ACT_DIR = OUT_DIR / "activations"
WEIGHTS_DIR = OUT_DIR / "weights"
ERRORS_DIR = OUT_DIR / "errors"
IMAGES_DIR = OUT_DIR / "images"

for _d in (DATA_DIR, CONFIG_DIR, OUT_DIR, CKPT_DIR, METRICS_DIR,
           ACT_DIR, WEIGHTS_DIR, ERRORS_DIR, IMAGES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]
CLASS_NAMES_ZH = [
    "飞机", "汽车", "鸟", "猫", "鹿", "狗", "青蛙", "马", "船", "卡车",
]

SPLIT_SEED = 20261226
TRAIN_SIZE = 45000
VAL_SIZE = 5000
TEST_SIZE = 10000
SEEDS = [42, 123, 2026]
EPOCHS = 30
BATCH_SIZE = 128
LR = 0.01
MOMENTUM = 0.9
WEIGHT_DECAY = 0.0
NUM_WORKERS = 2
PIN_MEMORY = True

# 官方压缩包 MD5（torchvision.datasets.CIFAR10 使用同一值）
CIFAR10_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
CIFAR10_MD5 = "c58f30108f718f92721af3b95e74349a"
TAR_NAME = "cifar-10-python.tar.gz"
EXTRACT_DIR_NAME = "cifar-10-batches-py"
REQUIRED_FILES = [
    "batches.meta", "data_batch_1", "data_batch_2", "data_batch_3",
    "data_batch_4", "data_batch_5", "test_batch",
]

FIXED_TEST_INDICES = [0, 18, 61]
EXTRA_RANDOM_TEST_COUNT = 7
