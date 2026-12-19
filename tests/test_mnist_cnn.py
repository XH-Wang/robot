"""src.learning.mnist_cnn 的单元测试：不下载数据集、不实际训练。

运行：
    ~/miniconda3/envs/robot/bin/python -m pytest
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.learning.mnist_cnn import (
    NUM_CLASSES,
    MnistCNN,
    evaluate,
    infer_probs,
    preprocess_digit_image,
    set_seed,
)


def _digit_image(value: int, bg: int, size: int = 80) -> Image.Image:
    """生成一张「背景为 bg、中间一条竖向笔画 value」的测试图。"""
    img = Image.new("L", (size, size), bg)
    ImageDraw.Draw(img).rectangle(
        [size // 3, size // 6, 2 * size // 3, 5 * size // 6], fill=value
    )
    return img


def test_forward_shape_and_param_budget() -> None:
    model = MnistCNN()
    assert 300_000 < model.n_params() < 700_000
    out = model(torch.randn(4, 1, 28, 28))
    assert out.shape == (4, NUM_CLASSES)


def test_preprocess_converts_white_background_to_mnist_style() -> None:
    arr = preprocess_digit_image(_digit_image(value=0, bg=255))
    assert arr.shape == (28, 28)
    assert arr.dtype == np.float32
    assert 0.0 <= arr.min() and arr.max() <= 1.0
    assert arr.max() > 0.8  # 笔画变成亮色（黑底白字）
    assert arr[0].max() < 0.05  # 上边缘留黑（已裁剪并居中）
    assert arr[:, 0].max() < 0.05  # 左边缘留黑


def test_preprocess_black_background_equals_inverted_white() -> None:
    white_bg = preprocess_digit_image(_digit_image(value=0, bg=255))
    black_bg = preprocess_digit_image(_digit_image(value=255, bg=0))
    assert np.allclose(white_bg, black_bg)


def test_preprocess_accepts_file_path(tmp_path) -> None:
    path = tmp_path / "digit.png"
    _digit_image(0, 255).save(path)
    assert preprocess_digit_image(path).shape == (28, 28)


class _AlwaysZero(nn.Module):
    """哑模型：永远预测类别 0，用于精确核对评估统计。"""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = torch.zeros(x.size(0), NUM_CLASSES)
        logits[:, 0] = 5.0
        return logits


def test_evaluate_counts_full_dataset() -> None:
    x = torch.randn(20, 1, 28, 28)
    y = torch.arange(20) % NUM_CLASSES  # 每个类别恰好 2 个样本
    loader = DataLoader(TensorDataset(x, y), batch_size=8)

    ev = evaluate(_AlwaysZero(), loader, torch.device("cpu"))

    assert ev.n == 20
    assert ev.acc == pytest.approx(0.1)  # 只有类别 0 的 2 个样本预测正确
    assert ev.conf.sum() == 20
    assert np.array_equal(ev.conf.sum(axis=1), np.full(NUM_CLASSES, 2))
    assert np.array_equal(ev.conf.sum(axis=0), np.array([20] + [0] * 9))
    assert len(ev.errors) == 16  # 18 个错例被截断到 16，但不影响统计
    assert len(ev.hits) == 2
    assert ev.loss > 0


def test_infer_probs_returns_distribution(tmp_path) -> None:
    path = tmp_path / "digit.png"
    _digit_image(0, 255).save(path)
    model = MnistCNN().eval()
    probs, arr = infer_probs(model, path, torch.device("cpu"))
    assert probs.shape == (NUM_CLASSES,)
    assert np.isclose(probs.sum(), 1.0, atol=1e-5)
    assert arr.shape == (28, 28)
    assert arr.max() > 0.5


def test_set_seed_reproducible() -> None:
    set_seed(7)
    a = MnistCNN()
    set_seed(7)
    b = MnistCNN()
    for pa, pb in zip(a.parameters(), b.parameters()):
        assert torch.allclose(pa, pb)
