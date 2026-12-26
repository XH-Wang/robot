"""极简 CNN（SimpleCNN）定义、显式初始化与逐层参数/MACs 统计。"""

import math
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))


class SimpleCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.encoder = nn.Sequential(
            # 第一层卷积
            nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # 第二层卷积
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 8 * 8, 10),
        )

    def forward(self, x):
        features = self.encoder(x)
        logits = self.head(features)
        return logits

    def forward_layers(self, x):
        """返回逐层中间张量（含 Conv/ReLU 独立输出），用于形状核对与特征采集。"""
        out = {}
        out["Input"] = x
        seq = self.encoder
        out["Conv1"] = seq[0](out["Input"])
        out["ReLU1"] = seq[1](out["Conv1"])
        out["Pool1"] = seq[2](out["ReLU1"])
        out["Conv2"] = seq[3](out["Pool1"])
        out["ReLU2"] = seq[4](out["Conv2"])
        out["Pool2"] = seq[5](out["ReLU2"])
        feat = self.head[0](out["Pool2"])
        out["Flatten"] = feat
        out["Linear Head"] = self.head[1](feat)
        out["Logits"] = out["Linear Head"]
        out["Softmax"] = torch.softmax(out["Logits"], dim=1)
        return out


def init_weights(model: nn.Module, seed: int):
    """确定性初始化。

    卷积层：Kaiming Normal(mode=fan_out, nonlinearity=relu, a=0)，偏置 0。
    输出层 Linear：PyTorch 默认 kaiming_uniform_(a=sqrt(5))，偏置显式置 0。
    """
    torch.manual_seed(seed)
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu", a=0.0)
            nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Linear):
            nn.init.kaiming_uniform_(module.weight, a=math.sqrt(5))  # PyTorch nn.Linear 默认
            nn.init.zeros_(module.bias)
    return model


def build_model(seed: int):
    return init_weights(SimpleCNN(), seed)


def layer_table(batch_size=1):
    """逐层权重、形状、参数量、每张图片 MACs 与特征内存。MACs=一次乘加计一次，不含偏置与激活/池化比较。"""
    m = SimpleCNN()
    rows = []

    def add(name, module, in_shape=None, macs_per_image=0):
        out_shape = None
        weight_shape = None
        bias_shape = None
        params = 0
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            weight_shape = list(module.weight.shape)
            bias_shape = list(module.bias.shape)
            params = module.weight.numel() + module.bias.numel()
        if in_shape is not None:
            out_shape = list(module.forward(torch.zeros(in_shape)).shape)
        rows.append({
            "layer": name,
            "type": type(module).__name__,
            "input_shape": in_shape,
            "output_shape": out_shape,
            "weight_shape": weight_shape,
            "bias_shape": bias_shape,
            "params": params,
            "macs_per_image": int(macs_per_image),
            "intermediate_elements_per_image": int(math.prod(out_shape[1:])) if out_shape else 0,
            "float32_memory_bytes_per_image": int(math.prod(out_shape[1:]) * 4) if out_shape else 0,
        })

    add("Input", nn.Identity(), [batch_size, 3, 32, 32])
    c1, r1, p1, c2, r2, p2 = list(m.encoder)
    fl, lin = list(m.head)
    add("Conv1", c1, [batch_size, 3, 32, 32], 32 * 32 * 16 * (3 * 3 * 3))
    add("ReLU1", r1, [batch_size, 16, 32, 32])
    add("Pool1", p1, [batch_size, 16, 32, 32])
    add("Conv2", c2, [batch_size, 16, 16, 16], 16 * 16 * 32 * (16 * 3 * 3))
    add("ReLU2", r2, [batch_size, 32, 16, 16])
    add("Pool2", p2, [batch_size, 32, 16, 16])
    add("Flatten", fl, [batch_size, 32, 8, 8])
    add("Linear Head", lin, [batch_size, 2048], 2048 * 10)

    encoder_params = sum(p.numel() for p in m.encoder.parameters())
    head_params = sum(p.numel() for p in m.head.parameters())
    total_params = sum(p.numel() for p in m.parameters())
    return {
        "rows": rows,
        "encoder_params": encoder_params,
        "head_params": head_params,
        "total_params": total_params,
        "total_macs_per_image": sum(r["macs_per_image"] for r in rows),
        "total_intermediate_elements_per_image": sum(r["intermediate_elements_per_image"] for r in rows),
        "total_float32_memory_bytes_per_image": sum(r["float32_memory_bytes_per_image"] for r in rows),
    }


def verify_forward_shapes(device):
    m = build_model(42).to(device).eval()
    x = torch.zeros(4, 3, 32, 32, device=device)
    with torch.no_grad():
        out = m.forward_layers(x)
    return {k: list(v.shape) for k, v in out.items()}


if __name__ == "__main__":
    import json
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    print(json.dumps(verify_forward_shapes(device), indent=2))
    print(json.dumps(layer_table(1), ensure_ascii=False, indent=2))
