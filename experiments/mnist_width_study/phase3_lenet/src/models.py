"""模型构建 + 结构/计算量统计。

初始化规则（与第二阶段一致，本阶段明确记录）：
  - 卷积层：He Normal，std = sqrt(2 / (Cin*k*k))，偏置 0
  - 隐藏全连接层：He Normal，std = sqrt(2 / nin)，偏置 0
  - 输出层（10 维 logits 的 Linear）：与第二阶段相同，同样使用 He Normal
    std = sqrt(2 / nin)，偏置 0。第二阶段 Linear 类对所有全连接层（含输出层）
    一律用该规则，本阶段完全沿用。
  - 构造前 torch.manual_seed(seed)，保证初始化随机流由种子唯一决定。
"""

import math
import torch
import torch.nn as nn

import config as C


def build_model(code, seed=0):
    torch.manual_seed(seed)
    layers = []
    for s in C.MODEL_SPECS[code]:
        t = s["type"]
        if t == "conv":
            layers.append(nn.Conv2d(s["cin"], s["cout"], s["k"],
                                    stride=s["stride"], padding=s["pad"], bias=True))
        elif t == "relu":
            layers.append(nn.ReLU(inplace=False))
        elif t == "pool":
            layers.append(nn.MaxPool2d(s["k"], stride=s["stride"]))
        elif t == "flatten":
            layers.append(nn.Flatten())
        elif t == "linear":
            layers.append(nn.Linear(s["nin"], s["nout"], bias=True))
        else:
            raise ValueError(t)
    model = nn.Sequential(*layers)
    init_weights(model)
    return model


@torch.no_grad()
def init_weights(model):
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            fan_in = m.in_channels * m.kernel_size[0] * m.kernel_size[1]
            m.weight.normal_(0.0, math.sqrt(2.0 / fan_in))
            if m.bias is not None:
                m.bias.zero_()
        elif isinstance(m, nn.Linear):
            m.weight.normal_(0.0, math.sqrt(2.0 / m.in_features))
            if m.bias is not None:
                m.bias.zero_()


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ------------------------------------------------------------------ 结构统计
def _conv_out(h, k, s, p):
    return (h + 2 * p - k) // s + 1


def layer_table(code):
    """返回逐层结构表：shape / 权重 / 偏置 / 参数量 / MACs / 感受野 / 有效步长。"""
    shape = (1, 1, 28, 28)
    r, j = 1, 1                      # 感受野、有效步长
    rows = []
    for s in C.MODEL_SPECS[code]:
        t = s["type"]
        name = s["name"]
        if t == "conv":
            cin, cout, k, st, p = s["cin"], s["cout"], s["k"], s["stride"], s["pad"]
            oh = _conv_out(shape[2], k, st, p)
            ow = _conv_out(shape[3], k, st, p)
            out = (1, cout, oh, ow)
            wshape = (cout, cin, k, k)
            bshape = (cout,)
            params = cout * cin * k * k + cout
            macs = cout * (cin * k * k) * oh * ow
            r = r + (k - 1) * j
            j = j * st
            extra = dict(kern=k, pad=p, stride=st, cin=cin, cout=cout,
                         bias_adds=cout * oh * ow)
        elif t == "relu":
            out = shape
            wshape, bshape, params, macs = None, None, 0, 0
            n = 1
            for d in shape:
                n *= d
            extra = dict(cmp=n)
        elif t == "pool":
            k, st = s["k"], s["stride"]
            oh = (shape[2] - k) // st + 1
            ow = (shape[3] - k) // st + 1
            out = (shape[0], shape[1], oh, ow)
            wshape, bshape, params, macs = None, None, 0, 0
            r = r + (k - 1) * j
            j = j * st
            extra = dict(kern=k, stride=st, cmp=out[0] * out[1] * out[2] * out[3] * (k * k - 1))
        elif t == "flatten":
            n = shape[1] * shape[2] * shape[3]
            out = (shape[0], n)
            wshape, bshape, params, macs = None, None, 0, 0
            extra = {}
        elif t == "linear":
            nin, nout = s["nin"], s["nout"]
            out = (shape[0], nout)
            wshape = (nout, nin)
            bshape = (nout,)
            params = nin * nout + nout
            macs = nin * nout
            extra = dict(bias_adds=nout)
        _n = 1
        for d in out:
            _n *= d
        rows.append(dict(
            name=name, type=t,
            in_shape=list(shape), out_shape=list(out),
            w_shape=list(wshape) if wshape else None,
            b_shape=list(bshape) if bshape else None,
            params=params, macs=macs,
            rf=int(r), eff_stride=int(j),
            out_numel=int(_n),
            out_bytes=int(_n * 4),
            **extra))
        shape = out
    return rows


def param_split(code):
    """按 Encoder/Head 与 conv/linear 拆分参数量。"""
    rows = layer_table(code)
    head = set(C.HEAD_LAYERS[code])
    p_conv = sum(r["params"] for r in rows if r["type"] == "conv")
    p_fc = sum(r["params"] for r in rows if r["type"] == "linear")
    p_head = sum(r["params"] for r in rows if r["name"] in head)
    p_enc = sum(r["params"] for r in rows if r["name"] not in head)
    return dict(params_conv=p_conv, params_fc=p_fc,
                params_encoder=p_enc, params_head=p_head,
                params_total=p_conv + p_fc)


def macs_total(code):
    rows = layer_table(code)
    return sum(r["macs"] for r in rows)


def extra_ops(code):
    rows = layer_table(code)
    return dict(bias_adds=sum(r.get("bias_adds", 0) for r in rows),
                relu_cmp=sum(r.get("cmp", 0) for r in rows if r["type"] == "relu"),
                pool_cmp=sum(r.get("cmp", 0) for r in rows if r["type"] == "pool"))


if __name__ == "__main__":
    for code in C.MODELS:
        m = build_model(code, 42)
        p = param_split(code)
        print(code, "实际", count_params(m), "理论", C.THEORY_PARAMS[code],
              "| conv", p["params_conv"], "fc", p["params_fc"],
              "enc", p["params_encoder"], "head", p["params_head"],
              "| MACs", macs_total(code), "|", extra_ops(code))
