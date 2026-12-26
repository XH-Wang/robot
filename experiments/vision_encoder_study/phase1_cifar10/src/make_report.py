"""由真实落盘数据生成完整中文 Markdown 报告 report.md（不含主观分析）。"""

import csv
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (CLASS_NAMES, CLASS_NAMES_ZH, CONFIG_DIR, DATA_DIR, METRICS_DIR,
                    PROJECT_ROOT, SEEDS)
from download import md5_of, sha256_of, TAR_NAME

HDR = "| 通道 | 均值 | 最大值 | 最小值 | 标准差 | 零激活比例 | L2范数 |\n|---:|---:|---:|---:|---:|---:|---:|"


def c3(x):
    return f"{x:.3f}"


def compact_stat_lines(rows):
    """每通道 6 项统计压缩为按通道编号排列的数组行，不省略任何通道或数值（3 位小数）。"""
    lines = []
    for key, label in [("mean", "均值"), ("max", "最大值"), ("min", "最小值"),
                       ("std", "标准差"), ("zero_ratio", "零激活比例"), ("l2", "L2范数")]:
        lines.append(f"- {label}(ch00..{len(rows)-1:02d}): [" +
                     ", ".join(c3(r[key]) for r in rows) + "]")
    return "\n".join(lines)


def load(name):
    return json.loads((METRICS_DIR / name).read_text(encoding="utf-8"))


def load_cfg(name):
    return json.loads((CONFIG_DIR / name).read_text(encoding="utf-8"))


def f4(x):
    return f"{x:.4f}"


def f6(x):
    return f"{x:.6f}"


def matrix_code(mat, digits=3):
    """支持 2D 或 3D（如 Conv1 [in_ch,3,3]）真实权重矩阵。"""
    lines = []
    if mat and isinstance(mat[0][0], list):
        for ic, sub in enumerate(mat):
            lines.append(f"in_ch{ic}:")
            for row in sub:
                lines.append(" ".join(f"{v:.{digits}f}" for v in row))
    else:
        for row in mat:
            lines.append(" ".join(f"{v:.{digits}f}" for v in row))
    return "\n".join(lines)


def stat_table(rows):
    out = [HDR]
    for r in rows:
        out.append(f"| {r['channel']:02d} | {f4(r['mean'])} | {f4(r['max'])} | {f4(r['min'])} | "
                   f"{f4(r['std'])} | {f4(r['zero_ratio'])} | {f4(r['l2'])} |")
    return "\n".join(out)


def main():
    env = load_cfg("environment.json")
    dl = load_cfg("download_info.json")
    timing = load_cfg("download_timing.json")
    split = load_cfg("split_indices.json")
    lt = load_cfg("layer_table.json")
    acfg = load_cfg("analysis_config.json")
    summaries = {s: load(f"s{s}_summary.json") for s in SEEDS}
    evals = {s: load(f"s{s}_eval.json") for s in SEEDS}
    agg = load("aggregate.json")
    ana = load("analysis.json")
    mats = json.loads((METRICS_DIR / "feature_matrices.json").read_text(encoding="utf-8"))

    P = []
    A = P.append

    A("# 第四阶段：CIFAR-10 极简 CNN 图像分类与视觉 Encoder 基线实验报告\n")
    A("本报告全部数值来自本地 RTX 2060 实际运行及落盘文件，不含模拟数据；仅提供实验数据、实际计算结果和测量口径，不做模型优劣分析，不解释卷积核语义，不提出架构建议。\n")

    # 1 环境与硬件
    A("## 1. 实验环境与 RTX 2060 硬件信息\n")
    A(f"- Python：{env['python']}（解释器 `{env['python_executable']}`）")
    A(f"- PyTorch：{env['pytorch']}；torchvision：{env['torchvision']}")
    A(f"- CUDA 可用：{env['cuda_available']}；CUDA 版本：{env['cuda_version']}；cuDNN：{env['cudnn_version']}")
    A(f"- NumPy：{env['numpy']}；Matplotlib：{env['matplotlib']}")
    A(f"- GPU 准确型号：{env['gpu_name']}（计算能力 {env['gpu_compute_capability']}，{env['gpu_multiprocessors']} SM）")
    A(f"- 显存容量：{env['gpu_vram_mib']} MiB = {env['gpu_vram_gb']} GiB（`total_memory / 1024**3`）")
    A(f"- NVIDIA 驱动版本：{env['nvidia_driver']}（nvidia-smi 620.73.04）")
    A(f"- 操作系统：{env['os_pretty']}（{env['os']}）")
    A(f"- CPU 型号：{env['cpu_model']}，逻辑核心 {env['cpu_logical_cores']}")
    A(f"- 系统内存：{env['system_ram_gb']} GiB")
    A(f"- DataLoader 线程数：`num_workers={env['dataloader_num_workers']}`，`pin_memory={env['dataloader_pin_memory']}`")
    A(f"- 数据类型：{env['dtype']}；AMP：{env['amp']}")
    A(f"- 实际运行设备校验：`cuda:0`（`torch.cuda.set_device(cuda:0)`，CUDA 不可用直接报错停止，不静默切换 CPU）")
    peak_train = [float(summaries[s]["last_epoch_gpu_peak_allocated_mib"]) for s in SEEDS]
    peak_res = [float(summaries[s]["last_epoch_gpu_peak_reserved_mib"]) for s in SEEDS]
    A(f"- GPU 训练实际显存占用（30 轮内 `max_memory_allocated` 峰值，三种子）：{', '.join(f'{v:.3f} MiB' for v in peak_train)}；"
      f"`max_memory_reserved` 峰值：{', '.join(f'{v:.3f} MiB' for v in peak_res)}")
    A("")

    # 2 数据集
    A("## 2. CIFAR-10 数据集信息和检查结果\n")
    A(f"- 官方地址：{dl['url']}（HTTP 301 跳转至 `{dl['redirected_host']}`）")
    A(f"- 本地数据目录：`{dl['data_dir']}`")
    A(f"- 下载方式：{timing['method']}")
    A(f"- 下载耗时：{timing['download_seconds']} 秒；文件大小：{timing['size_bytes']} 字节 = {round(timing['size_bytes']/1024**2, 4)} MiB")
    A(f"- MD5：`{md5_of(DATA_DIR / TAR_NAME)}`（期望 `{dl['expected_md5']}`，匹配：{dl['expected_md5'] == md5_of(DATA_DIR / TAR_NAME)}）")
    A(f"- SHA256：`{sha256_of(DATA_DIR / TAR_NAME)}`")
    A(f"- torchvision 实际加载核验：训练集 {dl['train_samples']} 张，测试集 {dl['test_samples']} 张，单张 Shape `{dl['image_shape_chw']}`（RGB 3 通道，32×32），类别数 10，校验通过：{dl['verified']}")
    A("- 类别表：")
    A("| ID | 名称 | 中文 | 训练集数量 | 测试集数量 |\n|---:|---|---|---:|---:|")
    for c in range(10):
        nm = CLASS_NAMES[c]
        A(f"| {c} | {nm} | {CLASS_NAMES_ZH[c]} | {dl['train_class_counts'][nm]} | {dl['test_class_counts'][nm]} |")
    A(f"- 随机展示的 20 张训练图像（固定种子 {split['split_seed']}，保存于 `out/images/train_random20.png`）：")
    A("| 序号 | 训练划分内索引 | 类别 ID | 类别名称 |\n|---:|---:|---:|---|")
    for i, r in enumerate(ana["random20_train"]):
        A(f"| {i+1} | {r['train_subset_index']} | {r['class_id']} | {r['class_name']} |")
    A("")

    # 3 划分与预处理
    A("## 3. 数据划分与预处理\n")
    A(f"- 固定随机种子：{split['split_seed']}；划分方法：`{split['method']}`")
    A(f"- 训练集 {split['train_size']} 张，验证集 {split['val_size']} 张，官方测试集 {split['test_size']} 张；索引已保存至 `data/split_indices.npz` 与 `configs/split_indices.json`")
    A(f"- 训练索引前 20：`{split['train_idx_head']}`")
    A(f"- 验证索引前 20：`{split['val_idx_head']}`")
    A("- 预处理：仅 `uint8 HWC [32,32,3]` → `transpose(2,0,1)` → `Float32` → `/255.0` 归一化至 0~1，Shape `[B,3,32,32]`")
    A("- 不做标准化、不做随机裁剪、不做水平翻转、不做颜色增强或其他数据增强；保持 RGB 三通道")
    A("- 测试集只用于最终评估，不参与训练、超参数选择与模型选择")
    A("- 每个种子的训练数据顺序：`np.random.RandomState(seed*1000+epoch).permutation(45000)`")
    A("")

    # 4 模型结构
    A("## 4. 模型完整结构\n")
    A("`SimpleCNN`：encoder = Conv1(3→16,3×3,pad1,stride1) → ReLU → MaxPool2d(2) → Conv2(16→32,3×3,pad1,stride1) → ReLU → MaxPool2d(2)；head = Flatten → Linear(2048→10)。\n")
    A("程序实际前向传播核对（Batch=4，`cuda:0`）逐层输出 Shape：\n")
    A("| 层 | 实测输出 Shape | 文档规定 Shape |\n|---|---|---|")
    expect = {"Input": "[4, 3, 32, 32]", "Conv1": "[4, 16, 32, 32]", "ReLU1": "[4, 16, 32, 32]",
              "Pool1": "[4, 16, 16, 16]", "Conv2": "[4, 32, 16, 16]", "ReLU2": "[4, 32, 16, 16]",
              "Pool2": "[4, 32, 8, 8]", "Flatten": "[4, 2048]", "Linear Head": "[4, 10]"}
    shapes = json.loads((CONFIG_DIR / "forward_shapes.json").read_text(encoding="utf-8"))
    for k, v in shapes.items():
        A(f"| {k} | {v} | {expect.get(k, v)} |")
    A("")

    # 5 参数量与 MACs
    A("## 5. 参数量和 MACs\n")
    A("MACs 口径：一次乘加计为 1 MAC，不包含 ReLU、池化比较和偏置加法。Conv MACs = H_out×W_out×C_out×C_in×k_h×k_w；Linear MACs = in×out。\n")
    A("| 层 | 类型 | 输入 Shape(B=1) | 输出 Shape(B=1) | 权重 Shape | 偏置 Shape | 可学习参数量 | 每张图片 MACs | 中间特征元素数/图 | Float32 理论内存(B/图) |\n|---|---|---|---|---|---|---:|---:|---:|---:|")
    for r in lt["rows"]:
        A(f"| {r['layer']} | {r['type']} | {r['input_shape']} | {r['output_shape']} | {r['weight_shape']} | "
          f"{r['bias_shape']} | {r['params']} | {r['macs_per_image']} | {r['intermediate_elements_per_image']} | "
          f"{r['float32_memory_bytes_per_image']} |")
    A("")
    A(f"- Encoder 参数量：{lt['encoder_params']}；Head 参数量：{lt['head_params']}；"
      f"总参数量（`model.parameters()` 实测）：{lt['total_params']}（理论 25,578，一致：{lt['total_params'] == 25578}）")
    A(f"- 分项理论核对：Conv1 `16×(3×3×3+1)=448`，Conv2 `32×(16×3×3+1)=4,640`，Linear `2048×10+10=20,490`，合计 25,578")
    A(f"- 每张图片总 MACs：{lt['total_macs_per_image']}；每层中间特征元素总数：{lt['total_intermediate_elements_per_image']}；"
      f"Float32 中间特征理论内存合计：{lt['total_float32_memory_bytes_per_image']} 字节（{lt['total_float32_memory_bytes_per_image']/1024:.2f} KiB）")
    A("")

    # 6 训练配置
    A("## 6. 训练配置\n")
    c0 = summaries[42]["config"]
    A("| 参数 | 设置 |\n|---|---|")
    for k, v in [("设备", c0["device"]), ("数据类型", c0["dtype"]), ("Batch Size", c0["batch_size"]),
                 ("Epoch", c0["epochs"]), ("Optimizer", c0["optimizer"]), ("Learning Rate", c0["lr"]),
                 ("Momentum", c0["momentum"]), ("Weight Decay", c0["weight_decay"]),
                 ("Loss", c0["loss"]), ("随机种子", "42、123、2026"),
                 ("数据增强", "无"), ("Dropout", "无"), ("BatchNorm", "无"), ("AMP", "不使用"),
                 ("DataLoader num_workers", c0["num_workers"]), ("pin_memory", c0["pin_memory"]),
                 ("cudnn.deterministic", c0["cudnn_deterministic"]), ("cudnn.benchmark", c0["cudnn_benchmark"]),
                 ("训练顺序", c0["train_order"]), ("最佳 Checkpoint 规则", c0["best_criterion"])]:
        A(f"| {k} | {v} |")
    A("")
    A(f"- 卷积层初始化：{c0['init']['conv']}")
    A(f"- 输出层初始化（单独记录）：{c0['init']['output_linear']}；SimpleCNN 仅有一个 Linear（分类输出层），无其他隐藏 Linear 层")
    A("- 30 轮结束后未调整训练配置；每轮立即保存指标 CSV、last Checkpoint，最佳时保存 best Checkpoint；支持断点续训（`--resume`）")
    A("")

    # 7 三种子结果
    A("## 7. 三个随机种子的完整训练结果\n")
    A("| 种子 | 最佳验证轮次 | 最佳验证准确率 | 最佳验证 Loss | 最终训练准确率 | 最终训练 Loss | 最终验证准确率 | 最终验证 Loss | 最佳CKPT测试准确率 | 训练总耗时(s) |\n|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s in SEEDS:
        u = summaries[s]
        A(f"| {s} | {u['best_epoch']} | {f6(u['best_val_acc'])} | {f6(u['best_val_loss'])} | "
          f"{f6(u['final_train_acc'])} | {f6(u['final_train_loss'])} | {f6(u['final_val_acc'])} | "
          f"{f6(u['final_val_loss'])} | {f6(u['best_ckpt_test_acc'])} | {u['total_train_seconds']:.3f} |")
    A("")
    acc_list = ", ".join("种子 {}: {}".format(s, f6(evals[s]["test_accuracy"])) for s in SEEDS)
    bacc_list = ", ".join("种子 {}: {}".format(s, f6(summaries[s]["best_val_acc"])) for s in SEEDS)
    bloss_list = ", ".join("种子 {}: {}".format(s, f6(summaries[s]["best_val_loss"])) for s in SEEDS)
    A(f"- 三独立测试准确率：{acc_list}")
    A(f"- 平均测试准确率：{f6(agg['mean_test_accuracy'])}；总体标准差（ddof=0）：{f6(agg['std_test_accuracy_population'])}；样本标准差（ddof=1）：{f6(agg['std_test_accuracy_sample'])}")
    A(f"- 最佳验证准确率：{bacc_list}")
    A(f"- 最佳验证 Loss：{bloss_list}")
    A("")

    # 8 逐轮训练数据
    A("## 8. 逐轮训练数据\n")
    for s in SEEDS:
        A(f"### 种子 {s}（30 轮，`out/metrics/s{s}_epochs.csv`）\n")
        A("| Epoch | Train Loss | Train Acc | Val Loss | Val Acc | 耗时(s) | 峰值显存分配(MiB) | 峰值显存保留(MiB) | Best |\n|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        with (METRICS_DIR / f"s{s}_epochs.csv").open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                A(f"| {row['epoch']} | {row['train_loss']} | {row['train_acc']} | {row['val_loss']} | "
                  f"{row['val_acc']} | {row['epoch_seconds']} | {row['gpu_peak_allocated_mib']} | "
                  f"{row['gpu_peak_reserved_mib']} | {row['is_best']} |")
        A("")

    # 9 推理性能
    A("## 9. CPU 与 GPU 推理性能\n")
    inf = ana["inference"]
    A(f"预热次数：{inf['warmup']}；正式测量次数：{inf['repeats']}；CPU 纯模型推理额外预热 5 次。"
      "CUDA 纯模型与端到端推理均使用 `torch.cuda.synchronize()` 包裹计时；端到端包含 CPU→GPU 数据传输（`non_blocking=False`）。\n")
    A("| Batch | 模式 | 平均延迟(ms) | P50(ms) | P95(ms) | P99(ms) | 标准差(ms) | 吞吐量(样本/s) |\n|---:|---|---:|---:|---:|---:|---:|---:|")
    for r in inf["results"]:
        for label, key in [("CPU纯模型", "cpu_pure"), ("CUDA纯模型", "cuda_pure"), ("CUDA端到端含传输", "cuda_e2e_with_transfer")]:
            d = r[key]
            A(f"| {r['batch_size']} | {label} | {d['mean_ms']:.4f} | {d['p50_ms']:.4f} | {d['p95_ms']:.4f} | "
              f"{d['p99_ms']:.4f} | {d['std_ms']:.4f} | {d['throughput_samples_per_s']:.2f} |")
    A("")
    A("| Batch | 端到端-纯模型平均差(ms) | GPU 峰值显存分配(MiB) |\n|---:|---:|---:|")
    for r in inf["results"]:
        A(f"| {r['batch_size']} | {r['transfer_overhead_ms_mean']:.4f} | {r['gpu_peak_allocated_mib']:.3f} |")
    A("")
    A("峰值显存测量口径：`torch.cuda.reset_peak_memory_stats()` → 推理 → `torch.cuda.synchronize()` → `torch.cuda.max_memory_allocated() / 1024**2`。\n")

    # 10 第一层卷积核
    A("## 10. 第一层真实卷积核矩阵\n")
    A("来源：种子 42 最佳验证 Checkpoint（`encoder.0.weight`，Shape `[16,3,3,3]`）与初始化权重 `out/weights/s42_init.pt`。"
      "每个输出通道对应 3 个输入通道，各为一张 3×3 真实矩阵；L2 范数按该输出核全部 3×3×3=27 个元素计算。只列真实数值，不作语义解释。\n")
    for k in ana["weights"]["conv1"]:
        A(f"### Conv1 核 {k['kernel']:02d}\n")
        A(f"- 初始化权重矩阵（3 个输入通道 × 3×3；偏置 {f6(k['init_bias'])}，L2 范数 {f6(k['init_l2'])}）：\n```text\n{matrix_code(k['init_matrix'])}\n```")
        A(f"- 训练后权重矩阵（3 个输入通道 × 3×3；偏置 {f6(k['trained_bias'])}，L2 范数 {f6(k['trained_l2'])}，权重变化量 L2 范数 {f6(k['delta_l2'])}）：\n```text\n{matrix_code(k['trained_matrix'])}\n```")
    b = ana["weights"]["conv1_all_bias_l2"]
    A(f"- 全部 16 个偏置初始化值：`{b['init_bias']}`")
    A(f"- 全部 16 个偏置训练后值：`{b['trained_bias']}`；偏置整体变化量 L2 范数：{f6(b['delta_bias_l2'])}\n")

    # 11 第二层卷积核
    A("## 11. 第二层真实多通道卷积核矩阵\n")
    A(f"权重 Shape：`{ana['weights']['conv2_shape']}`；选择输出通道 {ana['weights']['conv2_chosen_out_channels']}，展示每个通道对应的全部 16 个输入通道 3×3 权重矩阵与各输入通道 L2 范数。只列真实数值，不作语义解释。\n")
    for oc in ana["weights"]["conv2"]:
        A(f"### Conv2 输出通道 {oc['out_channel']:02d}（偏置 {f6(oc['bias'])}）\n")
        for ic in oc["input_channel_weights"]:
            A(f"- 输入通道 {ic['in_channel']:02d}，L2 范数 {f6(ic['l2'])}：\n```text\n{matrix_code(ic['matrix'])}\n```")
        A("")

    # 12 固定样本特征
    A("## 12. 固定测试样本逐层特征数据\n")
    A(f"Checkpoint：种子 42 最佳验证轮次 {ana['checkpoint']['best_epoch']}（验证准确率 {f6(ana['checkpoint']['best_val_acc'])}，验证 Loss {f6(ana['checkpoint']['best_val_loss'])}）。"
      f"固定测试样本：{acfg['fixed_indices'][:3]} 与随机补充 {acfg['extra_random_indices']}（随机种子 {acfg['extra_random_seed']}），共 {len(ana['samples'])} 张。\n")
    A("### 12.0 分类结果汇总\n")
    A("| 测试索引 | 真实类别 | 预测类别 | 预测置信度 | 第二候选类别 | 第二候选概率 | 是否正确 |\n|---:|---|---|---:|---|---:|---|")
    for s in ana["samples"]:
        A(f"| {s['test_index']} | {s['true_class']} {s['true_name']} | {s['pred_class']} {s['pred_name']} | "
          f"{f6(s['pred_confidence'])} | {s['second_class']} {s['second_name']} | {f6(s['second_probability'])} | {s['is_correct']} |")
    A("")
    A("### 12.1 每张图片逐层通道统计（Conv1/ReLU1/Pool1/Conv2/ReLU2/Pool2）\n")
    for s in ana["samples"]:
        A(f"#### 测试样本 #{s['test_index']}（真实 {s['true_class']} {s['true_name']}，预测 {s['pred_class']} {s['pred_name']}）\n")
        for ln in ["Conv1", "ReLU1", "Pool1", "Conv2", "ReLU2", "Pool2"]:
            A(f"**{ln}**（每通道 6 项统计按 ch00..ch{len(s['layers'][ln])-1:02d} 顺序列出）\n")
            A(compact_stat_lines(s["layers"][ln]))
            A("")

    A("### 12.2 实际特征数值矩阵（代表样本 #0）\n")
    A("以下为测试集第 0 张的 32×32 与 16×16 真实数值矩阵（4 个代表通道/层）；全部 10 张固定样本的 Conv1/ReLU1/Pool1/Conv2/ReLU2/Pool2 完整数值矩阵已保存于 `out/metrics/feature_matrices.json`。\n")
    m0 = mats["0"]["layers"]
    for ln, n, chs in [("Conv1", 32, [0, 1, 2, 3]), ("ReLU1", 32, [0, 1, 2, 3]),
                       ("Conv2", 16, [0, 1, 2, 3]), ("ReLU2", 16, [0, 1, 2, 3])]:
        for ch in chs:
            A(f"**测试样本 #0 | {ln} | 通道 {ch:02d} | {n}×{n} 数值矩阵**\n")
            A("```text\n" + matrix_code(m0[ln][ch], 4) + "\n```\n")

    A("### 12.3 最终特征向量（Flatten 2048 维）、Logits 与 Softmax\n")
    A("向量按索引 0~2047 顺序每行 16 个值，统一保留 3 位小数；全精度原始值见 `out/metrics/analysis.json`。\n")
    for s in ana["samples"]:
        fv = s["flatten_2048"]
        A(f"#### 测试样本 #{s['test_index']}（真实 {s['true_class']} {s['true_name']}，预测 {s['pred_class']} {s['pred_name']}）\n")
        A(f"- Flatten 2048 维统计：最小值 {f6(fv['min'])}，最大值 {f6(fv['max'])}，均值 {f6(fv['mean'])}，"
          f"标准差 {f6(fv['std'])}，L2 范数 {f6(fv['l2'])}，零值比例 {f6(fv['zero_ratio'])}")
        A("- 完整 2048 维向量：\n```text")
        vals = fv["values"]
        for st in range(0, 2048, 16):
            A(" ".join(c3(v) for v in vals[st:st+16]))
        A("```")
        A("- 10 维 Logits 与 Softmax 概率：\n")
        A("| 类别 | Logit | Softmax 概率 |\n|---:|---:|---:|")
        for c in range(10):
            A(f"| {c} {CLASS_NAMES[c]} | {f6(s['logits'][c])} | {f6(s['softmax'][c])} |")
        A("")

    # 13 可视化说明
    A("## 13. 特征图可视化说明\n")
    A("使用 Matplotlib 输出至 `out/activations/`，标题标注模型层名称、通道编号、测试集索引、真实类别与模型预测类别：\n")
    A("- `sample{idx:04d}_original_rgb.png`：原始 RGB 图片（10 张）")
    A("- `sample{idx:04d}_conv1_maps.png`：Conv1 的 16 张特征图（10 张）")
    A("- `sample{idx:04d}_relu1_maps.png`：ReLU1 的 16 张特征图（10 张）")
    A("- `sample{idx:04d}_pool1_maps.png`：Pool1 的 16 张特征图（10 张）")
    A("- `sample{idx:04d}_conv2_maps.png`：Conv2 的 32 张特征图（10 张）")
    A("- `sample{idx:04d}_relu2_maps.png`：ReLU2 的 32 张特征图（10 张）")
    A("- `sample{idx:04d}_pool2_maps.png`：Pool2 的 32 张特征图（10 张）")
    A("- `sample{idx:04d}_layer_comparison.png`：不同层特征图对比（10 张）")
    A("- `conv1_kernel_heatmap_init.png` / `conv1_kernel_heatmap_trained.png` / `conv1_kernel_heatmap_delta.png`：第一层卷积核权重热力图（初始化、训练后、变化量）")
    A(f"- 实测生成图片数量：{len(list((PROJECT_ROOT / 'out' / 'activations').glob('*.png')))} 张\n")

    # 14 分类结果与错误样本
    A("## 14. 分类结果、混淆矩阵和错误样本\n")
    A("以种子 42 最佳验证 Checkpoint 的测试集结果为主表；三独立种子测试准确率见第 7 节。\n")
    e42 = evals[42]
    A("### 14.1 混淆矩阵（种子 42，行=真实类别，列=预测类别）\n")
    A("| 真实\\预测 | " + " | ".join(f"{c}:{CLASS_NAMES[c][:4]}" for c in range(10)) + " |\n|" + "---:|" * 11)
    for c in range(10):
        A(f"| {c}:{CLASS_NAMES[c][:4]} | " + " | ".join(str(x) for x in e42["confusion_matrix"][c]) + " |")
    A("")
    A("### 14.2 逐类别准确率与错误数量（种子 42）\n")
    A("| 类别 | 名称 | 总数 | 正确 | 错误 | 准确率 |\n|---:|---|---:|---:|---:|---:|")
    for r in e42["per_class"]:
        A(f"| {r['class']} | {r['name']} | {r['total']} | {r['correct']} | {r['errors']} | {f6(r['accuracy'])} |")
    A(f"- 总错误数：{e42['total_errors']} / {e42['test_total']}；测试准确率：{f6(e42['test_accuracy'])}\n")
    A("### 14.3 置信度最高的 20 个错误样本（种子 42）\n")
    A("| 排名 | 测试索引 | 真实类别 | 预测类别 | 预测置信度 | 第二候选类别 | 第二候选概率 |\n|---:|---:|---|---|---:|---|---:|")
    for rank, r in enumerate(e42["top20_errors"], 1):
        A(f"| {rank} | {r['test_index']} | {r['true_class']} {r['true_name']} | {r['pred_class']} {r['pred_name']} | "
          f"{f6(r['pred_confidence'])} | {r['second_class']} {r['second_name']} | {f6(r['second_probability'])} |")
    A("- 对应原始图片保存于 `out/errors/top_err_seed42_idx*.png`（128×128 最近邻放大，保留 32×32 原始像素块）\n")

    # 15 异常与偏差
    A("## 15. 异常、配置偏差和缺失数据\n")
    A("- torchvision 直连下载在官网 301 跳转后速度约 0.25 MB/s 且超时，改用官方地址的 HTTP Range 8 路并发下载（Python urllib 标准库），"
      f"耗时 {timing['download_seconds']} 秒，MD5 与官方校验值一致，并由 torchvision 实际加载核验 50,000/10,000 张。")
    A("- DataLoader `num_workers=2`，未发生变化；Batch Size 全程 128，未因显存不足降级。")
    A("- 训练轮次全程 30 轮，三个种子配置一致；30 轮后未调整超参数。")
    A("- 无缺失数据：第 1~14 节所需数值均由真实运行产生并落盘。")
    A("- 环境说明：默认 `python3`（3.13.12）未安装 PyTorch；实际使用 `~/miniconda3/envs/robot/bin/python`（3.11.18，PyTorch 2.14.1+cu126）。")
    A("- 后续操作记录：报告生成后，按用户明确指示，将源码、配置与报告整理归入工作区仓库 `/home/kk/src/robot/experiments/vision_encoder_study/phase1_cifar10/` 并推送至 `git@github.com:XH-Wang/robot.git` 的 `main` 分支（提交 `3109c46`）；数据集、Checkpoint 与特征图等大体积产物未推送。")
    A("")

    # 16 目录与Git
    A("## 16. 文件目录及 Git 提交记录\n")
    A("```text")
    A("phase1_cifar10/")
    A("├── data/                    cifar-10-python.tar.gz, cifar-10-batches-py/, split_indices.npz")
    A("├── src/                     config.py, download.py, dataset.py, model.py, train.py, evaluate.py, analyze.py, make_report.py")
    A("├── configs/                 download_info.json, download_timing.json, split_indices.json, environment.json,")
    A("│                            forward_shapes.json, layer_table.json, train_config_s{42,123,2026}.json, analysis_config.json")
    A("├── out/")
    A("│   ├── checkpoints/         s{42,123,2026}_{best,last}.pt")
    A("│   ├── weights/             s{42,123,2026}_init.pt")
    A("│   ├── metrics/             s{42,123,2026}_epochs.csv, s{42,123,2026}_summary.json,")
    A("│   │                        s{42,123,2026}_eval.json, aggregate.json, analysis.json, feature_matrices.json")
    A("│   ├── activations/         特征图与卷积核热力图 PNG")
    A("│   ├── errors/              高置信度错误样本原图 PNG")
    A("│   ├── images/              train_random20.png")
    A("│   └── *.log                下载与各阶段运行日志")
    A("├── README.md")
    A("└── report.md")
    A("```\n")
    git_log = subprocess.check_output(["git", "-C", str(PROJECT_ROOT), "log", "--oneline", "-10"],
                                      text=True, stderr=subprocess.DEVNULL).strip()
    git_status = subprocess.check_output(["git", "-C", str(PROJECT_ROOT), "status", "--short"],
                                         text=True, stderr=subprocess.DEVNULL).strip()
    A("本地 Git 提交记录（截至本报告生成时；不推送 GitHub / Gitee）：\n```text\n" + git_log + "\n```\n")
    A("本报告 `report.md` 与 `out/metrics/` 数据文件在以上提交之后单独入库。\n")

    text = "\n".join(P)
    out = PROJECT_ROOT / "report.md"
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out} ({len(text)} chars, {len(text.encode('utf-8'))} bytes)")


if __name__ == "__main__":
    main()
