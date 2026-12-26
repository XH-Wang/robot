"""基于最佳验证 Checkpoint 的测试评估、混淆矩阵与高置信度错误样本。"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (CLASS_NAMES, CLASS_NAMES_ZH, CKPT_DIR, ERRORS_DIR,
                    METRICS_DIR, SEEDS)
from dataset import build_datasets, make_eval_loader


def check_device():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用：按实验纪律停止运行。")
    return torch.device("cuda:0")


@torch.no_grad()
def predict_all(model, loader, device):
    model.eval()
    probs_list, logits_list, labels_list = [], [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x).float()
        probs_list.append(F.softmax(logits, dim=1).cpu().numpy())
        logits_list.append(logits.cpu().numpy())
        labels_list.append(np.asarray(y, dtype=np.int64))
    return (np.concatenate(probs_list, axis=0),
            np.concatenate(logits_list, axis=0),
            np.concatenate(labels_list, axis=0))


def evaluate_seed(seed, batch_size=128, save_errors=True):
    device = check_device()
    _, _, test_ds, _, _ = build_datasets()
    loader = make_eval_loader(test_ds, batch_size=batch_size)
    ck = torch.load(CKPT_DIR / f"s{seed}_best.pt", map_location=device, weights_only=False)
    model = ck["model_state_dict"]
    from model import SimpleCNN
    net = SimpleCNN().to(device)
    net.load_state_dict(model)
    probs, logits, labels = predict_all(net, loader, device)
    preds = probs.argmax(axis=1)
    correct = int((preds == labels).sum())
    acc = correct / len(labels)

    cm = np.zeros((10, 10), dtype=np.int64)
    for t, p in zip(labels, preds):
        cm[t, p] += 1

    per_class = []
    for c in range(10):
        total = int((labels == c).sum())
        ok = int(((labels == c) & (preds == c)).sum())
        per_class.append({
            "class": c, "name": CLASS_NAMES[c], "name_zh": CLASS_NAMES_ZH[c],
            "total": total, "correct": ok, "errors": total - ok,
            "accuracy": ok / total if total else 0.0,
        })

    sorted_top2 = np.sort(probs, axis=1)[:, ::-1]
    sorted_cls = np.argsort(probs, axis=1)[:, ::-1]
    conf = sorted_top2[:, 0]
    err_idx = np.where(preds != labels)[0]
    order = err_idx[np.argsort(-conf[err_idx])]
    top20 = []
    for idx in order[:20]:
        i = int(idx)
        second_cls = int(sorted_cls[i, 1])
        rec = {
            "test_index": i,
            "true_class": int(labels[i]), "true_name": CLASS_NAMES[labels[i]],
            "pred_class": int(preds[i]), "pred_name": CLASS_NAMES[preds[i]],
            "pred_confidence": float(probs[i, preds[i]]),
            "second_class": second_cls, "second_name": CLASS_NAMES[second_cls],
            "second_probability": float(probs[i, second_cls]),
        }
        top20.append(rec)
        if save_errors:
            arr = (test_ds.data[i]).astype(np.uint8)
            Image.fromarray(arr).resize((128, 128), Image.Resampling.NEAREST).save(
                ERRORS_DIR / f"top_err_seed{seed}_idx{i:04d}_true{labels[i]}_pred{preds[i]}.png")

    result = {
        "seed": seed, "best_epoch": ck["best_epoch"],
        "best_val_acc": ck["best_val_acc"], "best_val_loss": ck["best_val_loss"],
        "test_correct": correct, "test_total": len(labels), "test_accuracy": acc,
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "top20_errors": top20,
        "total_errors": len(err_idx),
    }
    (METRICS_DIR / f"s{seed}_eval.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main():
    results = [evaluate_seed(s) for s in SEEDS]
    accs = np.array([r["test_accuracy"] for r in results])
    agg = {
        "seed_test_accuracies": {str(r["seed"]): r["test_accuracy"] for r in results},
        "mean_test_accuracy": float(accs.mean()),
        "std_test_accuracy_population": float(accs.std(ddof=0)),
        "std_test_accuracy_sample": float(accs.std(ddof=1)),
    }
    (METRICS_DIR / "aggregate.json").write_text(
        json.dumps(agg, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(agg, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
