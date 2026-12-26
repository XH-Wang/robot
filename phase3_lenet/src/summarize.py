"""汇总 12 次训练结果 + 数据一致性检查。"""

import json
import csv
import numpy as np

import config as C
import models as M


def main():
    rows = json.load(open(C.DIR_METRICS / "runs.json"))
    rows.sort(key=lambda r: (C.MODELS.index(r["code"]), C.SEEDS.index(r["seed"])))

    fields = ["code", "seed", "params", "best_epoch", "best_val_acc", "best_val_loss",
              "final_train_acc", "final_train_loss", "final_val_acc", "final_val_loss",
              "best_test_acc", "final_test_acc", "train_time"]
    with open(C.DIR_METRICS / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(fields + ["epoch_time_mean"])
        for r in rows:
            w.writerow([r[k] if k != "params" else r["params"] for k in fields] + [f"{r['epoch_time_mean']:.4f}"])

    agg = {}
    for code in C.MODELS:
        rs = [r for r in rows if r["code"] == code]
        d = {}
        for k in ("best_val_acc", "final_val_acc", "final_train_acc", "best_test_acc",
                  "final_test_acc", "best_val_loss", "final_train_loss", "final_val_loss",
                  "train_time", "best_epoch"):
            v = np.array([r[k] for r in rs], dtype=float)
            d[k] = dict(mean=float(v.mean()), std=float(v.std(ddof=1)),
                        max=float(v.max()), min=float(v.min()), values=v.tolist())
        agg[code] = d
    with open(C.DIR_METRICS / "aggregate.json", "w") as f:
        json.dump(agg, f, indent=1)

    # ---------------- 一致性检查
    checks = []
    for code in C.MODELS:
        rows_l = M.layer_table(code)
        ps = M.param_split(code)
        checks.append(dict(item=f"{code} 参数量与理论值", actual=ps["params_total"],
                           theory=C.THEORY_PARAMS[code],
                           ok=ps["params_total"] == C.THEORY_PARAMS[code]))
        checks.append(dict(item=f"{code} MACs 行求和一致", actual=int(sum(r["macs"] for r in rows_l)),
                           theory=M.macs_total(code),
                           ok=int(sum(r["macs"] for r in rows_l)) == M.macs_total(code)))
        checks.append(dict(item=f"{code} Encoder+Head=总参数",
                           actual=ps["params_encoder"] + ps["params_head"],
                           theory=ps["params_total"],
                           ok=ps["params_encoder"] + ps["params_head"] == ps["params_total"]))

    ana_p = C.DIR_METRICS / "analysis.json"
    if ana_p.exists():
        a = json.load(open(ana_p))
        cm = a["errors"]["per_model"]["L0"]["confusion"]
        checks.append(dict(item="L0 混淆矩阵总和", actual=int(np.sum(cm)), theory=10000,
                           ok=int(np.sum(cm)) == 10000))
        for code in C.MODELS:
            cm = a["errors"]["per_model"][code]["confusion"]
            checks.append(dict(item=f"{code} 混淆矩阵总和", actual=int(np.sum(cm)), theory=10000,
                               ok=int(np.sum(cm)) == 10000))
        sh = a["robustness"]["L0_s42"]["shifts"]
        checks.append(dict(item="平移样本总数一致", actual=int(len(set(v["n"] for v in sh.values()))),
                           theory=1, ok=len(set(v["n"] for v in sh.values())) == 1))
        mn = a["manual"]["l3"]
        checks.append(dict(item="L3 手动卷积逐通道和 = 总和",
                           actual=float(sum(mn["channel_sums"])), theory=float(mn["sum_total"]),
                           ok=abs(sum(mn["channel_sums"]) - mn["sum_total"]) < 1e-6))
        cl = a["conv3_vs_linear"]
        checks.append(dict(item="conv3 参数量 = Linear(400,120)",
                           actual=cl["conv_params"], theory=cl["lin_params"],
                           ok=cl["conv_params"] == cl["lin_params"]))

    for c in checks:
        print(("PASS" if c["ok"] else "FAIL"), c["item"], c["actual"], "|", c["theory"])
    with open(C.DIR_METRICS / "checks.json", "w") as f:
        json.dump(checks, f, indent=1)
    print("all ok:", all(c["ok"] for c in checks))


if __name__ == "__main__":
    main()
