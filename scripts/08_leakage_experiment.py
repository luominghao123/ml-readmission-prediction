"""步骤 8：患者级数据泄露的定量实验。

动机：原始数据里 16,341 名患者出现过多次住院（最多 40 次）。若按"样本"随机
划分训练/测试集，同一患者的不同住院记录会同时出现在两侧，模型可以记住患者
个体特征，从而给出虚高的指标。本实验量化这种乐观偏差。

做法：同一模型、同一超参数，只改变划分方式：
    (a) 按患者分组划分（本项目的正式协议）
    (b) 普通随机划分
并在 (b) 下进一步区分"测试集里患者未见过的样本"与"患者见过的样本"。

产出：results/tables/table_leakage_experiment.csv, results/figures/leakage_bias.png
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DATA_PROCESSED, RESULTS, SEED, TABLES  # noqa: E402
from src.data_pipeline import make_design  # noqa: E402
from src.ml import metrics as M  # noqa: E402
from src.ml.gbdt import HistGradientBoostingClassifier  # noqa: E402
from src.models import MODEL_FACTORIES  # noqa: E402
from src.viz import PALETTE, new_fig, save  # noqa: E402

MODELS = ["logreg_l2", "gbdt"]


def build(name: str):
    if name == "gbdt":
        path = RESULTS / "best_gbdt_params.json"
        params = (json.load(open(path, encoding="utf-8"))["best_params"]
                  if path.exists() else {})
        return HistGradientBoostingClassifier(random_state=SEED, **params)
    return MODEL_FACTORIES[name](seed=SEED)


def main():
    feats = pd.read_csv(DATA_PROCESSED / "features.csv.gz", low_memory=False)
    sp = np.load(DATA_PROCESSED / "splits.npz")
    tr_g, te_g = sp["train_idx"], sp["test_idx"]
    tr_r, te_r = sp["train_idx_random"], sp["test_idx_random"]

    design, _ = make_design(feats, tr_g)
    X, y, groups = design["X"], design["y"], design["groups"]

    seen_mask = np.isin(groups[te_r], groups[tr_r])
    print(f"[split] 随机划分下，测试集 {len(te_r)} 条记录中有 {int(seen_mask.sum())} 条"
          f"（{seen_mask.mean() * 100:.1f}%）来自训练集中出现过的患者")

    rows = []
    for protocol, (tr_idx, te_idx) in (("patient_grouped", (tr_g, te_g)),
                                       ("random", (tr_r, te_r))):
        for name in MODELS:
            t0 = time.time()
            model = build(name)
            model.fit(X[tr_idx], y[tr_idx])
            p = model.predict_proba(X[te_idx])[:, 1]
            fit_s = time.time() - t0
            row = {
                "protocol": protocol, "model": name,
                "n_train": len(tr_idx), "n_test": len(te_idx),
                "test_auroc": M.auroc(y[te_idx], p),
                "test_auprc": M.auprc(y[te_idx], p),
                "test_brier": M.brier_score(y[te_idx], p),
                "fit_seconds": round(fit_s, 1),
            }
            rows.append(row)
            print(f"[{protocol:15s} | {name:10s}] AUROC={row['test_auroc']:.4f} "
                  f"AUPRC={row['test_auprc']:.4f} ({fit_s:.0f}s)")

            if protocol == "random":
                for tag, m in (("patient_seen_in_train", seen_mask),
                               ("patient_not_seen", ~seen_mask)):
                    if m.sum() > 100:
                        rows.append({
                            "protocol": f"random::{tag}", "model": name,
                            "n_train": len(tr_idx), "n_test": int(m.sum()),
                            "test_auroc": M.auroc(y[te_idx][m], p[m]),
                            "test_auprc": M.auprc(y[te_idx][m], p[m]),
                            "test_brier": M.brier_score(y[te_idx][m], p[m]),
                            "fit_seconds": np.nan,
                        })
                        print(f"    └ {tag:24s} n={int(m.sum()):6d} "
                              f"AUROC={rows[-1]['test_auroc']:.4f}")

    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "table_leakage_experiment.csv", index=False)

    # 相对乐观偏差
    piv = df[df["protocol"].isin(["patient_grouped", "random"])]
    piv = piv.pivot_table(index="model", columns="protocol", values="test_auroc")
    piv["optimistic_bias"] = piv["random"] - piv["patient_grouped"]
    piv["relative_bias_pct"] = piv["optimistic_bias"] / piv["patient_grouped"] * 100
    pivot_df = piv.reset_index()
    pivot_df.to_csv(TABLES / "table_leakage_bias_summary.csv", index=False)
    print("\n=== 随机划分带来的乐观偏差 ===")
    print(pivot_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # 图
    short = {"logreg_l2": "LogReg", "gbdt": "HistGBDT"}
    proto_short = {"patient_grouped": "grouped split", "random": "random split",
                   "random::patient_seen_in_train": "random split\npatient seen in train",
                   "random::patient_not_seen": "random split\npatient unseen"}
    labels, vals, colors = [], [], []
    for _, r in df.iterrows():
        labels.append(f"{short.get(r['model'], r['model'])}\n"
                      f"{proto_short.get(r['protocol'], r['protocol'])}")
        vals.append(r["test_auroc"])
        colors.append(PALETTE["red"] if "random" in r["protocol"] else PALETTE["blue"])
    fig, ax = new_fig(1, 1, figsize=(11.5, 4.8))
    ax.bar(range(len(vals)), vals, color=colors)
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylim(0.5, max(vals) + 0.03)
    ax.set_ylabel("Test AUROC")
    ax.set_title("Patient-level leakage: random split vs patient-grouped split\n"
                 "(blue = grouped protocol used in this project, red = random split)")
    save(fig, "leakage_bias")
    print("[done] 泄露实验完成")


if __name__ == "__main__":
    main()
