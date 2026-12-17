"""步骤 2：探索性数据分析（EDA）—— 数据层面的第一层理解。

产出：
    results/tables/table_cleaning_report.csv
    results/tables/table_eda_numeric_summary.csv
    results/tables/table_eda_readmission_by_group.csv
    results/figures/eda_*.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DATA_PROCESSED, TABLES, TARGET  # noqa: E402
from src.data_pipeline import (NUMERIC_FEATURES, clean, engineer, load_raw)  # noqa: E402
from src.viz import PALETTE, new_fig, save  # noqa: E402


def main():
    raw = load_raw()
    print(f"[load] raw shape = {raw.shape}")

    # ------------------------------------------------------------------ #
    # 1. 清洗报告
    # ------------------------------------------------------------------ #
    cleaned, report = clean(raw)
    rep_df = pd.DataFrame(list(report.items()), columns=["item", "value"])
    rep_df.to_csv(TABLES / "table_cleaning_report.csv", index=False)
    print(rep_df.to_string(index=False))

    feats = engineer(cleaned)
    feats.to_csv(DATA_PROCESSED / "features.csv.gz", index=False, compression="gzip")
    with open(DATA_PROCESSED / "clean_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"[save] 特征表 {feats.shape} -> data/processed/features.csv.gz")

    # ------------------------------------------------------------------ #
    # 2. 目标变量分布
    # ------------------------------------------------------------------ #
    fig, axes = new_fig(1, 2, figsize=(10, 3.8))
    vc = cleaned["readmitted"].value_counts().reindex(["NO", ">30", "<30"])
    axes[0].bar(vc.index.astype(str), vc.values,
                color=[PALETTE["grey"], PALETTE["blue"], PALETTE["red"]])
    for i, v in enumerate(vc.values):
        axes[0].text(i, v, f"{v / len(cleaned) * 100:.1f}%", ha="center", va="bottom", fontsize=9)
    axes[0].set_title("Original 3-class readmission label")
    axes[0].set_ylabel("Encounters")

    y = feats[TARGET].to_numpy()
    axes[1].bar(["not readmitted (<30d)", "readmitted (<30d)"],
                [(1 - y.mean()) * 100, y.mean() * 100],
                color=[PALETTE["blue"], PALETTE["red"]])
    for i, v in enumerate([(1 - y.mean()) * 100, y.mean() * 100]):
        axes[1].text(i, v, f"{v:.1f}%", ha="center", va="bottom", fontsize=9)
    axes[1].set_title("Binary target used for modelling")
    axes[1].set_ylabel("Share of encounters (%)")
    save(fig, "eda_target_distribution")

    # ------------------------------------------------------------------ #
    # 3. 缺失值
    # ------------------------------------------------------------------ #
    miss = raw.isna().mean().sort_values(ascending=False)
    miss = miss[miss > 0]
    fig, ax = new_fig(1, 1, figsize=(7.5, 4.2))
    ax.barh(miss.index[::-1][:14], miss.values[::-1][:14] * 100, color=PALETTE["orange"])
    ax.set_xlabel("Missing rate (%)")
    ax.set_title("Missing rate of raw fields (after mapping '?' to NaN)")
    for i, v in enumerate(miss.values[::-1][:14] * 100):
        ax.text(v, i, f" {v:.1f}%", va="center", fontsize=8)
    save(fig, "eda_missingness")

    # ------------------------------------------------------------------ #
    # 4. 每位患者的住院次数（分组划分的动机）
    # ------------------------------------------------------------------ #
    per_patient = cleaned.groupby("patient_nbr").size()
    fig, ax = new_fig(1, 1, figsize=(6.4, 3.9))
    counts = per_patient.value_counts().sort_index()
    ax.bar(counts.index[:15], counts.values[:15], color=PALETTE["teal"])
    ax.set_yscale("log")
    ax.set_xlabel("Number of encounters per patient")
    ax.set_ylabel("Number of patients (log scale)")
    share = (per_patient > 1).mean()
    ax.set_title(f"Encounters per patient: {share * 100:.1f}% of patients appear >1 time")
    save(fig, "eda_encounters_per_patient")

    # ------------------------------------------------------------------ #
    # 5. 关键字段的再入院率
    # ------------------------------------------------------------------ #
    panels = [
        ("age_range", "Age bucket", None),
        ("discharge_disposition", "Discharge disposition", None),
        ("insulin", "Insulin status", None),
        ("number_inpatient", "Prior inpatient visits", "n_inpatient"),
    ]
    fig, axes = new_fig(2, 2, figsize=(11, 7.2))
    rows = []
    for ax, (col, title, alias) in zip(axes.ravel(), panels):
        if col == "number_inpatient":
            binned = pd.cut(feats[col], bins=[-1, 0, 1, 2, 4, 100],
                            labels=["0", "1", "2", "3-4", "5+"])
            grp = feats.groupby(binned, observed=False)[TARGET].agg(["mean", "size"])
        else:
            grp = feats.groupby(col)[TARGET].agg(["mean", "size"])
            grp = grp.sort_values("mean")
        ax.bar(grp.index.astype(str), grp["mean"] * 100, color=PALETTE["blue"], alpha=0.85)
        ax.axhline(y.mean() * 100, color=PALETTE["red"], linestyle="--", linewidth=1.2,
                   label=f"overall {y.mean() * 100:.1f}%")
        ax.set_title(f"<30-day readmission rate by {title}")
        ax.set_ylabel("Readmission rate (%)")
        ax.tick_params(axis="x", labelrotation=35)
        ax.legend()
        for idx, (m, n) in grp.iterrows():
            rows.append({"field": col, "level": str(idx), "rate": float(m), "n": int(n)})
    save(fig, "eda_readmission_by_feature")
    pd.DataFrame(rows).to_csv(TABLES / "table_eda_readmission_by_group.csv", index=False)

    # ------------------------------------------------------------------ #
    # 6. 数值特征分布
    # ------------------------------------------------------------------ #
    cols = ["time_in_hospital", "num_lab_procedures", "num_medications",
            "number_diagnoses", "number_inpatient", "num_procedures"]
    fig, axes = new_fig(2, 3, figsize=(12, 6.4))
    for ax, c in zip(axes.ravel(), cols):
        ax.hist(feats[c], bins=40, color=PALETTE["purple"], alpha=0.85)
        ax.set_title(c)
        ax.set_yscale("log")
    save(fig, "eda_numeric_distributions")

    # ------------------------------------------------------------------ #
    # 7. 数值特征按类别的均值差异 + 汇总表
    # ------------------------------------------------------------------ #
    summary = []
    for c in NUMERIC_FEATURES:
        a = feats.loc[feats[TARGET] == 1, c]
        b = feats.loc[feats[TARGET] == 0, c]
        pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
        summary.append({
            "feature": c,
            "mean_readmitted": a.mean(),
            "mean_not": b.mean(),
            "std_all": feats[c].std(),
            "cohens_d": (a.mean() - b.mean()) / pooled if pooled > 0 else 0.0,
            "min": feats[c].min(),
            "max": feats[c].max(),
        })
    summ = pd.DataFrame(summary).sort_values("cohens_d", key=np.abs, ascending=False)
    summ.to_csv(TABLES / "table_eda_numeric_summary.csv", index=False)
    print("\n[effect size] 按 |Cohen's d| 排序的前 8 个数值特征：")
    print(summ.head(8).to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # 相关性热图（数值特征 + 目标）
    corr_cols = NUMERIC_FEATURES + [TARGET]
    corr = feats[corr_cols].corr(numeric_only=True)
    fig, ax = new_fig(1, 1, figsize=(8.4, 7.2))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr_cols)))
    ax.set_xticklabels(corr_cols, rotation=90, fontsize=7)
    ax.set_yticks(range(len(corr_cols)))
    ax.set_yticklabels(corr_cols, fontsize=7)
    ax.set_title("Correlation matrix (numeric features + target)")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046)
    save(fig, "eda_correlation")

    # ------------------------------------------------------------------ #
    # 8. 类别不平衡定量描述
    # ------------------------------------------------------------------ #
    print(f"\n[imbalance] 正类比例 = {y.mean():.4f}，负正比 = {(1 - y.mean()) / y.mean():.2f}:1")
    print("[done] EDA 完成")


if __name__ == "__main__":
    main()
