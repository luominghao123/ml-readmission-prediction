"""步骤 6：可解释性分析（模型无关）。

做的事：
1. 分组置换重要性（同一原始特征的 one-hot 列作为一个整体置换）——4 个模型族对比
2. 按特征家族汇总的重要性（利用率/住院本身/用药/诊断/检验/人口学/出院去向/专科）
3. 不同模型族重要性排序的一致性（Spearman / Kendall）
4. 部分依赖 (PDP) + ICE 曲线
5. 分组蒙特卡洛 Shapley 值（全局重要性 + 两个患者个案解释）
6. 蒸馏线性代理模型的带符号系数

产出见 results/tables/table_importance_*.csv 与 results/figures/interp_*.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DATA_PROCESSED, MODELS, PREDICTIONS, SEED, TABLES, TARGET  # noqa: E402
from src.data_pipeline import FEATURE_FAMILIES, make_design  # noqa: E402
from src.ml import metrics as M  # noqa: E402
from src.ml.interpret import (distil_to_linear, monte_carlo_shapley,  # noqa: E402
                              partial_dependence, permutation_importance,
                              rank_agreement)
from src.viz import COLORS, PALETTE, new_fig, save  # noqa: E402

MODELS_TO_EXPLAIN = ["gbdt", "rf", "logreg_l2", "mlp"]
N_PERM_ROWS = 10000
N_REPEATS = 3


def feature_groups(feature_names: list[str]) -> dict[str, list[int]]:
    """把 one-hot 列还原为"原始特征组"。"""
    groups: dict[str, list[int]] = {}
    for i, name in enumerate(feature_names):
        parent = name.split("=")[0] if "=" in name else name
        groups.setdefault(parent, []).append(i)
    return groups


def main():
    feats = pd.read_csv(DATA_PROCESSED / "features.csv.gz", low_memory=False)
    sp = np.load(DATA_PROCESSED / "splits.npz")
    tr, te = sp["train_idx"], sp["test_idx"]
    design, _ = make_design(feats, tr)
    X, y = design["X"], design["y"]
    names = design["feature_names"]
    y_te = y[te]
    groups = feature_groups(names)
    numeric_cols = [i for i, n in enumerate(names) if "=" not in n]
    col_of = {n: i for i, n in enumerate(names)}

    rng = np.random.default_rng(SEED)
    perm_rows = rng.choice(len(te), size=min(N_PERM_ROWS, len(te)), replace=False)
    X_perm, y_perm = X[te][perm_rows], y_te[perm_rows]
    print(f"[setup] 置换重要性用测试集子样本 {X_perm.shape}，{len(groups)} 个特征组")

    # ------------------------------------------------------------------ #
    # 1. 分组置换重要性（多模型）
    # ------------------------------------------------------------------ #
    models = {}
    perm_tables = []
    for m in MODELS_TO_EXPLAIN:
        path = MODELS / f"{m}.joblib"
        if not path.exists():
            print(f"[skip] 缺少模型文件 {path}")
            continue
        model = joblib.load(path)
        models[m] = model
        res = permutation_importance(model, X_perm, y_perm, metric_fn=M.auroc,
                                     n_repeats=N_REPEATS, seed=SEED, groups=groups)
        rows = [{"model": m, "feature": k, "auroc_drop_mean": v["mean"],
                 "auroc_drop_std": v["std"], "base_auroc": v["base"]}
                for k, v in res.items()]
        tbl = pd.DataFrame(rows).sort_values("auroc_drop_mean", ascending=False)
        perm_tables.append(tbl)
        print(f"[perm] {m}: 基础 AUROC={list(res.values())[0]['base']:.4f}, "
              f"最重要特征前 3 = {tbl['feature'].head(3).tolist()}")

    perm = pd.concat(perm_tables, ignore_index=True)
    perm.to_csv(TABLES / "table_permutation_importance.csv", index=False)

    # ------------------------------------------------------------------ #
    # 2. 特征家族重要性 + 排序一致性
    # ------------------------------------------------------------------ #
    fam_rows = []
    for m, sub in perm.groupby("model"):
        agg = {"model": m}
        for fam, cols in FEATURE_FAMILIES.items():
            agg[fam] = float(sub[sub["feature"].isin(cols)]["auroc_drop_mean"].sum())
        fam_rows.append(agg)
    fam = pd.DataFrame(fam_rows)
    fam.to_csv(TABLES / "table_importance_by_family.csv", index=False)

    fig, ax = new_fig(1, 1, figsize=(8.6, 4.4))
    fam_cols = list(FEATURE_FAMILIES)
    width = 0.8 / max(len(fam), 1)
    for i, (_, row) in enumerate(fam.iterrows()):
        ax.bar(np.arange(len(fam_cols)) + i * width, [row[c] for c in fam_cols],
               width=width, label=row["model"], color=COLORS[i % len(COLORS)])
    ax.set_xticks(np.arange(len(fam_cols)) + 0.4 - width / 2)
    ax.set_xticklabels(fam_cols, rotation=25)
    ax.set_ylabel("AUROC drop when permuted")
    ax.set_title("Permutation importance aggregated by feature family")
    ax.legend()
    save(fig, "interp_family_importance")

    # 模型间排序一致性
    rank_rows = []
    piv = perm.pivot_table(index="feature", columns="model", values="auroc_drop_mean")
    ms = list(piv.columns)
    for i in range(len(ms)):
        for j in range(i + 1, len(ms)):
            ra = piv[ms[i]].dropna().to_dict()
            rb = piv[ms[j]].dropna().to_dict()
            agree = rank_agreement(ra, rb)
            agree.update({"model_a": ms[i], "model_b": ms[j]})
            rank_rows.append(agree)
    pd.DataFrame(rank_rows).to_csv(TABLES / "table_importance_rank_agreement.csv",
                                   index=False)
    print("[agreement]\n", pd.DataFrame(rank_rows).to_string(index=False))

    # 最重要特征对比图
    top_feats = (perm.groupby("feature")["auroc_drop_mean"].max()
                 .sort_values(ascending=False).head(14).index.tolist())
    fig, ax = new_fig(1, 1, figsize=(8.0, 5.4))
    ypos = np.arange(len(top_feats))[::-1]
    for i, m in enumerate(ms):
        sub = perm[perm["model"] == m].set_index("feature")
        vals = [float(sub.loc[f, "auroc_drop_mean"]) if f in sub.index else 0.0
                for f in top_feats]
        ax.barh(ypos + (i - (len(ms) - 1) / 2) * 0.2, vals, height=0.2, label=m,
                color=COLORS[i % len(COLORS)])
    ax.set_yticks(ypos)
    ax.set_yticklabels(top_feats)
    ax.set_xlabel("AUROC drop when permuted")
    ax.set_title("Top permutation importances across model families")
    ax.legend()
    save(fig, "interp_top_importance")

    # ------------------------------------------------------------------ #
    # 3. PDP / ICE（GBDT）
    # ------------------------------------------------------------------ #
    gbdt = models.get("gbdt")
    if gbdt is not None:
        pdp_feats = ["number_inpatient", "time_in_hospital", "num_medications",
                     "number_diagnoses", "age_mid", "n_diabetes_drugs"]
        fig, axes = new_fig(2, 3, figsize=(12.5, 6.8))
        prob_fn = lambda Z: gbdt.predict_proba(Z)[:, 1]  # noqa: E731
        rows = []
        for ax, fname in zip(axes.ravel(), pdp_feats):
            j = col_of[fname]
            res = partial_dependence(prob_fn, X_perm, j, n_grid=15, ice_n=60, seed=SEED)
            for g, v in zip(res["grid"], res["pdp"]):
                rows.append({"feature": fname, "grid_value": float(g),
                             "mean_predicted_risk": float(v)})
            ax.plot(res["grid"], res["pdp"], "o-", color=PALETTE["blue"], linewidth=2,
                    label="PDP (average)")
            if "ice" in res:
                # ice 形状为 (n_ice, n_grid)，转置后 matplotlib 会画成多条曲线
                ax.plot(res["grid"], res["ice"].T, color=PALETTE["grey"], alpha=0.10,
                        linewidth=0.7)
            ax.axhline(y_te.mean(), color=PALETTE["red"], linestyle="--", linewidth=1,
                       label="base rate")
            ax.set_title(fname)
            ax.set_xlabel("feature value")
            ax.set_ylabel("predicted risk")
            ax.legend()
        save(fig, "interp_pdp_ice")
        pd.DataFrame(rows).to_csv(TABLES / "table_pdp_curves.csv", index=False)
        print("[pdp] 完成")

    # ------------------------------------------------------------------ #
    # 4. 分组蒙特卡洛 Shapley（GBDT）
    # ------------------------------------------------------------------ #
    if gbdt is not None:
        prob_fn = lambda Z: gbdt.predict_proba(Z)[:, 1]  # noqa: E731
        mc = monte_carlo_shapley(prob_fn, X_perm, n_background=50, n_permutations=20,
                                 n_explain=150, seed=SEED, groups=groups)
        shap_vals = mc["values"]
        glob = pd.DataFrame({
            "feature": mc["feature_names"],
            "mean_abs_shap": np.abs(shap_vals).mean(axis=0),
        }).sort_values("mean_abs_shap", ascending=False)
        glob.to_csv(TABLES / "table_shap_global.csv", index=False)
        np.save(PREDICTIONS / "gbdt_shap_values.npy", shap_vals)

        fig, ax = new_fig(1, 1, figsize=(7.4, 5.6))
        top = glob.head(14)
        ax.barh(top["feature"][::-1], top["mean_abs_shap"][::-1], color=PALETTE["teal"])
        ax.set_xlabel("mean |Shapley value| (probability scale)")
        ax.set_title(f"Global grouped Shapley importance (GBDT), base value "
                     f"{mc['base_value']:.3f}")
        save(fig, "interp_shap_global")

        # 个案解释：预测风险最高与最接近决策阈值各一位
        p_expl = prob_fn(mc["explained_X"])
        idx_high = int(np.argmax(p_expl))
        idx_near = int(np.argmin(np.abs(p_expl - 0.09)))
        fig, axes = new_fig(1, 2, figsize=(12, 4.6))
        for ax, idx, tag in zip(axes, (idx_high, idx_near), ("highest-risk", "near-threshold")):
            contrib = pd.Series(shap_vals[idx], index=mc["feature_names"])
            contrib = contrib.reindex(contrib.abs().sort_values(ascending=False).index)[:10]
            colors = [PALETTE["red"] if v > 0 else PALETTE["blue"] for v in contrib.values]
            ax.barh(contrib.index[::-1], contrib.values[::-1], color=colors[::-1])
            ax.axvline(0, color="black", linewidth=0.8)
            ax.set_title(f"{tag} patient: base {mc['base_value']:.3f} → "
                         f"pred {p_expl[idx]:.3f}")
            ax.set_xlabel("contribution to predicted risk")
        save(fig, "interp_shap_cases")
        print("[shap] 全局与个案解释完成")

    # ------------------------------------------------------------------ #
    # 5. 线性代理模型
    # ------------------------------------------------------------------ #
    if gbdt is not None:
        rows_sub = rng.choice(len(tr), size=min(20000, len(tr)), replace=False)
        aux = distil_to_linear(lambda Z: gbdt.predict_proba(Z)[:, 1], X[tr][rows_sub],
                               n_samples=20000, seed=SEED)
        coefs = pd.DataFrame({"feature": [f"col_{i}" for i in range(len(aux.coef_))],
                              "coef": aux.coef_})
        # one-hot 列名还原
        coefs["feature"] = names
        coefs["abs_coef"] = coefs["coef"].abs()
        coefs = coefs.sort_values("abs_coef", ascending=False)
        coefs.to_csv(TABLES / "table_surrogate_linear_coefs.csv", index=False)
        print("[surrogate] 前 10 个系数：")
        print(coefs.head(10)[["feature", "coef"]].to_string(index=False,
                                                            float_format=lambda v: f"{v:+.4f}"))
        fig, ax = new_fig(1, 1, figsize=(7.4, 5.4))
        top = coefs.head(14).iloc[::-1]
        ax.barh(top["feature"], top["coef"],
                color=[PALETTE["red"] if v > 0 else PALETTE["blue"] for v in top["coef"]])
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("standardised coefficient (positive = higher risk)")
        ax.set_title("Global surrogate linear model fitted to HistGBDT scores")
        save(fig, "interp_surrogate_coefs")

    print("[done] 可解释性分析完成")


if __name__ == "__main__":
    main()
