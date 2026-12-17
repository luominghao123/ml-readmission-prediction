"""步骤 5：模型对比与统计检验。

产出：
    results/tables/table_model_comparison.csv     主对比表（含 bootstrap 置信区间）
    results/tables/table_delong_vs_best.csv       DeLong 检验：最佳模型 vs 其他
    results/tables/table_cv_significance.csv      Nadeau-Bengio 校正 t 检验（CV 折配对）
    results/tables/table_learning_curve.csv       样本量-性能学习曲线
    results/figures/model_roc.png / model_pr.png / model_metric_bars.png
    results/figures/model_cv_vs_test.png / model_learning_curve.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (DATA_PROCESSED, FIGURES, N_BOOTSTRAP, PREDICTIONS, RESULTS,  # noqa: E402
                        SEED, TABLES, TARGET, TARGET_SPECIFICITY)
from src.data_pipeline import make_design  # noqa: E402
from src.ml import metrics as M  # noqa: E402
from src.ml import validation as V  # noqa: E402
from src.models import MODEL_LABELS  # noqa: E402
from src.viz import COLORS, PALETTE, new_fig, save  # noqa: E402

MODEL_ORDER = ["prior", "gnb", "logreg_l2", "logreg_l1", "logreg_balanced",
               "dtree", "rf", "gbdt", "gbdt_balanced", "mlp"]
SHORT = {"prior": "Prior", "gnb": "GNB", "logreg_l2": "LogReg-L2", "logreg_l1": "LogReg-L1",
         "logreg_balanced": "LogReg-Bal", "dtree": "Tree", "rf": "RF",
         "gbdt": "HistGBDT", "gbdt_balanced": "HistGBDT-Bal", "mlp": "MLP-Emb"}


def main():
    feats = pd.read_csv(DATA_PROCESSED / "features.csv.gz", low_memory=False)
    sp = np.load(DATA_PROCESSED / "splits.npz")
    tr, te = sp["train_idx"], sp["test_idx"]
    y = feats[TARGET].to_numpy()
    y_tr, y_te = y[tr], y[te]

    available = [m for m in MODEL_ORDER if (PREDICTIONS / f"{m}_test.npy").exists()]
    print(f"[load] 可用模型：{available}")
    test_preds = {m: np.load(PREDICTIONS / f"{m}_test.npy") for m in available}
    oof_preds = {m: np.load(PREDICTIONS / f"{m}_oof.npy") for m in available}

    # ------------------------------------------------------------------ #
    # 1. 主对比表（测试集 + 交叉验证）
    # ------------------------------------------------------------------ #
    rows = []
    for m in available:
        p = test_preds[m]
        thr = M.threshold_for_specificity(y_te, p, TARGET_SPECIFICITY)
        s = M.summary_metrics(y_te, p, threshold=thr, target_specificity=TARGET_SPECIFICITY)
        ci_auc = V.bootstrap_ci(y_te, p, M.auroc, n_boot=N_BOOTSTRAP, seed=SEED)
        ci_ap = V.bootstrap_ci(y_te, p, M.auprc, n_boot=N_BOOTSTRAP, seed=SEED)
        rows.append({
            "model": m,
            "label": MODEL_LABELS.get(m, m),
            "cv_auroc": M.auroc(y_tr, oof_preds[m]),
            "test_auroc": s["auroc"],
            "auroc_ci_lo": ci_auc["lo"], "auroc_ci_hi": ci_auc["hi"],
            "test_auprc": s["auprc"],
            "auprc_ci_lo": ci_ap["lo"], "auprc_ci_hi": ci_ap["hi"],
            "brier": s["brier"], "log_loss": s["log_loss"], "ece": s["ece"],
            f"sens@spec{int(TARGET_SPECIFICITY * 100)}": s[f"sensitivity@spec{int(TARGET_SPECIFICITY * 100)}"],
            "calibration_slope": s["calibration_slope"],
            "calibration_intercept": s["calibration_intercept"],
            "thr_at_spec": s["threshold"],
            "precision_at_thr": s["thr_precision"],
            "recall_at_thr": s["thr_recall"],
            "f1_at_thr": s["thr_f1"],
        })
    comp = pd.DataFrame(rows).sort_values("test_auroc", ascending=False)
    comp.to_csv(TABLES / "table_model_comparison.csv", index=False)

    # 用同一次重算的指标同步训练日志表（保证两份表格数字一致）
    log_path = TABLES / "table_training_log.csv"
    if log_path.exists():
        log = pd.read_csv(log_path)
        ref = comp.set_index("model")
        for col, src in (("test_auroc", "test_auroc"), ("test_auprc", "test_auprc"),
                         ("test_brier", "brier")):
            if col in log.columns:
                log[col] = [float(ref.loc[m, src]) if m in ref.index else v
                            for m, v in zip(log["model"], log[col])]
        log.to_csv(log_path, index=False)
    print("\n=== 测试集主对比表（按 AUROC 排序）===")
    show = comp[["model", "cv_auroc", "test_auroc", "auroc_ci_lo", "auroc_ci_hi",
                 "test_auprc", "brier", "ece"]].copy()
    print(show.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    best = comp.iloc[0]["model"]
    print(f"[best] 测试集 AUROC 最高：{best}")

    # ------------------------------------------------------------------ #
    # 2. 显著性检验
    # ------------------------------------------------------------------ #
    delong_rows = []
    for m in available:
        if m == best:
            continue
        r = V.delong_test(y_te, test_preds[best], test_preds[m])
        r.update({"model_a": best, "model_b": m})
        delong_rows.append(r)
    delong = pd.DataFrame(delong_rows).sort_values("p_value")
    delong["p_value_bonferroni"] = np.minimum(delong["p_value"] * len(delong), 1.0)
    delong.to_csv(TABLES / "table_delong_vs_best.csv", index=False)

    with open(PREDICTIONS / "_fold_scores.json", encoding="utf-8") as f:
        fold_scores = json.load(f)
    n_train_cv = int(0.8 * len(tr))
    n_val_cv = len(tr) - n_train_cv
    nb_rows = []
    for m in available:
        if m == best or m not in fold_scores:
            continue
        r = V.nadeau_bengio_test(np.array(fold_scores[best]["fold_auroc"]),
                                 np.array(fold_scores[m]["fold_auroc"]),
                                 n_train_cv, n_val_cv)
        r.update({"model_a": best, "model_b": m})
        nb_rows.append(r)
    nb = pd.DataFrame(nb_rows).sort_values("p_value")
    nb.to_csv(TABLES / "table_cv_significance.csv", index=False)
    print("\n=== DeLong 检验（最佳模型 vs 其他，测试集）===")
    print(delong[["model_b", "auc_a", "auc_b", "z", "p_value", "p_value_bonferroni"]]
          .to_string(index=False, float_format=lambda v: f"{v:.5f}"))

    # ------------------------------------------------------------------ #
    # 3. ROC / PR 曲线
    # ------------------------------------------------------------------ #
    fig, ax = new_fig(1, 1, figsize=(6.0, 5.4))
    for i, m in enumerate(available):
        fpr, tpr, _ = M.roc_curve(y_te, test_preds[m])
        ax.plot(fpr, tpr, color=COLORS[i % len(COLORS)], linewidth=1.8,
                label=f"{SHORT.get(m, m)} (AUC={M.auroc(y_te, test_preds[m]):.3f})")
    ax.plot([0, 1], [0, 1], color=PALETTE["grey"], linestyle="--", linewidth=1)
    ax.set_xlabel("False positive rate (1 - specificity)")
    ax.set_ylabel("True positive rate (sensitivity)")
    ax.set_title("ROC curves on the held-out test set (patient-grouped split)")
    ax.legend(loc="lower right")
    save(fig, "model_roc")

    fig, ax = new_fig(1, 1, figsize=(6.0, 5.4))
    for i, m in enumerate(available):
        rec, prec, _ = M.pr_curve(y_te, test_preds[m])
        ax.plot(rec, prec, color=COLORS[i % len(COLORS)], linewidth=1.8,
                label=f"{SHORT.get(m, m)} (AP={M.auprc(y_te, test_preds[m]):.3f})")
    ax.axhline(y_te.mean(), color=PALETTE["grey"], linestyle="--", linewidth=1)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall curves on the held-out test set")
    ax.legend(loc="upper right")
    save(fig, "model_pr")

    # ------------------------------------------------------------------ #
    # 4. 指标柱状图 + CV/测试一致性
    # ------------------------------------------------------------------ #
    metrics_to_plot = [("test_auroc", "AUROC"), ("test_auprc", "AUPRC"),
                       ("brier", "Brier score (lower is better)"),
                       (f"sens@spec{int(TARGET_SPECIFICITY * 100)}",
                        f"Sensitivity @ specificity {int(TARGET_SPECIFICITY * 100)}%")]
    fig, axes = new_fig(2, 2, figsize=(11.5, 7.6))
    order = list(comp["model"])
    for ax, (col, title) in zip(axes.ravel(), metrics_to_plot):
        vals = comp.set_index("model").loc[order, col]
        ax.bar([SHORT.get(m, m) for m in order], vals.values, color=PALETTE["blue"], alpha=0.85)
        ax.set_title(title)
        ax.tick_params(axis="x", labelrotation=40)
        for i, v in enumerate(vals.values):
            ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=7)
        if col == "brier":
            ax.axhline(y_te.mean() * (1 - y_te.mean()), color=PALETTE["grey"],
                       linestyle="--", linewidth=1, label="predict prevalence")
            ax.legend()
    save(fig, "model_metric_bars")

    fig, ax = new_fig(1, 1, figsize=(6.6, 5.4))
    x = np.arange(len(order))
    ax.plot(x, comp.set_index("model").loc[order, "cv_auroc"], "o-",
            color=PALETTE["blue"], label="5-fold grouped CV (train only)")
    ax.plot(x, comp.set_index("model").loc[order, "test_auroc"], "s--",
            color=PALETTE["orange"], label="held-out test set")
    ax.fill_between(x, comp.set_index("model").loc[order, "auroc_ci_lo"],
                    comp.set_index("model").loc[order, "auroc_ci_hi"],
                    color=PALETTE["orange"], alpha=0.15, label="test 95% bootstrap CI")
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT.get(m, m) for m in order], rotation=40)
    ax.set_ylabel("AUROC")
    ax.set_title("Cross-validated vs held-out performance")
    ax.legend()
    save(fig, "model_cv_vs_test")

    # ------------------------------------------------------------------ #
    # 5. 学习曲线（样本复杂度）—— 用 --skip-lc 可跳过（耗时约 10 分钟）
    # ------------------------------------------------------------------ #
    if "--skip-lc" in sys.argv:
        print("[skip] 跳过学习曲线（--skip-lc）")
        print("[done] 模型对比完成")
        return
    from src.models import MODEL_FACTORIES  # noqa: E402

    design, _ = make_design(feats, tr)
    X, y_all = design["X"], design["y"]
    X_tr, X_te = X[tr], X[te]
    groups_tr = design["groups"][tr]
    rng = np.random.default_rng(SEED)
    from src.ml.gbdt import HistGradientBoostingClassifier

    gbdt_path = RESULTS / "best_gbdt_params.json"
    gbdt_params = (json.load(open(gbdt_path, encoding="utf-8"))["best_params"]
                   if gbdt_path.exists() else {})
    sizes = [2000, 5000, 10000, 20000, len(tr)]
    lc_rows = []
    for model_name in ("logreg_l2", "gbdt"):
        for n_sub in sizes:
            aucs_fit = []
            for rep in range(2 if n_sub < len(tr) else 1):
                if n_sub >= len(tr):
                    idx = np.arange(len(tr))
                else:
                    g = np.random.default_rng(SEED + rep)
                    idx = g.choice(len(tr), size=n_sub, replace=False)
                model = (MODEL_FACTORIES[model_name](seed=SEED + rep)
                         if model_name != "gbdt"
                         else HistGradientBoostingClassifier(random_state=SEED + rep,
                                                             **gbdt_params))
                model.fit(X_tr[idx], y_tr[idx])
                p = model.predict_proba(X_te)[:, 1]
                aucs_fit.append(M.auroc(y_te, p))
            lc_rows.append({"model": model_name, "n_train": int(n_sub),
                            "test_auroc_mean": float(np.mean(aucs_fit)),
                            "test_auroc_std": float(np.std(aucs_fit, ddof=1)) if len(aucs_fit) > 1 else 0.0})
            print(f"  [learning curve] {model_name} n={n_sub}: "
                  f"AUROC={lc_rows[-1]['test_auroc_mean']:.4f}")
    lc = pd.DataFrame(lc_rows)
    lc.to_csv(TABLES / "table_learning_curve.csv", index=False)

    fig, ax = new_fig(1, 1, figsize=(6.2, 4.4))
    for i, m in enumerate(lc["model"].unique()):
        sub = lc[lc["model"] == m]
        ax.plot(sub["n_train"], sub["test_auroc_mean"], "o-", color=COLORS[i],
                label=MODEL_LABELS.get(m, m))
        ax.fill_between(sub["n_train"], sub["test_auroc_mean"] - sub["test_auroc_std"],
                        sub["test_auroc_mean"] + sub["test_auroc_std"],
                        color=COLORS[i], alpha=0.15)
    ax.set_xscale("log")
    ax.set_xlabel("Number of training encounters (log scale)")
    ax.set_ylabel("Test AUROC")
    ax.set_title("Learning curves")
    ax.legend()
    save(fig, "model_learning_curve")
    print("[done] 模型对比完成")


if __name__ == "__main__":
    main()
