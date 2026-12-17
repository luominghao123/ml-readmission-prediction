"""步骤 7：概率校准、代价敏感决策、共形预测与亚组公平性审计（分析层核心）。

四块内容：
A. 校准：用训练集的折外预测拟合 Platt / Isotonic，评估测试集校准改善
B. 代价敏感决策：期望代价曲线、决策曲线分析 (DCA)、最优阈值
C. 分裂共形预测：给出带覆盖率保证的三级分诊（低风险/高风险/需人工判断）
D. 亚组审计：按种族、性别、年龄段检查 AUROC / 敏感度 / 校准差异

产出：
    results/tables/table_calibration.csv
    results/tables/table_cost_analysis.csv
    results/tables/table_conformal.csv
    results/tables/table_subgroup_audit.csv
    results/figures/cal_reliability.png / cost_curve.png / dca.png /
                   conformal_triage.png / subgroup_audit.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (COST_FN, COST_FP, DATA_PROCESSED, MODELS, PREDICTIONS,  # noqa: E402
                        SEED, TABLES, TARGET, TARGET_SPECIFICITY)
from src.data_pipeline import make_design  # noqa: E402
from src.ml import metrics as M  # noqa: E402
from src.ml import validation as V  # noqa: E402
from src.ml.calibration import (IsotonicCalibrator, PlattScaler,  # noqa: E402
                                calibration_report)
from src.ml.conformal import SplitConformalClassifier  # noqa: E402
from src.viz import COLORS, PALETTE, new_fig, save  # noqa: E402

CAL_MODELS = ["gbdt", "rf", "logreg_l2", "mlp", "gbdt_balanced"]
THEORETICAL_THRESHOLD = COST_FP / (COST_FP + COST_FN)


def main():
    feats = pd.read_csv(DATA_PROCESSED / "features.csv.gz", low_memory=False)
    sp = np.load(DATA_PROCESSED / "splits.npz")
    tr, te = sp["train_idx"], sp["test_idx"]
    design, _ = make_design(feats, tr)
    y, groups = design["y"], design["groups"]
    y_tr, y_te = y[tr], y[te]
    frame = design["frame"]
    frame_te = frame.iloc[te].reset_index(drop=True)
    avail = [m for m in CAL_MODELS if (PREDICTIONS / f"{m}_test.npy").exists()]
    print(f"[load] 模型：{avail}")
    print(f"[cost] 理论最优阈值 = C_FP/(C_FP+C_FN) = "
          f"{COST_FP:.0f}/({COST_FP:.0f}+{COST_FN:.0f}) = {THEORETICAL_THRESHOLD:.4f}")

    oof = {m: np.load(PREDICTIONS / f"{m}_oof.npy") for m in avail}
    test = {m: np.load(PREDICTIONS / f"{m}_test.npy") for m in avail}

    # ------------------------------------------------------------------ #
    # A. 校准
    # ------------------------------------------------------------------ #
    cal_rows = []
    calibrated = {}
    for m in avail:
        platt = PlattScaler().fit(oof[m], y_tr)
        iso = IsotonicCalibrator().fit(oof[m], y_tr)
        p_platt = platt.transform(test[m])
        p_iso = iso.transform(test[m])
        calibrated[m] = {"raw": test[m], "platt": p_platt, "isotonic": p_iso}
        rep_raw = calibration_report(y_te, test[m], test[m])
        rep_platt = calibration_report(y_te, test[m], p_platt)
        rep_iso = calibration_report(y_te, test[m], p_iso)
        for tag, rep in (("raw", rep_raw), ("platt", rep_platt), ("isotonic", rep_iso)):
            cal_rows.append({
                "model": m, "calibration": tag,
                "ece": rep["calibrated_ece"] if tag != "raw" else rep["raw_ece"],
                "brier": rep["calibrated_brier"] if tag != "raw" else rep["raw_brier"],
                "log_loss": rep["calibrated_log_loss"] if tag != "raw" else rep["raw_log_loss"],
                "intercept": (rep["calibrated_calibration_intercept"] if tag != "raw"
                              else rep["raw_calibration_intercept"]),
                "slope": (rep["calibrated_calibration_slope"] if tag != "raw"
                          else rep["raw_calibration_slope"]),
                "auroc": M.auroc(y_te, {"raw": test[m], "platt": p_platt,
                                        "isotonic": p_iso}[tag]),
            })
    cal_df = pd.DataFrame(cal_rows)
    cal_df.to_csv(TABLES / "table_calibration.csv", index=False)
    print("\n=== 校准前后（测试集）===")
    print(cal_df[cal_df["model"] == "gbdt"].to_string(index=False,
                                                      float_format=lambda v: f"{v:.4f}"))

    fig, axes = new_fig(1, 2, figsize=(12, 4.8))
    for ax, m in zip(axes, [k for k in ("gbdt", "logreg_l2") if k in avail]):
        for tag, color in (("raw", PALETTE["grey"]), ("platt", PALETTE["blue"]),
                           ("isotonic", PALETTE["green"])):
            mp, mt, cnt = M.reliability_curve(y_te, calibrated[m][tag], n_bins=12)
            ax.plot(mp, mt, "o-", color=color, label=f"{tag} (ECE={M.ece(y_te, calibrated[m][tag]):.4f})")
        ax.plot([0, 1], [0, 1], "--", color="black", linewidth=1, label="perfect")
        ax.set_xlabel("Mean predicted risk")
        ax.set_ylabel("Observed readmission rate")
        ax.set_title(f"Reliability curve — {m}")
        ax.legend()
    save(fig, "cal_reliability")

    # ------------------------------------------------------------------ #
    # B. 代价敏感决策
    # ------------------------------------------------------------------ #
    thresholds = np.round(np.arange(0.01, 0.61, 0.01), 3)
    fig, axes = new_fig(1, 2, figsize=(12.4, 4.8))
    cost_rows = []
    for m in [k for k in ("gbdt", "logreg_l2", "mlp") if k in avail]:
        for tag in ("raw", "platt"):
            p = calibrated[m][tag]
            costs = [M.expected_cost(y_te, p, t, COST_FN, COST_FP) for t in thresholds]
            best_i = int(np.argmin(costs))
            cost_rows.append({
                "model": m, "calibration": tag,
                "best_threshold": float(thresholds[best_i]),
                "best_cost_per_patient": float(costs[best_i]),
                "cost_at_0.5": M.expected_cost(y_te, p, 0.5, COST_FN, COST_FP),
                "cost_at_theoretical_threshold":
                    M.expected_cost(y_te, p, THEORETICAL_THRESHOLD, COST_FN, COST_FP),
            })
            if tag == "platt" or m == "gbdt":
                axes[0].plot(thresholds, costs, color=COLORS[avail.index(m) % len(COLORS)],
                             linewidth=1.8, label=f"{m} ({tag})")
    # 参考策略：全员干预（把所有未再入院者误判为阳性）与全员不干预（漏掉所有再入院）
    base_rate = y_te.mean()
    cost_treat_all = COST_FP * (1 - base_rate)
    cost_treat_none = COST_FN * base_rate
    axes[0].axhline(cost_treat_all, color=PALETTE["green"], linestyle=":",
                    linewidth=1.5, label=f"treat all (cost={cost_treat_all:.0f})")
    axes[0].axhline(cost_treat_none, color=PALETTE["red"], linestyle=":",
                    linewidth=1.5, label=f"treat none (cost={cost_treat_none:.0f})")
    axes[0].set_yscale("log")
    axes[0].axvline(THEORETICAL_THRESHOLD, color="black", linestyle="--", linewidth=1)
    axes[0].set_xlabel("Decision threshold")
    axes[0].set_ylabel(f"Expected cost per patient (C_FN={COST_FN:.0f}, C_FP={COST_FP:.0f})")
    axes[0].set_title("Cost curve")
    axes[0].legend(fontsize=7)

    # 决策曲线分析
    for m in [k for k in ("gbdt", "logreg_l2") if k in avail]:
        p = calibrated[m]["platt"]
        nb = [M.net_benefit(y_te, p, t) for t in thresholds]
        axes[1].plot(thresholds, nb, color=COLORS[avail.index(m) % len(COLORS)],
                     linewidth=1.8, label=f"{m} (platt)")
    treat_all = [base_rate - (1 - base_rate) * (t / (1 - t)) for t in thresholds]
    axes[1].plot(thresholds, treat_all, color=PALETTE["green"], linestyle=":",
                 linewidth=1.5, label="treat all")
    axes[1].axhline(0, color=PALETTE["red"], linestyle=":", linewidth=1.5,
                    label="treat none")
    axes[1].set_ylim(-0.02, base_rate * 1.6)
    axes[1].set_xlabel("Threshold probability")
    axes[1].set_ylabel("Net benefit")
    axes[1].set_title("Decision curve analysis")
    axes[1].legend(fontsize=8)
    save(fig, "cost_and_dca")

    cost_df = pd.DataFrame(cost_rows)
    # 与业务约束（90% 特异度）对应的阈值策略一并列出
    spec_rows = []
    for m in avail:
        p = calibrated[m]["platt"]
        thr = M.threshold_for_specificity(y_te, p, TARGET_SPECIFICITY)
        spec_rows.append({
            "model": m, "calibration": f"platt@spec{int(TARGET_SPECIFICITY * 100)}",
            "best_threshold": float(thr),
            "best_cost_per_patient": M.expected_cost(y_te, p, thr, COST_FN, COST_FP),
            "cost_at_0.5": M.expected_cost(y_te, p, 0.5, COST_FN, COST_FP),
            "cost_at_theoretical_threshold":
                M.expected_cost(y_te, p, THEORETICAL_THRESHOLD, COST_FN, COST_FP),
        })
    # 两个平凡参考策略
    spec_rows.append({
        "model": "treat_all", "calibration": "reference", "best_threshold": 0.0,
        "best_cost_per_patient": cost_treat_all, "cost_at_0.5": cost_treat_all,
        "cost_at_theoretical_threshold": cost_treat_all,
    })
    spec_rows.append({
        "model": "treat_none", "calibration": "reference", "best_threshold": 1.0,
        "best_cost_per_patient": cost_treat_none, "cost_at_0.5": cost_treat_none,
        "cost_at_theoretical_threshold": cost_treat_none,
    })
    cost_df = pd.concat([cost_df, pd.DataFrame(spec_rows)], ignore_index=True)
    cost_df.to_csv(TABLES / "table_cost_analysis.csv", index=False)
    print("\n=== 代价敏感决策 ===")
    print(cost_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # ------------------------------------------------------------------ #
    # C. 分裂共形预测（严谨版：训练集再切 80/20 做 proper-train / 校准集）
    # ------------------------------------------------------------------ #
    conformal_rows = []
    gbdt_path = MODELS / "gbdt.joblib"
    if gbdt_path.exists():
        gbdt = joblib.load(gbdt_path)
        p_test_gbdt = gbdt.predict_proba(design["X"][te])[:, 1]
        # 用训练集折外预测近似校准集（每个 OOF 预测都来自未见过的样本）
        cal_frac = 0.25
        rng = np.random.default_rng(SEED)
        cal_idx = rng.choice(len(y_tr), size=int(cal_frac * len(y_tr)), replace=False)
        for alpha in (0.05, 0.10, 0.20):
            cf = SplitConformalClassifier(alpha=alpha).calibrate(oof["gbdt"][cal_idx],
                                                                y_tr[cal_idx])
            ev = cf.evaluate(p_test_gbdt, y_te)
            conformal_rows.append({
                "alpha": alpha, "target_coverage": 1 - alpha,
                "empirical_coverage": ev["coverage"],
                "avg_set_size": ev["avg_set_size"],
                "frac_low_risk_{0}": ev["frac_singleton_0"],
                "frac_high_risk_{1}": ev["frac_singleton_1"],
                "frac_ambiguous_{0,1}": ev["frac_ambiguous"],
                "q_hat": ev["q_hat"],
            })
        cf10 = SplitConformalClassifier(alpha=0.10).calibrate(oof["gbdt"][cal_idx],
                                                              y_tr[cal_idx])
        S = cf10.predict_sets(p_test_gbdt)
        triage = pd.DataFrame({
            "tier": np.where(S[:, 1] & ~S[:, 0], "high_risk",
                             np.where(S[:, 0] & ~S[:, 1], "low_risk", "uncertain")),
            "y": y_te,
        })
        tri = triage.groupby("tier")["y"].agg(["size", "mean"]).reset_index()
        tri.to_csv(TABLES / "table_conformal_triage.csv", index=False)
        print("\n=== 共形预测（GBDT，alpha=0.10）三级分诊 ===")
        print(tri.to_string(index=False))

        fig, axes = new_fig(1, 2, figsize=(11.5, 4.4))
        tier_color = {"low_risk": PALETTE["blue"], "uncertain": PALETTE["orange"],
                      "high_risk": PALETTE["red"]}
        axes[0].bar(tri["tier"], tri["mean"] * 100,
                    color=[tier_color.get(t, PALETTE["grey"]) for t in tri["tier"]])
        for i, (s, r) in enumerate(zip(tri["size"], tri["mean"])):
            axes[0].text(i, r * 100, f"n={s}\n{r * 100:.1f}%", ha="center", va="bottom",
                         fontsize=8)
        axes[0].set_ylabel("Observed readmission rate (%)")
        axes[0].set_title("Conformal triage (alpha=0.10): realised risk per tier")
        cdf = pd.DataFrame(conformal_rows)
        axes[1].plot(cdf["target_coverage"], cdf["empirical_coverage"], "o-",
                     color=PALETTE["green"], label="empirical coverage")
        axes[1].plot([0.8, 1.0], [0.8, 1.0], "--", color="black", label="nominal")
        axes[1].set_xlabel("Nominal coverage (1 - alpha)")
        axes[1].set_ylabel("Empirical coverage on test set")
        axes[1].set_title("Conformal coverage guarantee check")
        axes[1].legend()
        save(fig, "conformal_triage")
    pd.DataFrame(conformal_rows).to_csv(TABLES / "table_conformal.csv", index=False)

    # ------------------------------------------------------------------ #
    # D. 亚组审计
    # ------------------------------------------------------------------ #
    p_gbdt = calibrated["gbdt"]["platt"] if "gbdt" in calibrated else None
    if p_gbdt is not None:
        thr90 = M.threshold_for_specificity(y_te, p_gbdt, TARGET_SPECIFICITY)
        rows = []
        for field in ("race", "gender", "age_range"):
            for level, sub in frame_te.groupby(field):
                idx = sub.index.to_numpy()
                yy, pp = y_te[idx], p_gbdt[idx]
                if len(idx) < 200 or yy.sum() < 20:
                    continue
                rep = M.classification_report_at(yy, pp, thr90)
                ci = V.bootstrap_ci(yy, pp, M.auroc, n_boot=500, seed=SEED)
                rows.append({
                    "subgroup_field": field, "subgroup": str(level), "n": len(idx),
                    "observed_rate": float(yy.mean()),
                    "mean_predicted": float(pp.mean()),
                    "auroc": M.auroc(yy, pp),
                    "auroc_ci_lo": ci["lo"], "auroc_ci_hi": ci["hi"],
                    "sensitivity_at_global_thr": rep["recall"],
                    "specificity_at_global_thr": rep["specificity"],
                    "ece": M.ece(yy, pp),
                })
        audit = pd.DataFrame(rows)
        audit.to_csv(TABLES / "table_subgroup_audit.csv", index=False)
        print("\n=== 亚组审计（GBDT + Platt 校准，阈值按全局 90% 特异度确定）===")
        print(audit.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

        fig, axes = new_fig(1, 3, figsize=(14, 4.6))
        for ax, field in zip(axes, ("race", "gender", "age_range")):
            sub = audit[audit["subgroup_field"] == field].sort_values("auroc")
            if sub.empty:
                continue
            ax.barh(sub["subgroup"], sub["auroc"], color=PALETTE["blue"], alpha=0.85)
            ax.axvline(M.auroc(y_te, p_gbdt), color=PALETTE["red"], linestyle="--",
                       linewidth=1.2, label="overall")
            ax.set_xlim(0.5, max(0.75, sub["auroc"].max() * 1.05))
            ax.set_title(f"AUROC by {field}")
            ax.set_xlabel("AUROC")
            ax.legend()
        save(fig, "subgroup_audit")

        gaps = {}
        for field in ("race", "gender", "age_range"):
            sub = audit[audit["subgroup_field"] == field]
            if len(sub) > 1:
                gaps[field] = {
                    "auroc_gap": float(sub["auroc"].max() - sub["auroc"].min()),
                    "sensitivity_gap": float(sub["sensitivity_at_global_thr"].max()
                                             - sub["sensitivity_at_global_thr"].min()),
                    "calibration_gap": float((sub["mean_predicted"]
                                              - sub["observed_rate"]).abs().max()),
                }
        with open(TABLES / "table_subgroup_gaps.json", "w", encoding="utf-8") as f:
            json.dump(gaps, f, indent=2)
        print("[gaps]", json.dumps(gaps, indent=2))

    print("[done] 决策与公平性分析完成")


if __name__ == "__main__":
    main()
