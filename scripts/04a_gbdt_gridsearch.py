"""步骤 4a：自研 GBDT 的小规模网格搜索（按患者分组 3 折 CV）。

只搜索对泛化影响最大的 2 个超参数：树深、最小叶权重（学习率固定 0.08）。
为了控制计算量，网格搜索在训练集的 50% 随机子样本上进行（一份明确的、
事前声明的预算折中）；最终模型在完整训练集上训练，见 src/models.py。

结果保存到 results/tables/table_gbdt_gridsearch.csv，最优配置写入
results/best_gbdt_params.json 供步骤 4 使用。
"""
from __future__ import annotations

import itertools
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
from src.ml import validation as V  # noqa: E402
from src.ml.gbdt import HistGradientBoostingClassifier  # noqa: E402
from src.parallel import run_tasks  # noqa: E402

GRID = {
    "max_depth": [4, 6, 8],
    "min_child_weight": [5.0, 20.0],
}
FIXED = dict(n_estimators=200, learning_rate=0.08, l2_leaf_reg=1.0, subsample=0.5,
             colsample_bytree=0.4, max_bins=32)
SUBSAMPLE_FRAC = 0.5      # 网格搜索用的训练子样本比例（预算折中）
N_SPLITS_GRID = 3

# 全局共享（线程共享内存，避免 joblib 触发 memmap/命名管道）
_G: dict = {}


def run_combo(combo):
    keys = list(GRID)
    params = dict(zip(keys, combo)) | FIXED
    X_tr, y_tr, folds = _G["X"], _G["y"], _G["folds"]
    t0 = time.time()
    aucs, lls = [], []
    for sub_tr, sub_va in folds:
        model = HistGradientBoostingClassifier(random_state=SEED, **params)
        model.fit(X_tr[sub_tr], y_tr[sub_tr])
        p = model.predict_proba(X_tr[sub_va])[:, 1]
        aucs.append(M.auroc(y_tr[sub_va], p))
        lls.append(M.log_loss(y_tr[sub_va], p))
    return params, aucs, lls, time.time() - t0


def main():
    feats = pd.read_csv(DATA_PROCESSED / "features.csv.gz", low_memory=False)
    sp = np.load(DATA_PROCESSED / "splits.npz")
    tr = sp["train_idx"]
    design, _ = make_design(feats, tr)
    X, y = design["X"], design["y"]
    X_tr, y_tr, groups_tr = X[tr], y[tr], design["groups"][tr]

    rng = np.random.default_rng(SEED)
    sub_idx = rng.choice(len(y_tr), size=int(SUBSAMPLE_FRAC * len(y_tr)), replace=False)
    X_sub, y_sub, g_sub = X_tr[sub_idx], y_tr[sub_idx], groups_tr[sub_idx]
    folds = list(V.stratified_group_kfold(y_sub, g_sub, n_splits=N_SPLITS_GRID, seed=SEED))
    _G.update(X=X_sub, y=y_sub, folds=folds)

    combos = list(itertools.product(*GRID.values()))
    print(f"[grid] 子样本 {X_sub.shape}（训练集的 {SUBSAMPLE_FRAC:.0%}），"
          f"{len(folds)} 折 × {len(combos)} 组合")

    results = run_tasks(run_combo, combos, n_workers=8, label="grid")

    rows = []
    for params, aucs, lls, sec in results:
        row = dict(params) | {
            "auroc_mean": float(np.mean(aucs)),
            "auroc_std": float(np.std(aucs, ddof=1)),
            "logloss_mean": float(np.mean(lls)),
            "seconds": round(sec, 1),
        }
        rows.append(row)
        print(f"  depth={params['max_depth']} mcw={params['min_child_weight']:>4} "
              f"-> AUROC {row['auroc_mean']:.4f} ± {row['auroc_std']:.4f}  ({row['seconds']}s)")

    df = pd.DataFrame(rows).sort_values("auroc_mean", ascending=False)
    df.to_csv(TABLES / "table_gbdt_gridsearch.csv", index=False)
    best = df.iloc[0].to_dict()
    best_params = {k: (int(best[k]) if k == "max_depth" else float(best[k]))
                   for k in GRID} | FIXED
    # 最终模型用 300 棵树、学习率 0.07（网格只用于选树深与最小叶权重）
    best_params["n_estimators"] = 300
    best_params["learning_rate"] = 0.07
    best_params["max_bins"] = 32
    with open(RESULTS / "best_gbdt_params.json", "w", encoding="utf-8") as f:
        json.dump({
            "best_params": best_params,
            "grid_cv_auroc_mean": float(best["auroc_mean"]),
            "grid_cv_auroc_std": float(best["auroc_std"]),
            "grid_subsample_frac": SUBSAMPLE_FRAC,
            "grid_n_splits": N_SPLITS_GRID,
            "seed": SEED,
        }, f, indent=2)
    print(f"[best] {best_params}  grid CV AUROC={best['auroc_mean']:.4f}")
    print("[done] 网格搜索完成")


if __name__ == "__main__":
    main()
