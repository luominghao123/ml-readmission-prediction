"""步骤 3：生成划分方案与设计矩阵摘要（泄露安全）。

保存：
    data/processed/splits.npz     训练/测试索引（按患者分组 + 随机划分对照）+ CV 折
    results/tables/table_design_summary.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DATA_PROCESSED, GROUP_COL, N_SPLITS, SEED, TABLES, TARGET, TEST_SIZE  # noqa: E402
from src.data_pipeline import (CATEGORICAL_FEATURES, NUMERIC_FEATURES, make_design)  # noqa: E402
from src.ml import validation as V  # noqa: E402


def main():
    feats = pd.read_csv(DATA_PROCESSED / "features.csv.gz", low_memory=False)
    y = feats[TARGET].to_numpy()
    groups = feats[GROUP_COL].to_numpy()
    print(f"[load] features {feats.shape}, positive rate {y.mean():.4f}")

    # 主划分：按患者分组（同一患者的所有住院记录只会落在一侧）
    tr, te = V.train_test_split_grouped(y, groups, test_size=TEST_SIZE, seed=SEED)
    overlap = len(set(groups[tr]) & set(groups[te]))
    assert overlap == 0, "分组划分失败：训练/测试存在同一患者"
    # 对照划分：普通随机划分（忽略患者重复）——用于量化"泄露"带来的乐观偏差
    tr_r, te_r = V.train_test_split_random(y, test_size=TEST_SIZE, seed=SEED)
    overlap_r = len(set(groups[tr_r]) & set(groups[te_r]))
    print(f"[split] grouped: {len(tr)}/{len(te)}  patient overlap = {overlap}")
    print(f"[split] random : {len(tr_r)}/{len(te_r)}  patient overlap = {overlap_r} "
          f"({overlap_r / len(set(groups[te_r])) * 100:.1f}% of test patients also in train)")
    print(f"[split] positive rate train/test = {y[tr].mean():.4f} / {y[te].mean():.4f}")

    # 训练集内部的 K 折（用于模型选择 / 交叉验证），同样按患者分组
    fold_of_train = np.full(len(tr), -1, dtype=np.int8)
    folds = []
    for k, (sub_tr, sub_va) in enumerate(
            V.stratified_group_kfold(y[tr], groups[tr], n_splits=N_SPLITS, seed=SEED)):
        fold_of_train[sub_va] = k
        folds.append((tr[sub_tr], tr[sub_va]))
        print(f"  fold {k}: n_train={len(sub_tr)} n_val={len(sub_va)} "
              f"pos_rate={y[tr[sub_va]].mean():.4f}")

    np.savez_compressed(
        DATA_PROCESSED / "splits.npz",
        train_idx=tr, test_idx=te,
        train_idx_random=tr_r, test_idx_random=te_r,
        fold_of_train=fold_of_train,
    )
    print(f"[save] {DATA_PROCESSED / 'splits.npz'}")

    # 设计矩阵摘要
    design, builder = make_design(feats, tr)
    rows = []
    for c in NUMERIC_FEATURES:
        rows.append({"column": c, "type": "numeric", "levels": "-"})
    for c in CATEGORICAL_FEATURES:
        rows.append({"column": c, "type": "categorical",
                     "levels": len(builder.categories_[c]) + 1})
    pd.DataFrame(rows).to_csv(TABLES / "table_design_summary.csv", index=False)
    print(f"[design] X shape = {design['X'].shape} "
          f"(numeric {len(NUMERIC_FEATURES)} + one-hot {design['X'].shape[1] - len(NUMERIC_FEATURES)})")
    print(f"[design] rows with any NaN: {int(np.isnan(design['X']).sum())}")
    print("[done] 预处理完成")


if __name__ == "__main__":
    main()
