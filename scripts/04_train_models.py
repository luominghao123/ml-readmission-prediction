"""步骤 4：训练全部模型（分组 5 折交叉验证 + 全训练集重拟合 → 独立测试集）。

并行方式：线程池（本机沙箱禁用命名管道，joblib 不可用）；线程共享内存，
因此大数组放在模块级全局变量里，不做任何序列化。MLP 在 GPU 上串行训练，
避免多个线程同时初始化 CUDA 造成显存争用。

产出：
    results/predictions/{model}_oof.npy     训练集上的折外（out-of-fold）预测
    results/predictions/{model}_test.npy    独立测试集预测
    results/predictions/_fold_scores.json   每折的 AUROC / logloss（供校正 t 检验）
    results/tables/table_training_log.csv   训练耗时与基本指标
    results/models/{model}.joblib           部分模型（供可解释性分析复用）
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (DATA_PROCESSED, MODELS, N_SPLITS, PREDICTIONS, RESULTS,  # noqa: E402
                        SEED, TABLES, TARGET)
from src.data_pipeline import make_design  # noqa: E402
from src.ml import metrics as M  # noqa: E402
from src.ml.gbdt import HistGradientBoostingClassifier  # noqa: E402
from src.models import MLP_MODELS, MODEL_FACTORIES, build_mlp  # noqa: E402
from src.parallel import run_tasks  # noqa: E402

MODEL_NAMES = ["prior", "gnb", "logreg_l2", "logreg_l1", "logreg_balanced",
               "dtree", "rf", "gbdt", "gbdt_balanced", "mlp"]
SAVE_MODELS = {"logreg_l2", "rf", "gbdt", "mlp"}

_G: dict = {}     # 线程共享的数据容器


def make_model(name: str, meta: dict):
    """按名字构造一个未训练的模型。

    `gbdt` 与 `gbdt_balanced` 使用**同一组**网格搜索得到的超参数，唯一区别是
    后者加了 class_weight="balanced"，因此二者构成纯粹的"类别权重"消融对比。
    """
    if name in MLP_MODELS:
        return build_mlp(meta, seed=SEED)
    if name in ("gbdt", "gbdt_balanced"):
        path = RESULTS / "best_gbdt_params.json"
        if path.exists():
            with open(path, encoding="utf-8") as f:
                params = json.load(f)["best_params"]
            if name == "gbdt_balanced":
                params = params | {"class_weight": "balanced"}
            return HistGradientBoostingClassifier(random_state=SEED, **params)
    return MODEL_FACTORIES[name](seed=SEED)


def run_task(task):
    """一个训练任务：拟合 → 预测（最终模型就地落盘，避免回传大对象）。"""
    name, kind, k, idx_fit, idx_pred, save_path = task
    X_tr, y_tr, X_te = _G["X_tr"], _G["y_tr"], _G["X_te"]
    t0 = time.time()
    model = make_model(name, _G["meta"])
    model.fit(X_tr[idx_fit], y_tr[idx_fit])
    if kind == "fold":
        pred = model.predict_proba(X_tr[idx_pred])[:, 1]
    else:
        pred = model.predict_proba(X_te)[:, 1]
        if save_path is not None:
            joblib.dump(model, save_path, compress=3)
    return name, kind, k, pred, idx_pred, time.time() - t0


def main(only: list[str] | None = None, n_workers: int = 8):
    feats = pd.read_csv(DATA_PROCESSED / "features.csv.gz", low_memory=False)
    sp = np.load(DATA_PROCESSED / "splits.npz")
    tr, te = sp["train_idx"], sp["test_idx"]
    fold_of_train = sp["fold_of_train"]

    design, _ = make_design(feats, tr)
    meta = {k: design[k] for k in ("n_numeric", "cat_block_sizes", "mean", "scale")}
    X, y = design["X"], design["y"]
    _G.update(X_tr=X[tr], y_tr=y[tr], X_te=X[te], meta=meta)
    y_tr, y_te = y[tr], y[te]
    print(f"[data] train={_G['X_tr'].shape} test={_G['X_te'].shape} "
          f"pos_rate={y_tr.mean():.4f}")

    names = only or MODEL_NAMES
    fold_scores = {}
    log_path = TABLES / "table_training_log.csv"
    if log_path.exists():          # 便于按模型增量重跑
        try:
            with open(PREDICTIONS / "_fold_scores.json", encoding="utf-8") as f:
                fold_scores = json.load(f)
        except FileNotFoundError:
            fold_scores = {}

    t_all = time.time()
    for name in names:
        tasks = []
        for k in range(N_SPLITS):
            va = fold_of_train == k
            tasks.append((name, "fold", k, np.flatnonzero(~va), np.flatnonzero(va), None))
        tasks.append((name, "final", -1, np.arange(len(y_tr)), None,
                      str(MODELS / f"{name}.joblib") if name in SAVE_MODELS else None))

        out = run_tasks(run_task, tasks,
                        n_workers=3 if name in MLP_MODELS else n_workers,
                        label=name, verbose=False)

        oof = np.zeros(len(y_tr))
        p_test, cv_sec, final_sec = None, 0.0, 0.0
        for _, kind, k, pred, idx_pred, sec in out:
            if kind == "fold":
                oof[idx_pred] = pred
                cv_sec += sec
            else:
                p_test, final_sec = pred, sec
        np.save(PREDICTIONS / f"{name}_oof.npy", oof)
        np.save(PREDICTIONS / f"{name}_test.npy", p_test)
        print(f"[{name}] 预测已保存（{time.time() - t_all:.0f}s 累计）", flush=True)

        fold_auc, fold_ll = [], []
        for k in range(N_SPLITS):
            va = fold_of_train == k
            fold_auc.append(M.auroc(y_tr[va], oof[va]))
            fold_ll.append(M.log_loss(y_tr[va], oof[va]))
        fold_scores[name] = {"fold_auroc": [float(v) for v in fold_auc],
                             "fold_logloss": [float(v) for v in fold_ll]}
        row = {
            "model": name,
            "cv_auroc_mean": float(np.mean(fold_auc)),
            "cv_auroc_std": float(np.std(fold_auc, ddof=1)),
            "cv_logloss_mean": float(np.mean(fold_ll)),
            "test_auroc": M.auroc(y_te, p_test),
            "test_auprc": M.auprc(y_te, p_test),
            "test_brier": M.brier_score(y_te, p_test),
            "seconds_cv_sum": round(cv_sec, 1),
            "seconds_final_fit": round(final_sec, 1),
        }
        print(f"[{name:16s}] CV AUROC={row['cv_auroc_mean']:.4f}±{row['cv_auroc_std']:.4f} "
              f"| test AUROC={row['test_auroc']:.4f} AUPRC={row['test_auprc']:.4f} "
              f"Brier={row['test_brier']:.4f} | final fit {row['seconds_final_fit']:.0f}s",
              flush=True)

        with open(PREDICTIONS / "_fold_scores.json", "w", encoding="utf-8") as f:
            json.dump(fold_scores, f, indent=2)
        new = pd.DataFrame([row])
        if log_path.exists():
            old = pd.read_csv(log_path)
            old = old[~old["model"].isin(new["model"])]
            new = pd.concat([old, new], ignore_index=True)
        new.to_csv(log_path, index=False)

    print(f"[save] {log_path}")
    print("[done] 训练完成")


if __name__ == "__main__":
    only = sys.argv[1:] or None
    main(only)
