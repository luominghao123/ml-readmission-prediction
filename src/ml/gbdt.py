"""自研直方图梯度提升树分类器（XGBoost / LightGBM 风格的二阶近似）。

核心公式
--------
对数损失下第 t 轮的牛顿近似：
    g_i = p_i - y_i ,  h_i = p_i (1 - p_i)        （再乘样本权重）
分裂增益（含 L2 叶正则 λ 与最小增益 γ）：
    Gain = G_L²/(H_L+λ) + G_R²/(H_R+λ) - G²/(H+λ) - γ
叶权重：
    w* = -G / (H + λ)
是一棵"直方图 + 按层生长 + 二阶增益"的实现，不依赖任何第三方 ML 库。
"""
from __future__ import annotations

import numpy as np

from .trees import BinMapper, apply_tree, build_tree, compress_tree

EPS = 1e-12


class HistGradientBoostingClassifier:
    def __init__(self, n_estimators: int = 300, learning_rate: float = 0.05,
                 max_depth: int = 6, l2_leaf_reg: float = 1.0,
                 min_child_weight: float = 1.0, gamma: float = 0.0,
                 subsample: float = 1.0, colsample_bytree: float = 1.0,
                 max_bins: int = 32, class_weight: str | None = None,
                 random_state: int = 0, verbose: bool = False,
                 early_stopping_rounds: int | None = None):
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.max_depth = int(max_depth)
        self.l2_leaf_reg = float(l2_leaf_reg)
        self.min_child_weight = float(min_child_weight)
        self.gamma = float(gamma)
        self.subsample = float(subsample)
        self.colsample_bytree = float(colsample_bytree)
        self.max_bins = int(max_bins)
        self.class_weight = class_weight
        self.random_state = random_state
        self.verbose = verbose
        self.early_stopping_rounds = early_stopping_rounds

    # ------------------------------------------------------------------ #
    def fit(self, X, y, sample_weight=None, X_val=None, y_val=None,
            sample_weight_val=None):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).ravel()
        n, F = X.shape
        rng = np.random.default_rng(self.random_state)

        w = np.ones(n) if sample_weight is None else np.asarray(sample_weight, float).copy()
        if self.class_weight == "balanced":
            n_pos = max(y.sum(), 1.0)
            n_neg = max(n - n_pos, 1.0)
            w = w * np.where(y == 1, n / (2 * n_pos), n / (2 * n_neg))
        w = w * (n / max(w.sum(), EPS))          # 归一化，保证 h 的量纲稳定

        self.mapper_ = BinMapper(self.max_bins).fit(X)
        Xbt = self.mapper_.transform_T(X)

        # 初始分数 = 加权对数几率
        p0 = float((w * y).sum() / w.sum())
        p0 = min(max(p0, 1e-6), 1 - 1e-6)
        self.base_score_ = float(np.log(p0 / (1 - p0)))
        raw = np.full(n, self.base_score_)

        has_val = X_val is not None and y_val is not None
        if has_val:
            Xb_val = self.mapper_.transform_T(X_val)
            yv = np.asarray(y_val, dtype=np.float64).ravel()
            wv = (np.ones(yv.size) if sample_weight_val is None
                  else np.asarray(sample_weight_val, float))
            raw_val = np.full(yv.size, self.base_score_)
            best_val = np.inf
            best_iter = 0

        n_col = max(1, int(round(self.colsample_bytree * F)))
        self.trees_ = []
        self.train_logloss_ = []
        self.val_logloss_ = []
        self.feature_importances_ = np.zeros(F)

        for it in range(self.n_estimators):
            p = 1.0 / (1.0 + np.exp(-raw))
            g = w * (p - y)
            h = w * p * (1 - p)
            feat_idx = rng.choice(F, size=n_col, replace=False) if n_col < F else None
            if self.subsample < 1.0:
                sub = rng.choice(n, size=max(int(self.subsample * n), 10), replace=False)
                tree = build_tree(Xbt[:, sub], self.mapper_.n_bins_, g[sub], h[sub],
                                  max_depth=self.max_depth,
                                  min_child_weight=self.min_child_weight,
                                  l2=self.l2_leaf_reg, gamma=self.gamma,
                                  criterion="grad", feature_indices=feat_idx, rng=rng)
            else:
                tree = build_tree(Xbt, self.mapper_.n_bins_, g, h,
                                  max_depth=self.max_depth,
                                  min_child_weight=self.min_child_weight,
                                  l2=self.l2_leaf_reg, gamma=self.gamma,
                                  criterion="grad", feature_indices=feat_idx, rng=rng)
            size = tree["leaf"].size
            # 叶权重统一用"全量样本"统计（行采样只影响分裂搜索，不影响叶取值）
            node_all = apply_tree(tree, Xbt, self.max_depth)
            G_leaf = np.bincount(node_all, weights=g, minlength=size)
            H_leaf = np.bincount(node_all, weights=h, minlength=size)
            value = -G_leaf / (H_leaf + self.l2_leaf_reg)
            value[~tree["leaf"]] = 0.0
            tree["value"] = value
            tree = compress_tree(tree, self.max_depth)
            self.trees_.append(tree)
            self.feature_importances_ += tree["gain"]

            raw += self.learning_rate * value[node_all]
            p_now = 1.0 / (1.0 + np.exp(-raw))
            ll = float(-np.mean(y * np.log(np.clip(p_now, EPS, 1)) +
                                (1 - y) * np.log(np.clip(1 - p_now, EPS, 1))))
            self.train_logloss_.append(ll)

            if has_val:
                raw_val += self.learning_rate * value[
                    apply_tree(tree, Xb_val, self.max_depth)]  # noqa: E501
                pv = 1.0 / (1.0 + np.exp(-raw_val))
                vloss = float(-(wv * (yv * np.log(np.clip(pv, EPS, 1)) +
                                      (1 - yv) * np.log(np.clip(1 - pv, EPS, 1)))).sum() / wv.sum())
                self.val_logloss_.append(vloss)
                if vloss < best_val - 1e-6:
                    best_val, best_iter = vloss, it + 1
                elif (self.early_stopping_rounds is not None
                      and it + 1 - best_iter >= self.early_stopping_rounds):
                    if self.verbose:
                        print(f"    [GBDT] early stop at iter {it + 1}, best={best_iter}")
                    self.trees_ = self.trees_[:best_iter]
                    break
            if self.verbose and (it + 1) % 50 == 0:
                msg = f"    [GBDT] iter {it + 1}/{self.n_estimators} train_logloss={ll:.5f}"
                if has_val:
                    msg += f" val_logloss={self.val_logloss_[-1]:.5f}"
                print(msg)

        self.feature_importances_ /= max(self.feature_importances_.sum(), EPS)
        return self

    # ------------------------------------------------------------------ #
    def decision_function(self, X):
        Xbt = self.mapper_.transform_T(X)
        raw = np.full(Xbt.shape[1], self.base_score_)
        for tree in self.trees_:
            raw += self.learning_rate * tree["value"][apply_tree(tree, Xbt, self.max_depth)]
        return raw

    def predict_proba(self, X):
        z = np.clip(self.decision_function(X), -40, 40)
        p = 1.0 / (1.0 + np.exp(-z))
        return np.column_stack([1 - p, p])
