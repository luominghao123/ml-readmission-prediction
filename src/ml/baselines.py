"""朴素基线：先验概率模型、高斯朴素贝叶斯。"""
from __future__ import annotations

import numpy as np

EPS = 1e-12


class PriorClassifier:
    """只预测训练集先验概率的平凡基线（用于 sanity check）。"""

    def fit(self, X=None, y=None):
        y = np.asarray(y).astype(np.float64).ravel()
        self.prior_ = float(y.mean())
        return self

    def predict_proba(self, X):
        n = len(X)
        return np.column_stack([np.full(n, 1 - self.prior_), np.full(n, self.prior_)])


class GaussianNB:
    """高斯朴素贝叶斯（带方差平滑，避免零方差导致除零）。"""

    def __init__(self, var_smoothing: float = 1e-9, class_weight: str | None = None):
        self.var_smoothing = var_smoothing
        self.class_weight = class_weight

    def fit(self, X, y, sample_weight=None):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y).astype(np.int8).ravel()
        sw = np.ones(y.size) if sample_weight is None else np.asarray(sample_weight, float)
        self.classes_ = np.array([0, 1])
        self.theta_ = np.zeros((2, X.shape[1]))
        self.var_ = np.zeros((2, X.shape[1]))
        self.prior_ = np.zeros(2)
        eps = self.var_smoothing * float(X.var(axis=0).max() + EPS)
        for k in (0, 1):
            m = y == k
            w = sw[m]
            self.prior_[k] = w.sum() / sw.sum()
            self.theta_[k] = np.average(X[m], axis=0, weights=w)
            self.var_[k] = np.average((X[m] - self.theta_[k]) ** 2, axis=0, weights=w) + eps
        return self

    def _log_joint(self, X):
        X = np.asarray(X, dtype=np.float64)
        out = np.zeros((X.shape[0], 2))
        for k in (0, 1):
            ll = -0.5 * np.sum(np.log(2 * np.pi * self.var_[k]) +
                               (X - self.theta_[k]) ** 2 / self.var_[k], axis=1)
            out[:, k] = ll + np.log(max(self.prior_[k], EPS))
        return out

    def predict_proba(self, X):
        lj = self._log_joint(X)
        lj = lj - lj.max(axis=1, keepdims=True)
        p = np.exp(lj)
        return p / p.sum(axis=1, keepdims=True)
