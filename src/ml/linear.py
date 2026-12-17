"""标准化器与（L2 / L1）正则逻辑回归，全部用 numpy + scipy 从零实现。

要点：
    * 目标函数与梯度解析求出，用 L-BFGS-B 求解；L1 部分用 FISTA 近端梯度。
    * 支持样本权重 / 类别平衡权重（class_weight='balanced'）。
    * 标准化参数只在训练集上拟合，避免信息泄露。
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

EPS = 1e-12


class Standardizer:
    """按列标准化（均值 0 / 标准差 1），常数列不做缩放。"""

    def __init__(self, with_mean: bool = True, with_std: bool = True):
        self.with_mean = with_mean
        self.with_std = with_std

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        self.mean_ = X.mean(axis=0) if self.with_mean else np.zeros(X.shape[1])
        if self.with_std:
            sd = X.std(axis=0)
            self.scale_ = np.where(sd < 1e-8, 1.0, sd)
        else:
            self.scale_ = np.ones(X.shape[1])
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        return (X - self.mean_) / self.scale_

    def fit_transform(self, X):
        return self.fit(X).transform(X)


def _balanced_weight(y: np.ndarray) -> np.ndarray:
    """类别平衡权重，使两类权重总量相等（总和 = n）。"""
    y = np.asarray(y).astype(np.int8)
    n = y.size
    n_pos = max(int(y.sum()), 1)
    n_neg = max(n - n_pos, 1)
    w = np.where(y == 1, n / (2.0 * n_pos), n / (2.0 * n_neg))
    return w


class LogisticRegression:
    """二分类逻辑回归。

    参数
    ----
    l2 : L2 正则系数（作用在 ||w||^2 上，目标函数中为 0.5*l2*||w||^2）
    l1 : L1 正则系数（目标函数中为 l1*||w||_1）
    class_weight : None 或 'balanced'
    penalty_type 的判定：l1>0 时走 FISTA 近端梯度，否则走 L-BFGS-B。
    """

    def __init__(self, l2: float = 0.0, l1: float = 0.0, fit_intercept: bool = True,
                 class_weight: str | None = None, max_iter: int = 500,
                 tol: float = 1e-7, standardize: bool = True, verbose: bool = False):
        self.l2 = float(l2)
        self.l1 = float(l1)
        self.fit_intercept = fit_intercept
        self.class_weight = class_weight
        self.max_iter = max_iter
        self.tol = tol
        self.standardize = standardize
        self.verbose = verbose

    # ---------------------------------------------------------------- #
    def fit(self, X, y, sample_weight=None):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).ravel()
        n, d = X.shape

        if self.standardize:
            self.scaler_ = Standardizer().fit(X)
            Xs = self.scaler_.transform(X)
        else:
            self.scaler_ = None
            Xs = X

        sw = np.ones(n) if sample_weight is None else np.asarray(sample_weight, float)
        if self.class_weight == "balanced":
            sw = sw * _balanced_weight(y)
        # 权重归一化到总和 n，使正则强度与样本量无关
        sw = sw * (n / max(sw.sum(), EPS))
        self._sw = sw

        if self.fit_intercept:
            Xd = np.hstack([np.ones((n, 1)), Xs])
        else:
            Xd = Xs

        if self.l1 > 0:
            coef = self._fit_fista(Xd, y, sw)
        else:
            coef = self._fit_lbfgs(Xd, y, sw)

        if self.fit_intercept:
            self.intercept_ = float(coef[0])
            self.coef_ = coef[1:]
        else:
            self.intercept_ = 0.0
            self.coef_ = coef
        return self

    # ---------------------------------------------------------------- #
    def _objective(self, coef, Xd, y, sw):
        z = Xd @ coef
        # 数值稳定的 log(1+exp(z))
        logloss = np.logaddexp(0.0, z) - y * z
        n = y.size
        loss = float((sw * logloss).sum() / n)
        pen = 0.5 * self.l2 * float(coef[1 if self.fit_intercept else 0:] @
                                   coef[1 if self.fit_intercept else 0:])
        p = 1.0 / (1.0 + np.exp(-z))
        grad = (Xd.T @ (sw * (p - y))) / n
        if self.l2 > 0:
            g_reg = np.zeros_like(coef)
            sl = slice(1, None) if self.fit_intercept else slice(None)
            g_reg[sl] = self.l2 * coef[sl]
            grad = grad + g_reg
        return loss + pen, grad

    def _fit_lbfgs(self, Xd, y, sw):
        coef0 = np.zeros(Xd.shape[1])
        if self.fit_intercept:
            p0 = np.clip(y.mean(), 1e-6, 1 - 1e-6)
            coef0[0] = np.log(p0 / (1 - p0))
        res = minimize(
            self._objective, coef0, args=(Xd, y, sw), jac=True, method="L-BFGS-B",
            options={"maxiter": self.max_iter, "ftol": self.tol, "gtol": self.tol},
        )
        if self.verbose:
            print(f"    [logreg] L-BFGS nit={res.nit} f={res.fun:.6f} "
                  f"success={res.success}")
        self.optim_info_ = {"nit": int(res.nit), "fun": float(res.fun), "success": bool(res.success)}
        return res.x

    def _fit_fista(self, Xd, y, sw):
        """FISTA 近端梯度：平滑部分（logloss + L2）+ L1 软阈值。"""
        n, d = Xd.shape
        # Lipschitz 常数上界：0.25 * ||Xd||_F^2 / n  （X 列已标准化，便于估计）
        L = 0.25 * float((Xd ** 2).sum()) / n + self.l2
        L = max(L, 1e-6)
        step = 1.0 / L
        w = np.zeros(d)
        z = w.copy()
        t = 1.0
        sl = slice(1, None) if self.fit_intercept else slice(None)
        for it in range(self.max_iter):
            eta = Xd @ z
            p = 1.0 / (1.0 + np.exp(-eta))
            grad = (Xd.T @ (sw * (p - y))) / n
            grad[sl] += self.l2 * z[sl]
            w_new = z - step * grad
            # 软阈值（截距不惩罚）
            thr = step * self.l1
            w_new[sl] = np.sign(w_new[sl]) * np.maximum(np.abs(w_new[sl]) - thr, 0.0)
            t_new = 0.5 * (1 + np.sqrt(1 + 4 * t * t))
            z = w_new + ((t - 1) / t_new) * (w_new - w)
            if np.max(np.abs(w_new - w)) < self.tol:
                w = w_new
                if self.verbose:
                    print(f"    [logreg] FISTA converged at iter {it}")
                break
            w, t = w_new, t_new
        return w

    # ---------------------------------------------------------------- #
    def decision_function(self, X):
        X = np.asarray(X, dtype=np.float64)
        Xs = self.scaler_.transform(X) if self.scaler_ is not None else X
        return Xs @ self.coef_ + self.intercept_

    def predict_proba(self, X):
        z = self.decision_function(X)
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))
        return np.column_stack([1 - p, p])

    def predict(self, X, threshold: float = 0.5):
        return (self.predict_proba(X)[:, 1] >= threshold).astype(np.int8)
