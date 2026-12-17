"""概率校准：Platt 缩放、等渗回归（PAVA）、可靠性曲线与 Brier 分解。

树模型（尤其带早停/行采样的 GBDT）与类别加权的模型概率通常"过度自信"，
校准后再做代价敏感决策才具备可解释的阈值含义。
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from . import metrics as M

EPS = 1e-12


def _logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))


class PlattScaler:
    """在 logit 上再做一次一维逻辑回归（保序，参数少，抗过拟合）。"""

    def __init__(self):
        self.a_, self.b_ = 0.0, 1.0

    def fit(self, p, y):
        z = _logit(p)
        y = np.asarray(y, dtype=np.float64)

        def nll(par):
            s = _sigmoid(par[0] + par[1] * z)
            return float(-np.mean(y * np.log(np.clip(s, EPS, 1)) +
                                  (1 - y) * np.log(np.clip(1 - s, EPS, 1))))

        res = minimize(nll, x0=np.array([0.0, 1.0]), method="Nelder-Mead",
                       options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 2000})
        self.a_, self.b_ = float(res.x[0]), float(res.x[1])
        return self

    def transform(self, p):
        return _sigmoid(self.a_ + self.b_ * _logit(p))


class IsotonicCalibrator:
    """等渗回归（PAVA），非参数单调校准。"""

    def fit(self, p, y):
        p = np.asarray(p, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        order = np.argsort(p, kind="mergesort")
        ps, ys = p[order], y[order]
        # PAVA：把违反单调性的相邻块合并
        vals = ys.copy()
        wts = np.ones_like(ys)
        n = ys.size
        stack: list[list[float]] = []
        for i in range(n):
            stack.append([vals[i], wts[i]])
            while len(stack) >= 2 and (stack[-2][0] * stack[-1][1] >
                                       stack[-1][0] * stack[-2][1]):
                v1, w1 = stack.pop()
                v0, w0 = stack.pop()
                stack.append([(v0 * w0 + v1 * w1) / (w0 + w1), w0 + w1])
        fitted = np.empty(n)
        pos = 0
        for v, w in stack:
            k = int(round(w))
            fitted[pos:pos + k] = v
            pos += k
        self.x_ = ps
        self.y_ = fitted
        return self

    def transform(self, p):
        return np.interp(np.asarray(p, dtype=np.float64), self.x_, self.y_,
                         left=self.y_[0], right=self.y_[-1])


def calibrate_on_split(p_train, y_train, p_eval_list, method: str = "platt"):
    """在训练（或校准）集上拟合校准器，再应用到若干待校准概率上。"""
    cal = PlattScaler().fit(p_train, y_train) if method == "platt" \
        else IsotonicCalibrator().fit(p_train, y_train)
    return [cal.transform(p) for p in p_eval_list], cal


def calibration_report(y_true, p_raw, p_cal) -> dict:
    """校准前后的指标对照。"""
    out = {}
    for name, p in (("raw", p_raw), ("calibrated", p_cal)):
        z = _logit(p)
        a, b = M.calibration_slope_intercept(y_true, z)
        out[f"{name}_ece"] = M.ece(y_true, p)
        out[f"{name}_brier"] = M.brier_score(y_true, p)
        out[f"{name}_log_loss"] = M.log_loss(y_true, p)
        out[f"{name}_calibration_intercept"] = a
        out[f"{name}_calibration_slope"] = b
    dec = M.brier_decomposition(y_true, p_cal)
    out.update({f"calibrated_{k}": v for k, v in dec.items()})
    return out
