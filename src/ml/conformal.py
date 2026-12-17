"""分裂共形预测（split conformal prediction）：给预测集合一个分布无关的覆盖率保证。

对二分类，非一致性分数取 s(x, y) = 1 - p̂(y | x)。
在校准集上取分数的 (1-α) 分位数 q̂，则预测集合
    C(x) = { y : s(x, y) <= q̂ }
满足 P(Y ∈ C(X)) >= 1 - α（只需校准集与测试集可交换）。

二分类下集合只有三种形式：{0}、{1}、{0,1}，正好对应"低风险 / 高风险 / 交由医生判断"，
因此可以直接落到再入院管理的三级分诊上。
"""
from __future__ import annotations

import numpy as np


class SplitConformalClassifier:
    def __init__(self, alpha: float = 0.10):
        self.alpha = float(alpha)

    def calibrate(self, p_cal: np.ndarray, y_cal: np.ndarray):
        """p_cal: 正类概率。用 LAC 分数 s = 1 - p̂(真实类别)。"""
        p = np.asarray(p_cal, dtype=np.float64)
        y = np.asarray(y_cal).astype(np.int8)
        scores = np.where(y == 1, 1 - p, p)      # 1 - p̂(y)
        n = scores.size
        k = int(np.ceil((1 - self.alpha) * (n + 1)))
        k = min(max(k, 1), n)
        self.q_hat_ = float(np.sort(scores)[k - 1])
        return self

    def predict_sets(self, p: np.ndarray) -> np.ndarray:
        """返回 (n, 2) 的布尔矩阵，列 0/1 表示该类别是否包含在预测集合内。"""
        p = np.asarray(p, dtype=np.float64)
        include_1 = (1 - p) <= self.q_hat_
        include_0 = p <= self.q_hat_
        return np.column_stack([include_0, include_1])

    def evaluate(self, p: np.ndarray, y: np.ndarray) -> dict:
        S = self.predict_sets(p)
        y = np.asarray(y).astype(np.int8)
        covered = S[np.arange(y.size), y]
        return {
            "coverage": float(covered.mean()),
            "avg_set_size": float(S.sum(axis=1).mean()),
            "frac_singleton_0": float(((S[:, 0]) & (~S[:, 1])).mean()),
            "frac_singleton_1": float(((~S[:, 0]) & (S[:, 1])).mean()),
            "frac_ambiguous": float((S[:, 0] & S[:, 1]).mean()),
            "q_hat": self.q_hat_,
        }


def group_conditional_coverage(p, y, groups, conformal: SplitConformalClassifier) -> dict:
    """分组覆盖率诊断（Mondrian 思路）：检查覆盖率在亚组上是否仍然达标。"""
    S = conformal.predict_sets(p)
    y = np.asarray(y).astype(np.int8)
    covered = S[np.arange(y.size), y]
    out = {}
    for g in np.unique(groups):
        m = np.asarray(groups) == g
        out[str(g)] = {"coverage": float(covered[m].mean()),
                       "n": int(m.sum()),
                       "avg_set_size": float(S[m].sum(axis=1).mean())}
    return out
