"""评价指标（全部用 numpy 实现，含并列值处理）。

约定：y_true 取值为 {0,1}；y_score 为正类概率（或未校准的 logit 之外的分数，
大部分指标要求是概率，如 Brier / ECE / logloss）。
"""
from __future__ import annotations

import numpy as np

EPS = 1e-12


# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #
def _rankdata(x: np.ndarray) -> np.ndarray:
    """平均秩（1-based），并列值取平均秩（向量化实现，无 Python 循环）。"""
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    order = np.argsort(x, kind="mergesort")
    z = x[order]
    new_group = np.r_[True, z[1:] != z[:-1]]
    starts = np.flatnonzero(new_group)
    ends = np.r_[starts[1:], n]
    avg_rank = 0.5 * (starts + ends - 1.0)      # 0-based 平均秩，每组一个值
    group_id = np.cumsum(new_group) - 1
    ranks_sorted = avg_rank[group_id] + 1.0
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = ranks_sorted
    return ranks


def _as_binary(y) -> np.ndarray:
    y = np.asarray(y)
    return (y > 0).astype(np.int8)


# --------------------------------------------------------------------------- #
# 排序类指标
# --------------------------------------------------------------------------- #
def auroc(y_true, y_score) -> float:
    """ROC 曲线下面积（Mann-Whitney U 统计量，正确处并列分数）。"""
    y = _as_binary(y_true)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(y.sum())
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = _rankdata(s)
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def auprc(y_true, y_score) -> float:
    """平均精度（average precision），阶梯式 PR 曲线面积。

    注意并列分数：预测值相同的样本必须在同一个阈值处一起计入，否则会把一个
    并列组拆开、在组内插值出并不存在的 (precision, recall) 点。
    """
    y = _as_binary(y_true)
    s = np.asarray(y_score, dtype=np.float64)
    if y.sum() == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    ys = y[order]
    ss = s[order]
    tp = np.cumsum(ys, dtype=np.float64)
    fp = np.cumsum(1 - ys, dtype=np.float64)
    # 只在每个"并列分数组"的最后一个位置取点
    distinct = np.flatnonzero(np.r_[ss[1:] != ss[:-1], True])
    tp_d, fp_d = tp[distinct], fp[distinct]
    precision = tp_d / np.maximum(tp_d + fp_d, 1.0)
    recall = tp_d / max(tp[-1], 1.0)
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def roc_curve(y_true, y_score):
    """返回 (fpr, tpr, threshold)。"""
    y = _as_binary(y_true)
    s = np.asarray(y_score, dtype=np.float64)
    order = np.argsort(-s, kind="mergesort")
    ys = y[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    # 只在唯一分数处取点，避免并列分数造成的抖动
    distinct = np.flatnonzero(np.r_[s[order][1:] != s[order][:-1], True])
    tp_d = tp[distinct]
    fp_d = fp[distinct]
    thr = s[order][distinct]
    fpr = np.r_[0.0, fp_d / max(fp_d[-1], 1)]
    tpr = np.r_[0.0, tp_d / max(tp_d[-1], 1)]
    return fpr, tpr, np.r_[np.inf, thr]


def pr_curve(y_true, y_score):
    """返回 (recall, precision, threshold)。"""
    y = _as_binary(y_true)
    s = np.asarray(y_score, dtype=np.float64)
    order = np.argsort(-s, kind="mergesort")
    ys = y[order]
    tp = np.cumsum(ys, dtype=np.float64)
    fp = np.cumsum(1 - ys, dtype=np.float64)
    distinct = np.flatnonzero(np.r_[ys[1:] != ys[:-1], True])
    tp_d, fp_d = tp[distinct], fp[distinct]
    precision = tp_d / np.maximum(tp_d + fp_d, 1)
    recall = tp_d / max(tp_d[-1], 1)
    return recall, precision, s[order][distinct]


# --------------------------------------------------------------------------- #
# 概率类指标
# --------------------------------------------------------------------------- #
def log_loss(y_true, y_prob) -> float:
    y = _as_binary(y_true)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier_score(y_true, y_prob) -> float:
    y = _as_binary(y_true)
    p = np.asarray(y_prob, dtype=np.float64)
    return float(np.mean((p - y) ** 2))


def brier_decomposition(y_true, y_prob, n_bins: int = 10, strategy: str = "quantile"):
    """Murphy 分解：Brier = Reliability - Resolution + Uncertainty。"""
    y = _as_binary(y_true).astype(np.float64)
    p = np.asarray(y_prob, dtype=np.float64)
    edges = _bin_edges(p, n_bins, strategy)
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    n = y.size
    y_bar = y.mean()
    rel = res = 0.0
    for b in range(len(edges) - 1):
        m = idx == b
        nb = int(m.sum())
        if nb == 0:
            continue
        pb = p[m].mean()
        yb = y[m].mean()
        rel += nb * (pb - yb) ** 2
        res += nb * (yb - y_bar) ** 2
    return {
        "brier": brier_score(y, p),
        "reliability": rel / n,
        "resolution": res / n,
        "uncertainty": y_bar * (1 - y_bar),
    }


def _bin_edges(p: np.ndarray, n_bins: int, strategy: str) -> np.ndarray:
    if strategy == "quantile":
        q = np.linspace(0, 1, n_bins + 1)
        edges = np.unique(np.quantile(p, q))
    else:  # uniform
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    if edges.size < 2:  # 全部预测相同
        edges = np.array([0.0, 1.0])
    edges[0], edges[-1] = -np.inf, np.inf
    return edges


def ece(y_true, y_prob, n_bins: int = 15, strategy: str = "quantile") -> float:
    """期望校准误差 ECE = Σ (n_b/N) |mean(p_b) - mean(y_b)|。"""
    y = _as_binary(y_true).astype(np.float64)
    p = np.asarray(y_prob, dtype=np.float64)
    edges = _bin_edges(p, n_bins, strategy)
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    n = y.size
    total = 0.0
    for b in range(len(edges) - 1):
        m = idx == b
        nb = int(m.sum())
        if nb == 0:
            continue
        total += nb * abs(p[m].mean() - y[m].mean())
    return float(total / n)


def reliability_curve(y_true, y_prob, n_bins: int = 10, strategy: str = "quantile"):
    """返回 (mean_pred, mean_true, count) 三数组，用于画可靠性曲线。"""
    y = _as_binary(y_true).astype(np.float64)
    p = np.asarray(y_prob, dtype=np.float64)
    edges = _bin_edges(p, n_bins, strategy)
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    mp, mt, cnt = [], [], []
    for b in range(len(edges) - 1):
        m = idx == b
        nb = int(m.sum())
        if nb == 0:
            continue
        mp.append(p[m].mean())
        mt.append(y[m].mean())
        cnt.append(nb)
    return np.asarray(mp), np.asarray(mt), np.asarray(cnt)


def calibration_slope_intercept(y_true, y_logit, max_iter: int = 100, tol: float = 1e-8):
    """Cox 校准：拟合 y ~ sigmoid(a + b*logit)，理想为 (a, b) = (0, 1)。

    用 Newton-Raphson 求解（二维）。若模型输出几乎为常数（例如极端失校准的预测），
    该回归是病态的，此时返回 (nan, nan) 而不是编造数值。
    """
    y = _as_binary(y_true).astype(np.float64)
    z = np.asarray(y_logit, dtype=np.float64)
    a, b = 0.0, 1.0
    for _ in range(max_iter):
        eta = np.clip(a + b * z, -40.0, 40.0)   # 截断避免 exp 溢出
        p = 1.0 / (1.0 + np.exp(-eta))
        w = p * (1 - p)
        r = y - p
        g = np.array([r.sum(), (r * z).sum()])
        H = np.array([[w.sum(), (w * z).sum()], [(w * z).sum(), (w * z * z).sum()]])
        try:
            step = np.linalg.solve(H + 1e-9 * np.eye(2), g)
        except np.linalg.LinAlgError:
            return float("nan"), float("nan")
        a, b = a + step[0], b + step[1]
        if not np.isfinite(a + b):
            return float("nan"), float("nan")
        if np.abs(step).max() < tol:
            break
    if abs(b) > 1e3 or not np.isfinite(b):      # 病态解（预测几乎为常数）
        return float("nan"), float("nan")
    return float(a), float(b)


# --------------------------------------------------------------------------- #
# 阈值类指标
# --------------------------------------------------------------------------- #
def confusion_counts(y_true, y_prob, threshold: float) -> dict:
    y = _as_binary(y_true)
    pred = (np.asarray(y_prob) >= threshold).astype(np.int8)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def classification_report_at(y_true, y_prob, threshold: float) -> dict:
    c = confusion_counts(y_true, y_prob, threshold)
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    balanced_acc = 0.5 * (recall + specificity)
    return {
        **c,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "balanced_accuracy": balanced_acc,
    }


def sensitivity_at_specificity(y_true, y_score, target_specificity: float = 0.90) -> float:
    """在至少达到目标特异度的前提下能取到的最大敏感度。"""
    y = _as_binary(y_true)
    s = np.asarray(y_score, dtype=np.float64)
    order = np.argsort(-s, kind="mergesort")
    ys = y[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    n_pos = max(int(ys.sum()), 1)
    n_neg = max(int((1 - ys).sum()), 1)
    spec = 1 - fp / n_neg
    ok = np.flatnonzero(spec >= target_specificity)
    if ok.size == 0:
        return 0.0
    return float(tp[ok].max() / n_pos)


def threshold_for_specificity(y_true, y_score, target_specificity: float = 0.90) -> float:
    """返回满足特异度 >= 目标值的最高阈值。"""
    y = _as_binary(y_true)
    s = np.asarray(y_score, dtype=np.float64)
    order = np.argsort(-s, kind="mergesort")
    ss, ys = s[order], y[order]
    fp = np.cumsum(1 - ys)
    n_neg = max(int((1 - ys).sum()), 1)
    spec = 1 - fp / n_neg
    ok = np.flatnonzero(spec >= target_specificity)
    if ok.size == 0:
        return 1.0
    # 取满足条件的最后一个点之后作为阈值
    k = ok[-1]
    return float(ss[k] - 1e-12) if k < ss.size - 1 else float(ss[k])


def expected_cost(y_true, y_prob, threshold: float,
                  cost_fn: float = 15000.0, cost_fp: float = 1500.0) -> float:
    """决策代价：每名患者的期望代价 = (C_FN*FN + C_FP*FP) / N。"""
    c = confusion_counts(y_true, y_prob, threshold)
    n = sum(c.values())
    return float((cost_fn * c["fn"] + cost_fp * c["fp"]) / max(n, 1))


def net_benefit(y_true, y_prob, threshold: float) -> float:
    """决策曲线分析中的净收益（treat 为阳性时）。"""
    y = _as_binary(y_true)
    n = y.size
    c = confusion_counts(y, y_prob, threshold)
    return float((c["tp"] / n) - (c["fp"] / n) * (threshold / (1 - threshold)))


# --------------------------------------------------------------------------- #
# 汇总
# --------------------------------------------------------------------------- #
def summary_metrics(y_true, y_prob, threshold: float | None = None,
                    target_specificity: float = 0.90) -> dict:
    """一次性计算常用指标。threshold 缺省时用敏感度@特异度对应的阈值。"""
    if threshold is None:
        threshold = threshold_for_specificity(y_true, y_prob, target_specificity)
    z = np.clip(np.asarray(y_prob, dtype=np.float64), EPS, 1 - EPS)
    logit = np.log(z / (1 - z))
    a, b = calibration_slope_intercept(y_true, logit)
    out = {
        "auroc": auroc(y_true, y_prob),
        "auprc": auprc(y_true, y_prob),
        "brier": brier_score(y_true, y_prob),
        "log_loss": log_loss(y_true, y_prob),
        "ece": ece(y_true, y_prob),
        f"sensitivity@spec{int(target_specificity*100)}": sensitivity_at_specificity(
            y_true, y_prob, target_specificity),
        "calibration_intercept": a,
        "calibration_slope": b,
        "threshold": float(threshold),
    }
    rep = classification_report_at(y_true, y_prob, threshold)
    out.update({f"thr_{k}": v for k, v in rep.items()})
    return out
