"""数据划分与统计检验。

包含：
    stratified_group_kfold  按患者分组的（近似）分层 K 折
    stratified_kfold        普通分层 K 折（用于泄露对照实验）
    train_test_split_grouped / train_test_split_random
    bootstrap_ci            bootstrap 置信区间（分层重采样）
    paired_bootstrap_diff   两模型指标差的 bootstrap 置信区间
    delong_test             DeLong 相关 ROC 曲线比较检验
    mcnemar_test            McNemar 检验（固定阈值下的错误率比较）
    nadeau_bengio_test      Nadeau-Bengio 校正重采样 t 检验（CV 结果比较）
"""
from __future__ import annotations

from typing import Callable, Iterator

import numpy as np
from scipy import stats

from . import metrics as M


# --------------------------------------------------------------------------- #
# 划分
# --------------------------------------------------------------------------- #
def _group_stats(y: np.ndarray, groups: np.ndarray):
    uniq, inv = np.unique(groups, return_inverse=True)
    g_pos = np.bincount(inv, weights=y)
    g_n = np.bincount(inv)
    return uniq, inv, g_pos, g_n


def stratified_group_kfold(y, groups, n_splits: int = 5, seed: int = 0
                           ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """按组划分且同时兼顾"折大小均衡 + 正类比例均衡"的 K 折划分器。

    思路：把组按"组内样本数"降序排列（并列时随机打散），逐个放进使
    综合代价最小的折：
        代价(f) = 折样本数 + 2 * |折正类数 - 全局正类率 × 折样本数|
    整个组只会出现在一个折里，因此同一患者不会同时出现在训练集与验证集。
    """
    y = np.asarray(y).astype(np.float64)
    groups = np.asarray(groups)
    uniq, inv, g_pos, g_n = _group_stats(y, groups)
    rng = np.random.default_rng(seed)
    rate = float(y.mean())
    order = np.argsort(-(g_n + rng.random(g_n.size) * 1e-9))
    fold_of_group = np.full(uniq.size, -1, dtype=np.int32)
    pos_in_fold = np.zeros(n_splits)
    n_in_fold = np.zeros(n_splits)
    for gi in order:
        cand_n = n_in_fold + g_n[gi]
        cand_p = pos_in_fold + g_pos[gi]
        cost = cand_n + 2.0 * np.abs(cand_p - rate * cand_n)
        f = int(np.argmin(cost))
        fold_of_group[gi] = f
        pos_in_fold[f] += g_pos[gi]
        n_in_fold[f] += g_n[gi]
    fold_of_row = fold_of_group[inv]
    idx = np.arange(y.size)
    for f in range(n_splits):
        val = idx[fold_of_row == f]
        tr = idx[fold_of_row != f]
        yield tr, val


def stratified_kfold(y, n_splits: int = 5, seed: int = 0
                     ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """普通分层 K 折（不按组，忽略患者重复）。"""
    y = np.asarray(y).astype(np.int8)
    rng = np.random.default_rng(seed)
    fold_of_row = np.empty(y.size, dtype=np.int32)
    for cls in (0, 1):
        idx = np.flatnonzero(y == cls)
        rng.shuffle(idx)
        fold_of_row[idx] = np.arange(idx.size) % n_splits
    idx = np.arange(y.size)
    for f in range(n_splits):
        yield idx[fold_of_row != f], idx[fold_of_row == f]


def train_test_split_grouped(y, groups, test_size: float = 0.2, seed: int = 0):
    """按患者分组、分层的一次性划分（复用 K 折的第一折）。"""
    y = np.asarray(y)
    tr, te = next(stratified_group_kfold(y, groups, n_splits=int(round(1 / test_size)), seed=seed))
    return tr, te


def train_test_split_random(y, test_size: float = 0.2, seed: int = 0):
    y = np.asarray(y)
    tr, te = next(stratified_kfold(y, n_splits=int(round(1 / test_size)), seed=seed))
    return tr, te


# --------------------------------------------------------------------------- #
# Bootstrap
# --------------------------------------------------------------------------- #
def bootstrap_ci(y_true, y_prob, metric_fn: Callable = M.auroc, n_boot: int = 1000,
                 alpha: float = 0.05, seed: int = 0, stratified: bool = True):
    """分层 bootstrap 置信区间（正负类分别有放回重采样，保持患病率）。"""
    y = np.asarray(y_true).astype(np.int8)
    p = np.asarray(y_prob, dtype=np.float64)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    rng = np.random.default_rng(seed)
    stats_ = np.empty(n_boot)
    for b in range(n_boot):
        if stratified:
            idx = np.concatenate([rng.choice(pos, pos.size, True), rng.choice(neg, neg.size, True)])
        else:
            idx = rng.integers(0, y.size, y.size)
        stats_[b] = metric_fn(y[idx], p[idx])
    point = metric_fn(y, p)
    lo, hi = np.quantile(stats_, [alpha / 2, 1 - alpha / 2])
    return {"point": float(point), "lo": float(lo), "hi": float(hi), "se": float(stats_.std(ddof=1))}


def paired_bootstrap_diff(y_true, p_a, p_b, metric_fn: Callable = M.auroc,
                          n_boot: int = 1000, alpha: float = 0.05, seed: int = 0):
    """同一批样本上两个模型指标之差的 bootstrap 置信区间（配对重采样）。"""
    y = np.asarray(y_true).astype(np.int8)
    pa = np.asarray(p_a, dtype=np.float64)
    pb = np.asarray(p_b, dtype=np.float64)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(pos, pos.size, True), rng.choice(neg, neg.size, True)])
        diffs[b] = metric_fn(y[idx], pa[idx]) - metric_fn(y[idx], pb[idx])
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    observed = metric_fn(y, pa) - metric_fn(y, pb)
    return {
        "diff": float(observed),
        "lo": float(lo),
        "hi": float(hi),
        "p_value": float(2 * min((diffs <= 0).mean(), (diffs >= 0).mean())),
    }


# --------------------------------------------------------------------------- #
# DeLong 检验
# --------------------------------------------------------------------------- #
def _compute_midrank(x: np.ndarray) -> np.ndarray:
    """并列值的平均秩（1-based），向量化实现（与 DeLong 论文定义一致）。"""
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    z = x[order]
    n = z.size
    new_group = np.r_[True, z[1:] != z[:-1]]
    starts = np.flatnonzero(new_group)
    ends = np.r_[starts[1:], n]
    avg = 0.5 * (starts + ends - 1.0)
    group_id = np.cumsum(new_group) - 1
    out = np.empty(n, dtype=np.float64)
    out[order] = avg[group_id] + 1.0
    return out


def _delong_cov(y_true, scores_list):
    """scores_list: (k, n) 预测得分矩阵；返回 (aucs, covariance)。"""
    y = np.asarray(y_true).astype(np.int8)
    k = len(scores_list)
    pos_mask = y == 1
    m = int(pos_mask.sum())
    n = int(y.size - m)
    pred = np.asarray(scores_list, dtype=np.float64)
    # DeLong 要求正样本排在前面，且得分升序
    order = np.argsort(-y, kind="mergesort")
    pred = pred[:, order]
    tx = np.empty((k, m))
    ty = np.empty((k, n))
    tz = np.empty((k, m + n))
    for r in range(k):
        tx[r] = _compute_midrank(pred[r, :m])
        ty[r] = _compute_midrank(pred[r, m:])
        tz[r] = _compute_midrank(pred[r])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    cov = sx / m + sy / n
    return aucs, np.atleast_2d(cov)


def delong_test(y_true, p_a, p_b) -> dict:
    """DeLong 检验：H0 为两条 ROC 曲线 AUC 相等。"""
    aucs, cov = _delong_cov(y_true, [p_a, p_b])
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    if var <= 0:
        return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]),
                "z": 0.0, "p_value": 1.0}
    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    p = 2 * stats.norm.sf(abs(z))
    return {
        "auc_a": float(aucs[0]),
        "auc_b": float(aucs[1]),
        "z": float(z),
        "p_value": float(p),
    }


def mcnemar_test(y_true, p_a, p_b, threshold: float = 0.5) -> dict:
    """McNemar 检验：固定阈值下两模型分类错误是否有显著差异。"""
    y = np.asarray(y_true).astype(np.int8)
    ca = (np.asarray(p_a) >= threshold).astype(np.int8) == y
    cb = (np.asarray(p_b) >= threshold).astype(np.int8) == y
    n01 = int((ca & ~cb).sum())   # A 对 B 错
    n10 = int((~ca & cb).sum())   # A 错 B 对
    b, c = n01, n10
    if b + c == 0:
        return {"a_correct_b_wrong": b, "a_wrong_b_correct": c, "statistic": 0.0, "p_value": 1.0}
    stat = (abs(b - c) - 1) ** 2 / (b + c)   # 连续性校正
    return {
        "a_correct_b_wrong": b,
        "a_wrong_b_correct": c,
        "statistic": float(stat),
        "p_value": float(stats.chi2.sf(stat, df=1)),
    }


def nadeau_bengio_test(scores_a: np.ndarray, scores_b: np.ndarray,
                       n_train: int, n_test: int) -> dict:
    """Nadeau-Bengio 校正重采样 t 检验（5x2cv 或 k 折 CV 结果比较的标准做法）。"""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    k = a.size
    d = a - b
    mean_d = float(d.mean())
    var_d = float(d.var(ddof=1))
    corrected = var_d * (1.0 / k + n_test / max(n_train, 1))
    if corrected <= 0:
        return {"mean_diff": mean_d, "t": 0.0, "p_value": 1.0}
    t = mean_d / np.sqrt(corrected)
    p = 2 * stats.t.sf(abs(t), df=k - 1)
    return {"mean_diff": mean_d, "t": float(t), "p_value": float(p)}
