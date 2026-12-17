"""模型无关可解释性工具：置换重要性、PDP/ICE、蒙特卡洛 Shapley、代理模型。

所有方法只需要模型的 `predict_proba`（或其 callable），因此可以对比不同
模型族（线性 / 树集成 / 神经网络）给出的解释是否一致。
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from .linear import LogisticRegression


def _call_pred(model, X):
    return np.asarray(model.predict_proba(X))[:, 1]


def permutation_importance(model, X, y, metric_fn=None, n_repeats: int = 5,
                           seed: int = 0, groups: dict[str, list[int]] | None = None,
                           prob_fn=None):
    """置换重要性：逐个（或逐组）打乱，观察指标下降幅度。

    groups : {组名: [列下标…]}。给定时按"组"整体置换（对同一组的所有列使用
             同一个行排列），这对 one-hot 编码的类别特征是必须的——否则会制造
             出既非 0 又非 1 的非法编码。
    """
    if metric_fn is None:
        from . import metrics as M
        metric_fn = M.auroc
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]
    rng = np.random.default_rng(seed)

    def pred(Z):
        return prob_fn(Z) if prob_fn is not None else _call_pred(model, Z)

    base = metric_fn(y, pred(X))
    out: dict[str, dict] = {}
    if groups is None:
        groups = {f"f{j}": [j] for j in range(X.shape[1])}
    for name, cols in groups.items():
        cols = np.asarray(cols, dtype=np.int64)
        dels = np.empty(n_repeats)
        for r in range(n_repeats):
            Xp = X.copy()
            perm = rng.permutation(n)
            Xp[:, cols] = X[np.ix_(perm, cols)]
            dels[r] = base - metric_fn(y, pred(Xp))
        out[name] = {"mean": float(dels.mean()), "std": float(dels.std(ddof=1)),
                     "base": float(base)}
    return out


def partial_dependence(prob_fn, X, feature: int, grid: np.ndarray | None = None,
                       n_grid: int = 20, ice_n: int = 0, seed: int = 0):
    """PDP（平均偏依赖）与可选 ICE 曲线。"""
    X = np.asarray(X, dtype=np.float64)
    col = X[:, feature]
    if grid is None:
        grid = np.unique(np.quantile(col, np.linspace(0, 1, n_grid)))
    ice = []
    if ice_n:
        rng = np.random.default_rng(seed)
        X_ice = X[rng.choice(X.shape[0], min(ice_n, X.shape[0]), replace=False)]
    else:
        X_ice = None
    pdp = np.empty(grid.size)
    for i, g in enumerate(grid):
        Xp = X.copy()
        Xp[:, feature] = g
        pdp[i] = float(np.mean(prob_fn(Xp)))
        if X_ice is not None:
            Xi = X_ice.copy()
            Xi[:, feature] = g
            ice.append(prob_fn(Xi))
    res = {"grid": grid, "pdp": pdp}
    if ice:
        res["ice"] = np.vstack(ice).T   # (n_ice, n_grid)
    return res


def monte_carlo_shapley(prob_fn, X, n_background: int = 50, n_permutations: int = 40,
                        n_explain: int = 200, seed: int = 0, feature_names=None,
                        groups: dict[str, list[int]] | None = None):
    """蒙特卡洛 Shapley 值（Shapley sampling approximation）。

    对每个待解释样本，随机取一个特征（组）排列，并做反向排列的对偶采样以降低
    方差；依次"加入"特征并记录预测的边际贡献。参考期望用一组背景样本的均值近似。

    groups : {组名: [列下标…]}。给定时以特征组为联盟单位（例如把某个类别特征的
             one-hot 列视为一个整体），返回值为每组一个 Shapley 值。

    返回 dict: values (n_explain, n_groups), base_value, feature_names, row_index
    """
    X = np.asarray(X, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n, d = X.shape
    if groups is None:
        groups = {f"f{j}": [j] for j in range(d)}
    names = list(groups.keys())
    group_cols = [np.asarray(groups[k], dtype=np.int64) for k in names]
    n_groups = len(names)

    bg_idx = rng.choice(n, min(n_background, n), replace=False)
    background = X[bg_idx]
    ex_idx = rng.choice(n, min(n_explain, n), replace=False)
    to_explain = X[ex_idx]

    bg_mean = background.mean(axis=0)
    base_value = float(np.mean(prob_fn(np.tile(bg_mean, (min(20, n), 1)))))
    values = np.zeros((to_explain.shape[0], n_groups))

    for _ in range(n_permutations):
        order = rng.permutation(n_groups)
        for seq in (order, order[::-1]):
            cur = np.tile(bg_mean, (to_explain.shape[0], 1))
            prev = prob_fn(cur)
            for gi in seq:
                cols = group_cols[gi]
                cur[:, cols] = to_explain[:, cols]
                now = prob_fn(cur)
                values[:, gi] += (now - prev)
                prev = now

    values /= (2.0 * n_permutations)
    if feature_names is not None and len(feature_names) == n_groups:
        names = list(feature_names)
    return {"values": values, "base_value": base_value, "feature_names": names,
            "explained_X": to_explain, "row_index": ex_idx}


def distil_to_linear(prob_fn, X, n_samples: int = 20000, seed: int = 0):
    """把复杂模型蒸馏成线性代理模型：用复杂模型输出的概率训练逻辑回归。

    得到的带符号系数可以说明"在控制其他特征后，特征朝哪个方向推动风险"。
    """
    X = np.asarray(X, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.choice(X.shape[0], min(n_samples, X.shape[0]), replace=False)
    p = prob_fn(X[idx])
    y_soft = (rng.random(p.size) < p).astype(np.float64)   # 概率标签采样
    # 直接对软标签做加权最小二乘（Brier 损失）更稳定
    lr = LogisticRegression(l2=1e-3, max_iter=500)
    lr.fit(X[idx], y_soft)
    return lr


def rank_agreement(rank_a: dict[str, float], rank_b: dict[str, float]) -> dict:
    """两个重要性排名的 Spearman / Kendall 一致性。"""
    keys = sorted(set(rank_a) & set(rank_b))
    a = np.array([rank_a[k] for k in keys])
    b = np.array([rank_b[k] for k in keys])
    if a.size < 3:
        return {"spearman": float("nan"), "kendall": float("nan")}
    rho = stats.spearmanr(a, b).statistic
    tau = stats.kendalltau(a, b).statistic
    return {"spearman": float(rho), "kendall": float(tau)}
