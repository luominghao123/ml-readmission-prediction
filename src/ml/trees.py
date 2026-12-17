"""直方图 CART 决策树与随机森林（numpy 从零实现，无 scikit-learn）。

实现要点
--------
1. `BinMapper`：按分位数把每个连续特征离散成至多 `max_bins` 个桶，
   之后所有分裂搜索都在整数桶上做，复杂度与特征取值数无关。
2. 树按"层"生长（depth-wise），同一层的所有节点共享一次直方图遍历，
   用 `np.bincount` 一次性统计 (节点 × 桶) 的加权和，向量化完成全部分裂增益计算。
3. 同一套建树内核同时支持两种准则：
     - `grad`：梯度提升用的二阶增益  G_L²/(H_L+λ) + G_R²/(H_R+λ) - G²/(H+λ)
     - `gini`：分类树/随机森林用的加权基尼不纯度下降
   两者都只需要 (G, H) 两个加权直方图，因此共用同一段向量化代码。
"""
from __future__ import annotations

import numpy as np

EPS = 1e-12


# --------------------------------------------------------------------------- #
# 分桶
# --------------------------------------------------------------------------- #
class BinMapper:
    """按分位数把连续特征映射到 0..max_bins-1 的整数桶。"""

    def __init__(self, max_bins: int = 32):
        self.max_bins = int(max_bins)

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        n, f = X.shape
        self.edges_ = []
        self.n_bins_ = np.empty(f, dtype=np.int32)
        qs = np.linspace(0, 1, self.max_bins + 1)[1:-1]
        for j in range(f):
            col = X[:, j]
            # 只在唯一值上切分，避免全常数特征产生空桶
            uniq = np.unique(col)
            if uniq.size <= 1:
                self.edges_.append(np.empty(0))
                self.n_bins_[j] = 1
                continue
            e = np.unique(np.quantile(col, qs))
            self.edges_.append(e)
            self.n_bins_[j] = e.size + 1
        return self

    def transform(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        n = X.shape[0]
        out = np.empty((n, len(self.edges_)), dtype=np.int32)
        for j, e in enumerate(self.edges_):
            if e.size == 0:
                out[:, j] = 0
            else:
                out[:, j] = np.searchsorted(e, X[:, j], side="right")
        return out

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def transform_T(self, X) -> np.ndarray:
        """返回转置后的 (n_features, n_samples) 连续桶矩阵（建树/预测内部使用）。"""
        return np.ascontiguousarray(self.transform(X).T)


# --------------------------------------------------------------------------- #
# 分裂增益
# --------------------------------------------------------------------------- #
def _split_gain(GL, HL, GR, HR, criterion: str, l2: float):
    """GL/HL/GR/HR 形状为 (n_nodes, n_bins-1)，返回增益数组。"""
    if criterion == "grad":
        gl = GL ** 2 / (HL + l2)
        gr = GR ** 2 / (HR + l2)
        gp = (GL + GR) ** 2 / (HL + HR + l2)
        return gl + gr - gp
    if criterion == "gini":
        # 加权基尼下降 = 父节点加权不纯度 - 左右子节点加权不纯度
        # 其中 |S|*gini(S) = 2*G*(H-G)/H（二分类，H 为样本权重和，G 为正类权重和）
        def wg(g, h):
            hh = np.maximum(h, EPS)
            return 2.0 * g * (hh - g) / hh
        return wg(GL + GR, HL + HR) - wg(GL, HL) - wg(GR, HR)
    raise ValueError(f"unknown criterion: {criterion}")


# --------------------------------------------------------------------------- #
# 建树内核
# --------------------------------------------------------------------------- #
def build_tree(Xbt: np.ndarray, n_bins: np.ndarray, g: np.ndarray, h: np.ndarray, *,
               max_depth: int, min_child_weight: float, l2: float = 0.0,
               gamma: float = 0.0, criterion: str = "grad",
               feature_indices: np.ndarray | None = None,
               level_colsample: int | None = None,
               rng: np.random.Generator | None = None) -> dict:
    """在整数桶矩阵上按层建立一棵树。

    参数
    ----
    Xbt : (n_features, n_samples) 的**转置**桶矩阵（按特征连续存储，直方图
          统计时对每一列特征做顺序访存，速度比 (n, f) 布局快数倍）。
    g, h : 每个样本的"一阶/二阶"统计量。`grad` 准则下是梯度与 Hessian；
           `gini` 准则下 g = y（正类标记），h = 样本权重（通常为 1）。
    min_child_weight : 子节点 h 之和的下界（gini 准则下等价于最小叶子样本数）。
    feature_indices : 参与本次建树的特征子集（列采样）。
    level_colsample : 若给定，则每一层再随机抽取这么多特征（随机森林用）。
    rng : 随机数发生器。

    返回
    ----
    dict：feat/thr/left/right/leaf 数组（长度 = 满二叉树的节点数），
          以及 node_of_row（每个样本最终落入的叶子编号）。
    """
    Xbt = np.ascontiguousarray(Xbt, dtype=np.int32)
    F_all, n = Xbt.shape
    g = np.asarray(g, dtype=np.float64)
    h = np.asarray(h, dtype=np.float64)
    g = np.ascontiguousarray(g)
    h = np.ascontiguousarray(h)

    total_nodes = 2 ** (max_depth + 1) - 1
    feat = np.zeros(total_nodes, dtype=np.int32)
    thr = np.zeros(total_nodes, dtype=np.int32)
    left = np.arange(total_nodes, dtype=np.int32)
    right = np.arange(total_nodes, dtype=np.int32)
    # exists：节点已实际生成；splits：节点确实发生了分裂
    # 最终 leaf = ~splits（没有子节点的节点就是叶子）
    exists = np.zeros(total_nodes, dtype=bool)
    exists[0] = True
    splits = np.zeros(total_nodes, dtype=bool)
    node_of_row = np.zeros(n, dtype=np.int32)

    cand = np.arange(F_all) if feature_indices is None else np.asarray(feature_indices)
    cand = cand[n_bins[cand] > 1]          # 常数列不参与分裂
    if cand.size == 0:
        return dict(feat=feat, thr=thr, left=left, right=right,
                    leaf=np.ones(total_nodes, dtype=bool),
                    node_of_row=node_of_row, gain=np.zeros(F_all))
    rows_all = np.arange(n)
    feat_gain = np.zeros(F_all)

    for d in range(max_depth):
        n_nodes = 2 ** d
        offset = n_nodes - 1
        ids = np.arange(offset, offset + n_nodes, dtype=np.int32)
        alive = node_of_row >= offset
        # 用 int32 保存节点局部编号：local*nb+bin 仍为 int32，内存流量减半
        local = np.where(alive, node_of_row - offset, n_nodes).astype(np.int32)
        nbucket = n_nodes + 1

        Gtot = np.bincount(node_of_row, weights=g, minlength=total_nodes)[offset:offset + n_nodes]
        Htot = np.bincount(node_of_row, weights=h, minlength=total_nodes)[offset:offset + n_nodes]
        active = exists[ids] & (~splits[ids]) & (Htot >= 2 * min_child_weight)
        if not active.any():
            break

        if level_colsample is not None and level_colsample < cand.size:
            use = rng.choice(cand, size=level_colsample, replace=False)
        else:
            use = cand

        best_gain = np.full(n_nodes, -np.inf)
        best_f = np.zeros(n_nodes, dtype=np.int32)
        best_b = np.zeros(n_nodes, dtype=np.int32)

        for f in use:
            nb = int(n_bins[f])
            code = local * nb + Xbt[f]
            G = np.bincount(code, weights=g, minlength=nbucket * nb).reshape(nbucket, nb)[:n_nodes]
            H = np.bincount(code, weights=h, minlength=nbucket * nb).reshape(nbucket, nb)[:n_nodes]
            GL = np.cumsum(G, axis=1)[:, :-1]
            HL = np.cumsum(H, axis=1)[:, :-1]
            GR = Gtot[:, None] - GL
            HR = Htot[:, None] - HL
            gain = _split_gain(GL, HL, GR, HR, criterion, l2)
            bad = (HL < min_child_weight) | (HR < min_child_weight)
            gain = np.where(bad, -np.inf, gain)
            k = np.argmax(gain, axis=1)
            gmax = gain[np.arange(n_nodes), k]
            better = gmax > best_gain
            if better.any():
                best_gain[better] = gmax[better]
                best_f[better] = f
                best_b[better] = k[better]

        split = active & np.isfinite(best_gain) & (best_gain > gamma)
        if not split.any():
            break

        s_ids = ids[split]
        feat[s_ids] = best_f[split]
        thr[s_ids] = best_b[split]
        left[s_ids] = 2 * s_ids + 1
        right[s_ids] = 2 * s_ids + 2
        splits[s_ids] = True
        exists[2 * s_ids + 1] = True
        exists[2 * s_ids + 2] = True
        feat_gain[best_f[split]] += np.maximum(best_gain[split], 0.0)

        # 把样本推进到下一层
        node_split = np.zeros(nbucket, dtype=bool)
        node_split[:n_nodes] = split
        row_split = node_split[local]
        if row_split.any():
            f_row = feat[node_of_row]
            t_row = thr[node_of_row]
            go_left = Xbt[f_row, rows_all] <= t_row
            child = np.where(go_left, left[node_of_row], right[node_of_row])
            node_of_row = np.where(row_split, child, node_of_row)

    return dict(feat=feat, thr=thr, left=left, right=right, leaf=~splits,
                node_of_row=node_of_row, gain=feat_gain)


def compress_tree(tree: dict, max_depth: int) -> dict:
    """把满二叉树布局压缩成"只保留可达节点"的紧凑布局（显著减小模型体积）。"""
    total_nodes = tree["leaf"].size
    used = np.zeros(total_nodes, dtype=bool)
    used[0] = True
    for d in range(max_depth):
        off = 2 ** d - 1
        ids = np.arange(off, off + 2 ** d)
        act = ids[used[ids] & ~tree["leaf"][ids]]
        if act.size == 0:
            break
        used[2 * act + 1] = True
        used[2 * act + 2] = True
    remap = np.full(total_nodes, -1, dtype=np.int32)
    k = int(used.sum())
    remap[used] = np.arange(k, dtype=np.int32)
    out = {
        "feat": tree["feat"][used],
        "thr": tree["thr"][used],
        "left": remap[tree["left"][used]],
        "right": remap[tree["right"][used]],
        "leaf": tree["leaf"][used],
    }
    for key in ("value", "prob", "gain"):
        if key in tree:
            out[key] = tree[key][used] if key != "gain" else tree[key]
    return out


def apply_tree(tree: dict, Xbt: np.ndarray, max_depth: int) -> np.ndarray:
    """返回每个样本落入的叶子节点编号（叶子节点自指，循环 depth+1 次即可）。

    Xbt 需为 (n_features, n_samples) 的转置桶矩阵。
    """
    Xbt = np.asarray(Xbt)
    n = Xbt.shape[1]
    node = np.zeros(n, dtype=np.int32)
    rows = np.arange(n)
    feat, thr, left, right = tree["feat"], tree["thr"], tree["left"], tree["right"]
    for _ in range(max_depth + 1):
        go_left = Xbt[feat[node], rows] <= thr[node]
        node = np.where(go_left, left[node], right[node])
    return node


# --------------------------------------------------------------------------- #
# 决策树 / 随机森林
# --------------------------------------------------------------------------- #
class DecisionTreeClassifier:
    """单棵 CART 分类树（基尼准则，直方图实现）。"""

    def __init__(self, max_depth: int = 8, min_samples_leaf: float = 1.0,
                 max_bins: int = 32, min_gain: float = 0.0, random_state: int = 0):
        self.max_depth = int(max_depth)
        self.min_samples_leaf = float(min_samples_leaf)
        self.max_bins = int(max_bins)
        self.min_gain = float(min_gain)
        self.random_state = random_state

    def fit(self, X, y, sample_weight=None):
        y = np.asarray(y, dtype=np.float64).ravel()
        w = np.ones(y.size) if sample_weight is None else np.asarray(sample_weight, float)
        self.mapper_ = BinMapper(self.max_bins).fit(X)
        Xbt = self.mapper_.transform_T(X)
        tree = build_tree(Xbt, self.mapper_.n_bins_, y, w, max_depth=self.max_depth,
                          min_child_weight=self.min_samples_leaf, l2=0.0,
                          criterion="gini", gamma=self.min_gain,
                          rng=np.random.default_rng(self.random_state))
        node = tree["node_of_row"]
        cnt = np.bincount(node, weights=w, minlength=tree["leaf"].size)
        pos = np.bincount(node, weights=y * w, minlength=tree["leaf"].size)
        self.tree_ = tree
        self.n_pos_ = pos
        self.n_tot_ = cnt
        self.prob_ = pos / np.maximum(cnt, EPS)
        self.feature_importances_ = tree["gain"]
        return self

    def predict_proba(self, X):
        Xbt = self.mapper_.transform_T(X)
        node = apply_tree(self.tree_, Xbt, self.max_depth)
        p = self.prob_[node]
        # 理论上不会出现空叶子，保险起见用全局先验兜底
        p = np.where(self.n_tot_[node] > 0, p, float(self.n_pos_.sum() / max(self.n_tot_.sum(), EPS)))
        return np.column_stack([1 - p, p])


class RandomForestClassifier:
    """随机森林：bootstrap 采样 + 每层随机特征子集 + 基尼准则直方图树。

    说明：为了向量化效率，每层统一抽一次特征子集（level-wise 列采样），
    这是 LightGBM/HistGradientBoosting 一类快速实现里的常见近似做法。
    """

    def __init__(self, n_estimators: int = 200, max_depth: int = 16,
                 min_samples_leaf: float = 20.0, max_features: str | float = "sqrt",
                 max_bins: int = 32, bootstrap: bool = True, random_state: int = 0,
                 verbose: bool = False):
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.min_samples_leaf = float(min_samples_leaf)
        self.max_features = max_features
        self.max_bins = int(max_bins)
        self.bootstrap = bootstrap
        self.random_state = random_state
        self.verbose = verbose

    def _n_features(self, F: int) -> int:
        mf = self.max_features
        if mf == "sqrt":
            return max(1, int(np.sqrt(F)))
        if mf == "log2":
            return max(1, int(np.log2(F)))
        if isinstance(mf, float) and 0 < mf <= 1:
            return max(1, int(mf * F))
        return max(1, min(int(mf), F))

    def fit(self, X, y, sample_weight=None):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).ravel()
        n, F = X.shape
        rng = np.random.default_rng(self.random_state)
        self.mapper_ = BinMapper(self.max_bins).fit(X)
        Xbt = self.mapper_.transform_T(X)
        k = self._n_features(F)
        w_all = np.ones(n) if sample_weight is None else np.asarray(sample_weight, float)

        self.trees_ = []
        self.prob_tables_ = []
        oob_sum = np.zeros(n)
        oob_cnt = np.zeros(n)
        importances = np.zeros(F)

        for t in range(self.n_estimators):
            if self.bootstrap:
                sub = rng.integers(0, n, n)
                in_bag = np.zeros(n, dtype=bool)
                in_bag[sub] = True
            else:
                sub = np.arange(n)
                in_bag = np.ones(n, dtype=bool)
            Xb_sub, y_sub, w_sub = Xbt[:, sub], y[sub], w_all[sub]
            tree = build_tree(Xb_sub, self.mapper_.n_bins_, y_sub, w_sub,
                              max_depth=self.max_depth,
                              min_child_weight=self.min_samples_leaf, l2=0.0,
                              criterion="gini", level_colsample=k, rng=rng)
            node = tree["node_of_row"]
            size = tree["leaf"].size
            cnt = np.bincount(node, weights=w_sub, minlength=size)
            pos = np.bincount(node, weights=y_sub * w_sub, minlength=size)
            prob = pos / np.maximum(cnt, EPS)
            tree["prob"] = prob
            tree = compress_tree(tree, self.max_depth)
            self.trees_.append(tree)
            self.prob_tables_.append(tree["prob"])
            importances += tree["gain"]

            if self.bootstrap:
                oob = ~in_bag
                if oob.any():
                    nd = apply_tree(tree, Xbt[:, oob], self.max_depth)
                    oob_sum[oob] += tree["prob"][nd]
                    oob_cnt[oob] += 1
            if self.verbose and (t + 1) % 50 == 0:
                print(f"    [RF] {t + 1}/{self.n_estimators} trees built")

        self.feature_importances_ = importances / max(importances.sum(), EPS)
        self.oob_prediction_ = np.where(oob_cnt > 0, oob_sum / np.maximum(oob_cnt, 1), np.nan)
        return self

    def predict_proba(self, X):
        Xbt = self.mapper_.transform_T(X)
        s = np.zeros(Xbt.shape[1])
        for tree, prob in zip(self.trees_, self.prob_tables_):
            s += prob[apply_tree(tree, Xbt, self.max_depth)]
        p = s / len(self.trees_)
        return np.column_stack([1 - p, p])

    def oob_auroc(self, y):
        from . import metrics as M
        m = ~np.isnan(self.oob_prediction_)
        if m.sum() < 10:
            return float("nan")
        return M.auroc(np.asarray(y)[m], self.oob_prediction_[m])
