"""模型注册表：把 8 个模型族统一到 fit(X, y) / predict_proba(X) 接口。

X 为 FeatureBuilder 输出的稠密设计矩阵 [数值列 | one-hot 列]，
因此置换重要性、PDP、Shapley 等模型无关分析可以对所有模型使用同一套代码。
"""
from __future__ import annotations

import numpy as np

from .config import SEED
from .ml.baselines import GaussianNB, PriorClassifier
from .ml.gbdt import HistGradientBoostingClassifier
from .ml.linear import LogisticRegression
from .ml.mlp import TabularMLPClassifier
from .ml.trees import DecisionTreeClassifier, RandomForestClassifier


class MLPWrapper:
    """给 MLP 套上通用接口：从设计矩阵还原数值列与 one-hot 类别编码。"""

    def __init__(self, n_numeric: int, cat_block_sizes: list[int], mean: np.ndarray,
                 scale: np.ndarray, **kwargs):
        self.n_numeric = int(n_numeric)
        self.cat_block_sizes = [int(s) for s in cat_block_sizes]
        self.mean = np.asarray(mean, dtype=np.float64)
        self.scale = np.asarray(scale, dtype=np.float64)
        self.kwargs = kwargs

    def _split(self, X):
        X = np.asarray(X, dtype=np.float64)
        num = X[:, :self.n_numeric]
        rest = X[:, self.n_numeric:]
        codes = np.empty((X.shape[0], len(self.cat_block_sizes)), dtype=np.int64)
        pos = 0
        for j, s in enumerate(self.cat_block_sizes):
            codes[:, j] = np.argmax(rest[:, pos:pos + s], axis=1)
            pos += s
        return (num - self.mean) / self.scale, codes

    def fit(self, X, y):
        xn, xc = self._split(X)
        self.mlp_ = TabularMLPClassifier(**self.kwargs).fit(
            xn, xc, y, cardinalities=list(self.cat_block_sizes))
        return self

    def predict_proba(self, X):
        xn, xc = self._split(X)
        return self.mlp_.predict_proba(xn, xc)


# --------------------------------------------------------------------------- #
# 各模型超参数（写在明处，便于复查）
# --------------------------------------------------------------------------- #
def make_logreg_l2(seed: int = SEED):
    return LogisticRegression(l2=1.0, max_iter=500)


def make_logreg_l1(seed: int = SEED):
    return LogisticRegression(l1=0.01, max_iter=1000)


def make_logreg_balanced(seed: int = SEED):
    return LogisticRegression(l2=1.0, class_weight="balanced", max_iter=500)


def make_gnb(seed: int = SEED):
    return GaussianNB()


def make_prior(seed: int = SEED):
    return PriorClassifier()


def make_dtree(seed: int = SEED):
    return DecisionTreeClassifier(max_depth=8, min_samples_leaf=50.0, random_state=seed)


def make_rf(seed: int = SEED):
    return RandomForestClassifier(n_estimators=300, max_depth=14, min_samples_leaf=20.0,
                                  max_features="sqrt", random_state=seed)


def make_gbdt(seed: int = SEED):
    """默认配置（若存在网格搜索结果，脚本 04 会改用搜索结果）。"""
    return HistGradientBoostingClassifier(
        n_estimators=300, learning_rate=0.07, max_depth=6, l2_leaf_reg=1.0,
        min_child_weight=5.0, subsample=0.5, colsample_bytree=0.4,
        max_bins=32, random_state=seed)


def make_gbdt_balanced(seed: int = SEED):
    return HistGradientBoostingClassifier(
        n_estimators=300, learning_rate=0.07, max_depth=6, l2_leaf_reg=1.0,
        min_child_weight=5.0, subsample=0.5, colsample_bytree=0.4,
        max_bins=32, class_weight="balanced", random_state=seed)


def make_mlp(seed: int = SEED, **overrides):
    kw = dict(hidden=(256, 128), dropout=0.3, lr=1e-3, weight_decay=1e-4,
              batch_size=2048, max_epochs=20, patience=3,
              class_weight="balanced", random_state=seed)
    kw.update(overrides)
    return kw


# 需要 MLPWrapper 包装的模型名
MLP_MODELS = {"mlp", "mlp_unweighted"}

MODEL_FACTORIES = {
    "prior": make_prior,
    "gnb": make_gnb,
    "logreg_l2": make_logreg_l2,
    "logreg_l1": make_logreg_l1,
    "logreg_balanced": make_logreg_balanced,
    "dtree": make_dtree,
    "rf": make_rf,
    "gbdt": make_gbdt,
    "gbdt_balanced": make_gbdt_balanced,
}

MODEL_LABELS = {
    "prior": "Prior (baseline)",
    "gnb": "GaussianNB",
    "logreg_l2": "LogReg-L2",
    "logreg_l1": "LogReg-L1",
    "logreg_balanced": "LogReg-L2 (balanced)",
    "dtree": "DecisionTree",
    "rf": "RandomForest",
    "gbdt": "HistGBDT (ours)",
    "gbdt_balanced": "HistGBDT (balanced)",
    "mlp": "MLP+Embeddings",
}


def build_mlp(design_meta: dict, seed: int = SEED, **overrides) -> MLPWrapper:
    """按设计矩阵元信息构造 MLP 包装器。"""
    import pandas as pd  # noqa: F401  (保持依赖显式)

    return MLPWrapper(
        n_numeric=design_meta["n_numeric"],
        cat_block_sizes=design_meta["cat_block_sizes"],
        mean=design_meta["mean"],
        scale=design_meta["scale"],
        **make_mlp(seed=seed, **overrides),
    )
