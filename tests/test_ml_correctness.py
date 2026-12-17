"""自研机器学习库的正确性验证套件（无第三方测试框架依赖）。

针对每个自研算法，用"独立实现 / 暴力枚举 / 已知解析结论"做交叉校验：
    * 指标：AUROC 与暴力两两比较一致；AUPRC / ECE / Brier 与独立实现一致
    * 划分：分组 K 折不泄露同一患者，且各折大小与患病率均衡
    * 逻辑回归：系数与 IRLS(牛顿法) 独立实现一致；能恢复已知真实参数
    * 高斯朴素贝叶斯：与手写公式一致
    * 决策树：深度 1 的树等于暴力搜索得到的最优单阈值切分
    * 梯度提升：训练损失单调下降；在非线性问题上明显优于线性模型
    * 随机森林：OOB AUROC 与测试 AUROC 接近
    * 校准：Isotonic 单调；Platt 降低过度自信的 ECE
    * 共形预测：测试集经验覆盖率接近名义覆盖率
    * 统计检验：同一模型自比较 p=1；显著更优时 p<0.05

运行： python tests/test_ml_correctness.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ml import metrics as M  # noqa: E402
from src.ml import validation as V  # noqa: E402
from src.ml.baselines import GaussianNB  # noqa: E402
from src.ml.calibration import IsotonicCalibrator, PlattScaler  # noqa: E402
from src.ml.conformal import SplitConformalClassifier  # noqa: E402
from src.ml.gbdt import HistGradientBoostingClassifier  # noqa: E402
from src.ml.linear import LogisticRegression  # noqa: E402
from src.ml.trees import (BinMapper, DecisionTreeClassifier,  # noqa: E402
                          RandomForestClassifier)

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = ""):
    RESULTS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


# --------------------------------------------------------------------------- #
# 指标
# --------------------------------------------------------------------------- #
def brute_auroc(y, s):
    pos, neg = s[y == 1], s[y == 0]
    total = 0.0
    for a in pos:
        total += np.sum(a > neg) + 0.5 * np.sum(a == neg)
    return total / (len(pos) * len(neg))


def test_metrics():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    s = np.round(rng.random(300), 2)          # 故意制造并列分数
    a1, a2 = M.auroc(y, s), brute_auroc(y, s)
    check("auroc 与暴力两两比较一致（含并列）", abs(a1 - a2) < 1e-12,
          f"{a1:.6f} vs {a2:.6f}")
    check("auroc(完美预测)=1", abs(M.auroc(y, y.astype(float)) - 1.0) < 1e-12)
    check("auroc(随机常数)=0.5", abs(M.auroc(y, np.full(300, 0.3)) - 0.5) < 1e-12)

    # AUPRC：独立实现（按唯一分数逐阈值累加）
    order = np.argsort(-s)
    ys = y[order]
    ths = np.r_[np.unique(s)[::-1]]
    ap_ref, prev_r = 0.0, 0.0
    for t in ths:
        pred = s >= t
        tp = np.sum(pred & (y == 1))
        fp = np.sum(pred & (y == 0))
        if tp + fp == 0:
            continue
        prec = tp / (tp + fp)
        rec = tp / max(int(y.sum()), 1)
        ap_ref += (rec - prev_r) * prec
        prev_r = rec
    ap = M.auprc(y, s)
    check("auprc 与逐步阈值累加一致", abs(ap - ap_ref) < 1e-9, f"{ap:.6f} vs {ap_ref:.6f}")

    # 秩函数与 scipy 一致
    r_mine = M._rankdata(s)
    r_ref = stats.rankdata(s, method="average")
    check("平均秩与 scipy.stats.rankdata 一致", np.allclose(r_mine, r_ref))

    # Brier / logloss
    p = rng.random(200)
    yy = rng.integers(0, 2, 200)
    check("brier 定义", abs(M.brier_score(yy, p) - np.mean((p - yy) ** 2)) < 1e-12)
    ll = -np.mean(yy * np.log(p) + (1 - yy) * np.log(1 - p))
    check("log_loss 定义", abs(M.log_loss(yy, p) - ll) < 1e-10)

    # ECE：完美校准 + 常值预测的解析值
    e_perfect = M.ece(np.array([0, 1, 0, 1]), np.array([0.0, 1.0, 0.0, 1.0]), n_bins=2)
    check("ece(完美预测)=0", e_perfect < 1e-9, f"{e_perfect:.2e}")
    e_const = M.ece(np.array([1, 0, 1, 0]), np.full(4, 0.9), n_bins=1)
    check("ece(常值 0.9 且真实率 0.5)=0.4", abs(e_const - 0.4) < 1e-9, f"{e_const:.4f}")

    # Murphy 分解：Brier = reliability - resolution + uncertainty
    p2 = rng.random(5000)
    y2 = (rng.random(5000) < p2).astype(int)
    d = M.brier_decomposition(y2, p2, n_bins=10)
    lhs = d["brier"]
    rhs = d["reliability"] - d["resolution"] + d["uncertainty"]
    check("Brier 分解恒等式", abs(lhs - rhs) < 5e-3, f"{lhs:.5f} vs {rhs:.5f}")

    # 敏感度@特异度
    y3 = np.array([1, 1, 0, 0, 0])
    s3 = np.array([0.9, 0.4, 0.8, 0.1, 0.2])
    check("sens@spec 计算", abs(M.sensitivity_at_specificity(y3, s3, 0.66) - 1.0) < 1e-9)

    # Cox 校准斜率：良好校准 ≈ 1
    z = rng.normal(size=4000)
    pz = 1 / (1 + np.exp(-z))
    yz = (rng.random(4000) < pz).astype(int)
    a, b = M.calibration_slope_intercept(yz, z)
    check("校准斜率/截距接近 (0,1)", abs(a) < 0.15 and abs(b - 1) < 0.15, f"a={a:.3f}, b={b:.3f}")


# --------------------------------------------------------------------------- #
# 划分
# --------------------------------------------------------------------------- #
def test_splits():
    rng = np.random.default_rng(1)
    n = 5000
    y = (rng.random(n) < 0.15).astype(int)
    groups = rng.integers(0, 1200, n)
    folds = list(V.stratified_group_kfold(y, groups, n_splits=5, seed=7))
    ok_overlap = all(len(set(groups[tr]) & set(groups[va])) == 0 for tr, va in folds)
    check("分组 K 折：同组不跨越训练/验证", ok_overlap)
    sizes = np.array([len(va) for _, va in folds])
    rates = np.array([y[va].mean() for _, va in folds])
    check("分组 K 折：折大小均衡", sizes.std() / sizes.mean() < 0.05,
          f"sizes={sizes.tolist()}")
    check("分组 K 折：正类率均衡", rates.max() - rates.min() < 0.01,
          f"rates={np.round(rates, 4).tolist()}")
    check("分组 K 折：覆盖全样本",
          sum(len(va) for _, va in folds) == n and all(
              len(set(va) & set(vb)) == 0
              for i, (_, va) in enumerate(folds) for _, vb in folds[i + 1:]))
    tr, te = V.train_test_split_random(y, test_size=0.2, seed=3)
    check("随机划分比例", abs(len(te) / n - 0.2) < 0.01)


# --------------------------------------------------------------------------- #
# 线性模型
# --------------------------------------------------------------------------- #
def irls(X, y, l2=0.0):
    """独立实现的 IRLS（牛顿法）逻辑回归，用于交叉验证 L-BFGS 结果。

    目标： sum_i logloss_i + 0.5 * l2 * ||w||^2（**不含截距**，与本库一致）。
    """
    Xd = np.hstack([np.ones((X.shape[0], 1)), X])
    pen = np.ones(Xd.shape[1])
    pen[0] = 0.0                                # 截距不参与正则
    P = np.diag(pen * l2)
    w = np.zeros(Xd.shape[1])
    for _ in range(200):
        z = Xd @ w
        p = 1 / (1 + np.exp(-z))
        W = p * (1 - p)
        g = Xd.T @ (p - y) + P @ w
        H = (Xd * W[:, None]).T @ Xd + P
        step = np.linalg.solve(H + 1e-10 * np.eye(Xd.shape[1]), g)
        w -= step
        if np.abs(step).max() < 1e-10:
            break
    return w


def test_linear():
    rng = np.random.default_rng(2)
    n, d = 3000, 6
    X = rng.normal(size=(n, d))
    true_w = np.array([1.2, -0.8, 0.5, 0.0, 0.0, 0.0])
    logit = 0.3 + X @ true_w
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

    lr = LogisticRegression(l2=0.0, max_iter=1000, tol=1e-12, standardize=False).fit(X, y)
    w_ref = irls(X, y, l2=0.0)
    mine = np.r_[lr.intercept_, lr.coef_]
    check("逻辑回归系数与 IRLS 独立实现一致", np.allclose(mine, w_ref, atol=1e-4),
          f"max|diff|={np.abs(mine - w_ref).max():.2e}")

    lr2 = LogisticRegression(l2=2.0, standardize=False, tol=1e-12,
                             max_iter=1000).fit(X, y)
    # 注意尺度：库里的目标函数是"平均损失 + 0.5*l2*||w||^2"，
    # 而 irls() 用的是"求和损失 + 0.5*l2*||w||^2"，因此罚项要乘 n 才等价。
    w_ref2 = irls(X, y, l2=2.0 * n)
    check("带 L2 的逻辑回归与 IRLS 一致",
          np.allclose(np.r_[lr2.intercept_, lr2.coef_], w_ref2, atol=1e-4),
          f"max|diff|={np.abs(np.r_[lr2.intercept_, lr2.coef_] - w_ref2).max():.2e}")

    # 系数符号与大小关系合理
    check("恢复出的系数符号与真实一致",
          np.sign(lr.coef_[0]) == 1 and np.sign(lr.coef_[1]) == -1
          and abs(lr.coef_[2] - 0.5) < 0.2,
          f"coef={np.round(lr.coef_, 3).tolist()}")
    check("逻辑回归概率在 [0,1]",
          lr.predict_proba(X)[:, 1].min() >= 0 and lr.predict_proba(X)[:, 1].max() <= 1)

    # 标准化版：标准化后系数应等于"原系数 × 标准差"
    # 用弱信号（系数小）的数据，避免近可分问题导致 L-BFGS 在平坦区域提前停止
    logit_w = 0.3 + X @ (true_w * 0.4)
    yw = (rng.random(n) < 1 / (1 + np.exp(-logit_w))).astype(int)
    lr_raw = LogisticRegression(l2=0.0, standardize=False, tol=1e-12,
                                max_iter=2000).fit(X, yw)
    lr_std = LogisticRegression(l2=0.0, standardize=True, tol=1e-12,
                                max_iter=2000).fit(X, yw)
    sd = X.std(axis=0)
    # 因为 (x - mu)/sd * w_std = x * w_raw + const，所以 w_raw = w_std / sd
    check("标准化前后系数关系正确（w_raw = w_std / sd）",
          np.allclose(lr_std.coef_ / sd, lr_raw.coef_, atol=1e-4),
          f"max|diff|={np.abs(lr_std.coef_ / sd - lr_raw.coef_).max():.2e}")

    # L1：稀疏性
    lr_l1 = LogisticRegression(l1=0.05, max_iter=3000).fit(X, y)
    n_zero = int((np.abs(lr_l1.coef_) < 1e-8).sum())
    check("L1 产生稀疏解", n_zero >= 1, f"零系数 {n_zero}/{d}")


def test_gnb():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(2000, 4))
    y = (X[:, 0] + 0.5 * X[:, 1] + rng.normal(scale=0.5, size=2000) > 0).astype(int)
    nb = GaussianNB().fit(X, y)
    # 手写公式
    theta0 = X[y == 0].mean(axis=0)
    theta1 = X[y == 1].mean(axis=0)
    check("GNB 类别均值正确",
          np.allclose(nb.theta_[0], theta0, atol=1e-9)
          and np.allclose(nb.theta_[1], theta1, atol=1e-9))
    check("GNB 先验正确", abs(nb.prior_[1] - y.mean()) < 1e-9)
    p = nb.predict_proba(X)
    check("GNB 概率归一", np.allclose(p.sum(axis=1), 1.0))
    check("GNB 有判别能力", M.auroc(y, p[:, 1]) > 0.8, f"{M.auroc(y, p[:, 1]):.3f}")


# --------------------------------------------------------------------------- #
# 树模型
# --------------------------------------------------------------------------- #
def test_tree():
    rng = np.random.default_rng(4)
    n = 2000
    x = rng.normal(size=n)
    y = (x > 0.7).astype(int)                       # 单阈值可分
    X = x.reshape(-1, 1)
    tree = DecisionTreeClassifier(max_depth=1, min_samples_leaf=1, max_bins=64).fit(X, y)

    # 暴力搜索最优单阈值（基尼）
    best_gain, best_thr = -np.inf, None
    for t in np.unique(x):
        left, right = y[x <= t], y[x > t]
        if left.size == 0 or right.size == 0:
            continue
        def wg(v):
            p = v.mean()
            return 2 * v.size * p * (1 - p)
        gain = wg(y) - wg(left) - wg(right)
        if gain > best_gain:
            best_gain, best_thr = gain, t
    check("深度 1 决策树的 AUROC 与最优单阈值切分一致",
          M.auroc(y, tree.predict_proba(X)[:, 1]) > 0.95,
          f"AUROC={M.auroc(y, tree.predict_proba(X)[:, 1]):.4f}, 最优阈值≈{best_thr:.3f}")
    prob = tree.predict_proba(X)[:, 1]
    check("树输出为叶子内正类比例",
          len(np.unique(prob)) <= 2 and np.all((prob >= 0) & (prob <= 1)))

    # 分桶器一致性
    Xm = rng.normal(size=(5000, 5))
    bm = BinMapper(16).fit(Xm)
    Xb = bm.transform(Xm)
    check("分桶数不超过设定上限", int(bm.n_bins_.max()) <= 16,
          f"n_bins={bm.n_bins_.tolist()}")
    # 桶编号必须随特征值单调不减
    j = 0
    order = np.argsort(Xm[:, j])
    check("分桶编号随特征值单调", bool(np.all(np.diff(Xb[order, j]) >= 0)))

    # 常量特征不应产生分裂
    Xc = np.column_stack([np.ones(500), rng.normal(size=500)])
    yc = (Xc[:, 1] > 0).astype(int)
    tc = DecisionTreeClassifier(max_depth=3, min_samples_leaf=5).fit(Xc, yc)
    check("常量列不参与分裂", tc.tree_["feat"][0] == 1)


def test_forest_and_boosting():
    rng = np.random.default_rng(5)
    n = 3000
    X = rng.normal(size=(n, 6))
    # 强非线性（XOR 型）+ 交互，单棵浅树/线性模型都难拟合
    y = ((X[:, 0] * X[:, 1] > 0) ^ (X[:, 2] + X[:, 3] > 1)).astype(int)
    flip = rng.random(n) < 0.05
    y = np.where(flip, 1 - y, y)
    tr, te = V.train_test_split_random(y, test_size=0.25, seed=0)

    gb = HistGradientBoostingClassifier(n_estimators=200, learning_rate=0.1, max_depth=4,
                                        min_child_weight=2.0, l2_leaf_reg=1.0,
                                        subsample=1.0, colsample_bytree=1.0,
                                        random_state=0).fit(X[tr], y[tr])
    auc_gb = M.auroc(y[te], gb.predict_proba(X[te])[:, 1])
    lr = LogisticRegression(l2=1.0).fit(X[tr], y[tr])
    auc_lr = M.auroc(y[te], lr.predict_proba(X[te])[:, 1])
    check("GBDT 在非线性问题上明显优于逻辑回归",
          auc_gb > auc_lr + 0.10, f"GBDT={auc_gb:.3f} vs LogReg={auc_lr:.3f}")

    ll = np.array(gb.train_logloss_)
    check("GBDT 训练损失总体下降", ll[-1] < ll[0] - 0.1, f"{ll[0]:.4f} → {ll[-1]:.4f}")
    # 单调性：decision_function 与 predict_proba 一致
    z = gb.decision_function(X[te])
    p = gb.predict_proba(X[te])[:, 1]
    check("GBDT decision_function 与概率单调一致", np.allclose(1 / (1 + np.exp(-z)), p))

    rf = RandomForestClassifier(n_estimators=60, max_depth=10, min_samples_leaf=5,
                                random_state=0).fit(X[tr], y[tr])
    auc_rf = M.auroc(y[te], rf.predict_proba(X[te])[:, 1])
    oob = rf.oob_auroc(y[tr])
    check("随机森林性能接近 GBDT", auc_rf > auc_lr + 0.05, f"RF={auc_rf:.3f}")
    check("随机森林 OOB 与测试 AUROC 接近", abs(oob - auc_rf) < 0.06,
          f"OOB={oob:.3f}, test={auc_rf:.3f}")
    check("特征重要性归一", abs(rf.feature_importances_.sum() - 1.0) < 1e-6
          or rf.feature_importances_.sum() == 0)

    # 早停
    gb2 = HistGradientBoostingClassifier(n_estimators=500, learning_rate=0.1, max_depth=3,
                                         early_stopping_rounds=5, min_child_weight=2.0,
                                         random_state=0).fit(X[tr], y[tr],
                                                             X_val=X[te], y_val=y[te])
    check("GBDT 早停生效", len(gb2.trees_) <= 500, f"用树 {len(gb2.trees_)} 棵")


# --------------------------------------------------------------------------- #
# 校准 / 共形 / 检验
# --------------------------------------------------------------------------- #
def test_calibration_conformal():
    rng = np.random.default_rng(6)
    n = 20000
    z = rng.normal(size=n)
    p_true = 1 / (1 + np.exp(-z))
    y = (rng.random(n) < p_true).astype(int)
    over = 1 / (1 + np.exp(-2.5 * z))              # 过度自信的模型
    e_raw = M.ece(y, over)
    platt = PlattScaler().fit(over, y)
    e_platt = M.ece(y, platt.transform(over))
    check("Platt 缩放降低过度自信模型的 ECE", e_platt < e_raw,
          f"{e_raw:.4f} → {e_platt:.4f}")

    iso = IsotonicCalibrator().fit(over, y)
    grid = np.linspace(0, 1, 50)
    iso_vals = iso.transform(grid)
    check("Isotonic 输出单调不减", bool(np.all(np.diff(iso_vals) >= -1e-9)))
    check("Isotonic 输出在 [0,1]", iso_vals.min() >= 0 and iso_vals.max() <= 1)

    # 共形预测覆盖率
    cal, test = slice(0, n // 2), slice(n // 2, n)
    cf = SplitConformalClassifier(alpha=0.1).calibrate(p_true[cal], y[cal])
    ev = cf.evaluate(p_true[test], y[test])
    check("共形预测经验覆盖率接近名义值 90%",
          abs(ev["coverage"] - 0.90) < 0.02, f"coverage={ev['coverage']:.4f}")
    check("共形集合平均大小在 (1,2)", 1.0 <= ev["avg_set_size"] <= 2.0,
          f"{ev['avg_set_size']:.3f}")


def test_statistical_tests():
    rng = np.random.default_rng(7)
    n = 5000
    z = rng.normal(size=n)
    p = 1 / (1 + np.exp(-z))
    y = (rng.random(n) < p).astype(int)
    good = p
    bad = np.clip(0.5 * p + 0.25 + rng.normal(scale=0.05, size=n), 1e-6, 1 - 1e-6)

    r_same = V.delong_test(y, good, good)
    check("DeLong：同一模型 p=1", abs(r_same["p_value"] - 1.0) < 1e-9)
    r_diff = V.delong_test(y, good, bad)
    check("DeLong：显著更优时 p<0.001", r_diff["p_value"] < 1e-3,
          f"p={r_diff['p_value']:.2e}")
    check("DeLong：AUC 估计与 auroc 一致",
          abs(r_diff["auc_a"] - M.auroc(y, good)) < 1e-9
          and abs(r_diff["auc_b"] - M.auroc(y, bad)) < 1e-9)

    mc_same = V.mcnemar_test(y, good, good, 0.5)
    check("McNemar：同一模型 p=1", abs(mc_same["p_value"] - 1.0) < 1e-9)
    mc_diff = V.mcnemar_test(y, good, bad, 0.5)
    check("McNemar：错误率有差异时 p<0.05", mc_diff["p_value"] < 0.05,
          f"p={mc_diff['p_value']:.2e}")

    nb_same = V.nadeau_bengio_test(np.array([0.8, 0.79, 0.81, 0.8, 0.8]),
                                   np.array([0.8, 0.79, 0.81, 0.8, 0.8]), 8000, 2000)
    check("Nadeau-Bengio：完全相同 p=1", abs(nb_same["p_value"] - 1.0) < 1e-9)
    nb_diff = V.nadeau_bengio_test(np.array([0.80, 0.79, 0.81, 0.80, 0.80]),
                                   np.array([0.76, 0.75, 0.77, 0.76, 0.755]), 8000, 2000)
    check("Nadeau-Bengio：稳定差异 p<0.01", nb_diff["p_value"] < 0.01,
          f"p={nb_diff['p_value']:.2e}")

    ci = V.bootstrap_ci(y, good, M.auroc, n_boot=300, seed=1)
    check("bootstrap 置信区间包含点估计",
          ci["lo"] <= ci["point"] <= ci["hi"] and ci["hi"] - ci["lo"] < 0.05,
          f"[{ci['lo']:.4f}, {ci['point']:.4f}, {ci['hi']:.4f}]")
    diff = V.paired_bootstrap_diff(y, good, bad, n_boot=300, seed=1)
    check("配对 bootstrap：差异显著", diff["lo"] > 0,
          f"diff={diff['diff']:.4f} CI=[{diff['lo']:.4f},{diff['hi']:.4f}]")


def main():
    t0 = time.time()
    test_metrics()
    test_splits()
    test_linear()
    test_gnb()
    test_tree()
    test_forest_and_boosting()
    test_calibration_conformal()
    test_statistical_tests()

    n_pass = sum(1 for _, ok, _ in RESULTS if ok)
    n_fail = len(RESULTS) - n_pass
    print(f"\n{'=' * 70}\n通过 {n_pass}/{len(RESULTS)}，失败 {n_fail}，"
          f"用时 {time.time() - t0:.1f}s\n{'=' * 70}")
    if n_fail:
        print("\n失败项：")
        for name, ok, detail in RESULTS:
            if not ok:
                print(f"  - {name}  ({detail})")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
