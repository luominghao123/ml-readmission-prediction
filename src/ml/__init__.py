"""自研机器学习库（不依赖 scikit-learn）。

模块划分：
    metrics      评价指标（AUROC/AUPRC/Brier/ECE/敏感度@特异度…）
    validation   数据划分、bootstrap 置信区间、DeLong 检验、McNemar 检验、Nadeau-Bengio 校正 t 检验
    linear       标准化 + L2/L1 逻辑回归
    baselines    先验基线、高斯朴素贝叶斯
    trees        直方图 CART 决策树、随机森林
    gbdt         自研直方图梯度提升树（牛顿叶权重，XGBoost 风格）
    mlp          PyTorch 表格深度模型（类别嵌入 + MLP）
    calibration  Platt / Isotonic 重校准、可靠性曲线、Brier 分解
    interpret    置换重要性、PDP/ICE、蒙特卡洛 Shapley、代理模型
    conformal    分裂共形预测（带覆盖率保证）
"""
