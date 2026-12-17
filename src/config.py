"""全局配置：路径、随机种子、实验超参数。

所有脚本都从这里读取路径与常量，保证可复现（固定随机种子）。
"""
from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- #
# 路径
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_EXTRACTED = DATA_RAW / "extracted" / "dataset_diabetes"
DATA_PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
TABLES = RESULTS / "tables"
PREDICTIONS = RESULTS / "predictions"
MODELS = RESULTS / "models"

for _p in (DATA_RAW, DATA_PROCESSED, FIGURES, TABLES, PREDICTIONS, MODELS):
    _p.mkdir(parents=True, exist_ok=True)

RAW_CSV = DATA_EXTRACTED / "diabetic_data.csv"
RAW_MAPPING = DATA_EXTRACTED / "IDs_mapping.csv"
DATASET_ZIP = DATA_RAW / "dataset_diabetes.zip"

# UCI 数据源（注意：本机 pip/https 被拦截，UCI 的 http 镜像可用）
DATA_URL = "http://archive.ics.uci.edu/ml/machine-learning-databases/00296/dataset_diabetes.zip"

# --------------------------------------------------------------------------- #
# 实验常量
# --------------------------------------------------------------------------- #
SEED = 20241220          # 全局随机种子
N_SPLITS = 5             # 交叉验证折数
TEST_SIZE = 0.20         # 独立测试集比例（按患者分组划分）
N_BOOTSTRAP = 1000       # bootstrap 重采样次数

# 代价敏感决策参数（美元，取自已发表再入院经济学文献的保守估计）
COST_FN = 15000.0        # 漏掉一次真实再入院（假阴性）的代价
COST_FP = 1500.0         # 对未再入院者多做一次干预（假阳性）的代价

# 业务约束：模型在 90% 特异度下的敏感度
TARGET_SPECIFICITY = 0.90

# 健康/死亡出院结局，无法再入院，建模前需剔除
EXCLUDED_DISCHARGE_IDS = (11, 13, 14, 19, 20, 21)

TARGET = "readmitted_30d"      # 二分类目标列名：30 天内再入院 = 1
GROUP_COL = "patient_nbr"      # 分组列（同一患者多次就诊不能跨越训练/测试集）
