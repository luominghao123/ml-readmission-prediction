"""数据层：清洗 → 领域特征工程 → 泄露安全编码。

数据来源：UCI "Diabetes 130-US hospitals for years 1999-2008"
（101,766 次住院，50 个原始字段，目标 = 30 天内是否再入院）。

本模块做三件事：
1. `load_raw` / `clean`：把 '?' 识别为缺失、剔除必然无法再入院的住院记录
   （死亡/临终关怀出院），并记录每一步删除的样本量。
2. `engineer`：把 ICD-9 诊断码按临床章节分组、把 23 个糖尿病药物列聚合、
   构造住院利用率与用药变化等字段。
3. `FeatureBuilder`：只在训练集上拟合类别字典，输出（数值列 + one-hot）设计
   矩阵；同时给出类别编码矩阵供神经网络嵌入层使用。

关键防泄露设计：同一患者（patient_nbr）可能多次住院，最多 40 次。若按样本
随机划分，同一患者会同时出现在训练与测试集，导致指标虚高。因此主实验一律
使用"按患者分组"的划分。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import EXCLUDED_DISCHARGE_IDS, GROUP_COL, RAW_CSV, TARGET

# --------------------------------------------------------------------------- #
# 1. 读取与清洗
# --------------------------------------------------------------------------- #
DRUG_COLS = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
    "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
    "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide",
    "examide", "citoglipton", "insulin", "glyburide-metformin",
    "glipizide-metformin", "glimepiride-pioglitazone", "metformin-rosiglitazone",
    "metformin-pioglitazone",
]

DROP_COLS = ["encounter_id", "weight", "payer_code"] + DRUG_COLS


def load_raw() -> pd.DataFrame:
    """读原始 CSV，把 '?' 当作缺失值。"""
    df = pd.read_csv(RAW_CSV, na_values=["?"], low_memory=False)
    return df


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """清洗：记录每一步删除的行数，返回 (df, 报告)。"""
    report: dict[str, int | float] = {"raw_rows": int(len(df))}
    df = df.copy()

    report["duplicate_encounter_id"] = int(df["encounter_id"].duplicated().sum())
    df = df.drop_duplicates(subset="encounter_id")

    before = len(df)
    df = df[~df["discharge_disposition_id"].isin(EXCLUDED_DISCHARGE_IDS)]
    report["dropped_death_or_hospice"] = int(before - len(df))

    before = len(df)
    df = df[df["gender"].isin(["Male", "Female"])]
    report["dropped_unknown_gender"] = int(before - len(df))

    report["rows_after_clean"] = int(len(df))
    report["unique_patients"] = int(df["patient_nbr"].nunique())
    report["patients_with_multiple_encounters"] = int(
        (df.groupby("patient_nbr").size() > 1).sum())
    report["max_encounters_per_patient"] = int(df.groupby("patient_nbr").size().max())
    return df.reset_index(drop=True), report


# --------------------------------------------------------------------------- #
# 2. 特征工程
# --------------------------------------------------------------------------- #
def _icd9_main_num(code: str) -> float:
    try:
        return float(str(code).split(".")[0])
    except (ValueError, TypeError):
        return float("nan")


def icd9_chapter(value) -> str:
    """把 ICD-9 诊断码映射到临床章节（领域知识特征）。"""
    if value is None or (isinstance(value, float) and np.isnan(value)) or pd.isna(value):
        return "Missing"
    s = str(value).strip().upper()
    if s.startswith("V"):
        return "Supplementary"
    if s.startswith("E"):
        return "External"
    n = _icd9_main_num(s)
    if np.isnan(n):
        return "Missing"
    n = int(n)
    if n == 250:
        return "Diabetes"
    if 140 <= n <= 239:
        return "Neoplasms"
    if 240 <= n <= 279:
        return "Endocrine"
    if 280 <= n <= 289:
        return "Blood"
    if 290 <= n <= 319:
        return "Mental"
    if 320 <= n <= 389:
        return "Nervous/Sense"
    if 390 <= n <= 459:
        return "Circulatory"
    if 460 <= n <= 519:
        return "Respiratory"
    if 520 <= n <= 579:
        return "Digestive"
    if 580 <= n <= 629:
        return "Genitourinary"
    if 630 <= n <= 679:
        return "Pregnancy"
    if 680 <= n <= 709:
        return "Skin"
    if 710 <= n <= 739:
        return "Musculoskeletal"
    if 740 <= n <= 759:
        return "Congenital"
    if 760 <= n <= 779:
        return "Perinatal"
    if 780 <= n <= 799:
        return "Symptoms"
    if 800 <= n <= 999:
        return "Injury"
    return "Other"


AGE_MIDPOINT = {
    "[0-10)": 5, "[10-20)": 15, "[20-30)": 25, "[30-40)": 35, "[40-50)": 45,
    "[50-60)": 55, "[60-70)": 65, "[70-80)": 75, "[80-90)": 85, "[90-100)": 95,
}

# 出院去向临床分组（依据 IDs_mapping.csv 的官方描述人工归并）
DISCHARGE_GROUP = {
    1: "home", 6: "home_health", 8: "home_health",
    2: "transfer_hospital", 3: "transfer_facility", 4: "transfer_facility",
    5: "transfer_facility", 10: "transfer_facility", 15: "transfer_facility",
    16: "transfer_facility", 17: "transfer_facility", 22: "transfer_facility",
    23: "transfer_facility", 24: "transfer_facility", 27: "transfer_facility",
    28: "transfer_facility", 29: "transfer_facility", 30: "transfer_facility",
    12: "outpatient_return", 9: "outpatient_return",
    7: "left_ama", 25: "unknown", 26: "unknown", 18: "unknown",
}

ADMISSION_TYPE_GROUP = {1: "Emergency", 2: "Urgent", 3: "Elective",
                        4: "Newborn", 5: "Other", 6: "Other", 7: "Other", 8: "Other"}

ADMISSION_SOURCE_GROUP = {
    1: "Referral", 2: "Referral", 3: "Referral",
    4: "Transfer", 5: "Transfer", 6: "Transfer", 10: "Transfer",
    18: "Transfer", 22: "Transfer", 25: "Transfer", 26: "Transfer",
    7: "EmergencyRoom", 8: "Other", 9: "Other", 11: "Other", 12: "Other",
    13: "Other", 14: "Other", 15: "Other", 17: "Other", 19: "Other",
    20: "Other", 21: "Other", 23: "Other", 24: "Other",
}


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """构造建模用字段（保留原始 DataFrame 不变）。"""
    out = pd.DataFrame(index=df.index)

    # ---- 目标 --------------------------------------------------------------
    out[TARGET] = (df["readmitted"] == "<30").astype(np.int8)
    out["readmitted_3class"] = df["readmitted"].astype(str)

    # ---- 分组与切片字段 ----------------------------------------------------
    out[GROUP_COL] = df["patient_nbr"].astype(np.int64)
    out["race"] = df["race"].fillna("Unknown").astype(str)
    out["gender"] = df["gender"].astype(str)
    out["age_range"] = df["age"].astype(str)
    out["age_mid"] = df["age"].map(AGE_MIDPOINT).astype(float)

    # ---- 诊断：ICD-9 章节 + 计数特征 --------------------------------------
    for k in (1, 2, 3):
        out[f"diag_{k}_chapter"] = df[f"diag_{k}"].map(icd9_chapter)
        out[f"diag_{k}_missing"] = df[f"diag_{k}"].isna().astype(np.int8)
    chapter_cols = [f"diag_{k}_chapter" for k in (1, 2, 3)]
    out["n_diag_circulatory"] = (out[chapter_cols] == "Circulatory").sum(axis=1).astype(np.int8)
    out["n_diag_diabetes"] = (out[chapter_cols] == "Diabetes").sum(axis=1).astype(np.int8)
    out["n_diag_missing"] = df[["diag_1", "diag_2", "diag_3"]].isna().sum(axis=1).astype(np.int8)

    # ---- 用药：23 个药物列聚合 --------------------------------------------
    drug_vals = df[DRUG_COLS].fillna("No").astype(str)
    out["n_diabetes_drugs"] = (drug_vals != "No").sum(axis=1).astype(np.int8)
    out["n_drug_changes"] = drug_vals.isin(["Up", "Down"]).sum(axis=1).astype(np.int8)
    out["insulin"] = df["insulin"].astype(str)
    out["metformin"] = df["metformin"].astype(str)
    out["change"] = df["change"].astype(str)
    out["diabetesMed"] = df["diabetesMed"].astype(str)

    # ---- 住院利用率 --------------------------------------------------------
    out["time_in_hospital"] = df["time_in_hospital"].astype(float)
    out["num_lab_procedures"] = df["num_lab_procedures"].astype(float)
    out["num_procedures"] = df["num_procedures"].astype(float)
    out["num_medications"] = df["num_medications"].astype(float)
    out["number_outpatient"] = df["number_outpatient"].astype(float)
    out["number_emergency"] = df["number_emergency"].astype(float)
    out["number_inpatient"] = df["number_inpatient"].astype(float)
    out["number_diagnoses"] = df["number_diagnoses"].astype(float)
    prior = out[["number_outpatient", "number_emergency", "number_inpatient"]].sum(axis=1)
    out["total_prior_visits"] = prior
    out["log_prior_visits"] = np.log1p(prior)
    out["inpatient_share"] = out["number_inpatient"] / np.maximum(prior, 1.0)
    out["emergency_share"] = out["number_emergency"] / np.maximum(prior, 1.0)
    out["meds_per_day"] = out["num_medications"] / np.maximum(out["time_in_hospital"], 1.0)
    out["labs_per_day"] = out["num_lab_procedures"] / np.maximum(out["time_in_hospital"], 1.0)

    # ---- 入院/出院分类字段 -------------------------------------------------
    out["admission_type"] = df["admission_type_id"].map(ADMISSION_TYPE_GROUP).fillna("Other")
    out["discharge_disposition"] = (df["discharge_disposition_id"]
                                    .map(DISCHARGE_GROUP).fillna("unknown"))
    out["admission_source"] = (df["admission_source_id"]
                               .map(ADMISSION_SOURCE_GROUP).fillna("Other"))

    # ---- 检验结果 ----------------------------------------------------------
    out["max_glu_serum"] = df["max_glu_serum"].fillna("None").astype(str)
    out["A1Cresult"] = df["A1Cresult"].fillna("None").astype(str)

    # ---- 高基数类别：保留出现最多的若干专科 -------------------------------
    spec = df["medical_specialty"].fillna("Unknown").astype(str)
    top = spec.value_counts().head(8).index.tolist()
    out["medical_specialty_group"] = np.where(spec.isin(top), spec, "Other")
    return out


NUMERIC_FEATURES = [
    "age_mid", "time_in_hospital", "num_lab_procedures", "num_procedures",
    "num_medications", "number_outpatient", "number_emergency", "number_inpatient",
    "number_diagnoses", "total_prior_visits", "log_prior_visits", "inpatient_share",
    "emergency_share", "meds_per_day", "labs_per_day", "n_diabetes_drugs",
    "n_drug_changes", "n_diag_circulatory", "n_diag_diabetes", "n_diag_missing",
]

CATEGORICAL_FEATURES = [
    "race", "gender", "age_range", "admission_type", "discharge_disposition",
    "admission_source", "max_glu_serum", "A1Cresult", "insulin", "metformin",
    "change", "diabetesMed", "diag_1_chapter", "diag_2_chapter", "diag_3_chapter",
    "medical_specialty_group",
]

# 特征家族（用于分组置换重要性）
FEATURE_FAMILIES = {
    "utilization": ["number_outpatient", "number_emergency", "number_inpatient",
                    "total_prior_visits", "log_prior_visits", "inpatient_share",
                    "emergency_share"],
    "index_stay": ["time_in_hospital", "num_lab_procedures", "num_procedures",
                   "num_medications", "meds_per_day", "labs_per_day",
                   "number_diagnoses", "admission_type", "admission_source"],
    "medication": ["n_diabetes_drugs", "n_drug_changes", "insulin", "metformin",
                   "change", "diabetesMed"],
    "diagnosis": ["diag_1_chapter", "diag_2_chapter", "diag_3_chapter",
                  "n_diag_circulatory", "n_diag_diabetes", "n_diag_missing"],
    "lab_result": ["max_glu_serum", "A1Cresult"],
    "demographics": ["age_mid", "age_range", "gender", "race"],
    "disposition": ["discharge_disposition"],
    "specialty": ["medical_specialty_group"],
}


# --------------------------------------------------------------------------- #
# 3. 编码
# --------------------------------------------------------------------------- #
@dataclass
class Design:
    """编码后的设计矩阵集合。"""
    X: np.ndarray            # 数值列(原始尺度) + one-hot，树模型/线性模型用
    feature_names: list[str]
    X_num: np.ndarray        # 仅数值列（MLP 用，已标准化）
    X_cat: np.ndarray        # 类别编码（MLP 嵌入层用）
    cat_names: list[str]
    cardinalities: list[int]
    y: np.ndarray
    groups: np.ndarray
    frame: pd.DataFrame      # 与 X 行对齐的元信息（race/gender/age_range 等）

    def __len__(self):
        return self.X.shape[0]


class FeatureBuilder:
    """类别字典 + one-hot 编码器：只在训练集上拟合。"""

    def __init__(self, numeric: list[str] | None = None,
                 categorical: list[str] | None = None, min_freq: float = 0.01):
        self.numeric = list(numeric or NUMERIC_FEATURES)
        self.categorical = list(categorical or CATEGORICAL_FEATURES)
        self.min_freq = min_freq

    def fit(self, df: pd.DataFrame) -> "FeatureBuilder":
        self.categories_: dict[str, list[str]] = {}
        n = len(df)
        for c in self.categorical:
            vc = df[c].astype(str).value_counts()
            keep = sorted(vc[vc / n >= self.min_freq].index.tolist())
            self.categories_[c] = keep
        # 标准化参数（仅数值列，供 MLP 使用）
        num = df[self.numeric].to_numpy(dtype=np.float64)
        self.mean_ = num.mean(axis=0)
        sd = num.std(axis=0)
        self.scale_ = np.where(sd < 1e-9, 1.0, sd)
        self.feature_names_ = list(self.numeric)
        for c in self.categorical:
            for v in self.categories_[c]:
                self.feature_names_.append(f"{c}={v}")
            self.feature_names_.append(f"{c}=__OTHER__")
        return self

    def _cat_codes(self, df: pd.DataFrame) -> np.ndarray:
        codes = np.zeros((len(df), len(self.categorical)), dtype=np.int64)
        for j, c in enumerate(self.categorical):
            keep = self.categories_[c]
            index = {v: i for i, v in enumerate(keep)}
            other = len(keep)
            col = df[c].astype(str).to_numpy()
            codes[:, j] = [index.get(v, other) for v in col]
        return codes

    def transform(self, df: pd.DataFrame) -> dict:
        num = df[self.numeric].to_numpy(dtype=np.float64)
        codes = self._cat_codes(df)
        blocks = [num]
        for j, c in enumerate(self.categorical):
            k = len(self.categories_[c]) + 1
            oh = np.zeros((len(df), k), dtype=np.float64)
            oh[np.arange(len(df)), codes[:, j]] = 1.0
            blocks.append(oh)
        X = np.hstack(blocks)
        X_num_scaled = (num - self.mean_) / self.scale_
        return {
            "X": X,
            "X_num_scaled": X_num_scaled,
            "X_cat": codes,
            "cardinalities": [len(self.categories_[c]) + 1 for c in self.categorical],
            "feature_names": list(self.feature_names_),
        }


def make_design(df: pd.DataFrame, train_idx: np.ndarray,
                builder: FeatureBuilder | None = None) -> tuple[dict, FeatureBuilder]:
    """在 train_idx 上拟合编码器，然后编码整个 df。"""
    if builder is None:
        builder = FeatureBuilder().fit(df.iloc[train_idx])
    enc = builder.transform(df)
    return {
        "X": enc["X"],
        "X_num_scaled": enc["X_num_scaled"],
        "X_cat": enc["X_cat"],
        "cardinalities": enc["cardinalities"],
        "feature_names": enc["feature_names"],
        "cat_names": builder.categorical,
        "y": df[TARGET].to_numpy(dtype=np.int8),
        "groups": df[GROUP_COL].to_numpy(),
        "frame": df[["race", "gender", "age_range", "age_mid", "discharge_disposition",
                     "readmitted_3class", TARGET, GROUP_COL]],
        # 供 MLPWrapper 还原数值列与类别块
        "n_numeric": len(builder.numeric),
        "cat_block_sizes": [len(builder.categories_[c]) + 1 for c in builder.categorical],
        "mean": builder.mean_.copy(),
        "scale": builder.scale_.copy(),
    }, builder
