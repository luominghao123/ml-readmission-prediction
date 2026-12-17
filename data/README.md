# 数据说明

## 来源

**Diabetes 130-US hospitals for years 1999–2008**

- 出处：UCI Machine Learning Repository, dataset id = 296
  <https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008>
- 原始文件：`dataset_diabetes.zip`（含 `diabetic_data.csv` 与 `IDs_mapping.csv`）
- 许可：CC BY 4.0
- 规模：101,766 次住院记录，50 个原始字段，涉及 130 家美国医院、1999–2008 年的
  糖尿病住院患者；共 69,984 名患者（清洗后 69,987 名患者的记录保留在建模数据中）。

## 字段要点

| 字段 | 含义 |
| --- | --- |
| `encounter_id` | 一次住院的唯一编号 |
| `patient_nbr` | 患者编号（**同一患者可能多次住院，最多 40 次**） |
| `readmitted` | 是否再入院：`NO` / `>30` / `<30`（天） |
| `time_in_hospital` | 本次住院天数 |
| `num_lab_procedures`, `num_procedures`, `num_medications` | 检查、操作、用药数量 |
| `number_outpatient/emergency/inpatient` | 本次住院之前一年内的门诊/急诊/住院次数 |
| `diag_1..3` | 主诊断与两个次诊断（ICD-9 编码） |
| `discharge_disposition_id` | 出院去向（对应 `IDs_mapping.csv` 的说明） |
| 23 个药物列 | 各类糖尿病药物的剂量变化（No / Steady / Up / Down） |

## 目标变量

`readmitted == '<30'` → 正类（30 天内再入院）。清洗后的正类比例为 **11.39%**
（负正比约 7.78:1），是典型的类别不平衡场景。

## 本项目的清洗决策（对应 scripts/02_eda.py 的清洗报告）

| 步骤 | 影响行数 | 理由 |
| --- | --- | --- |
| 映射 `?` → NaN | — | 原始数据用 `?` 表示缺失 |
| 剔除 `discharge_disposition_id ∈ {11,13,14,19,20,21}` | 2,423 | 死亡/临终关怀出院，患者不可能再次入院 |
| 剔除 `gender == 'Unknown/Invalid'` | 3 | 仅 3 条，无法使用 |
| 丢弃 `weight`(96.9% 缺失)、`payer_code`(39.6% 缺失)、`encounter_id` | — | 缺失率过高 / 标识列 |
| 23 个药物列聚合为 4 个特征 | — | 其中多列全为常量，聚合后信息更集中 |

清洗后保留 **99,340** 条记录、**69,987** 名患者，其中 16,341 名患者出现过多次住院。

## 关于泄露

因为同一患者可能多次住院，按样本随机划分会让同一患者同时出现在训练集与测试集。
本项目**正式协议一律按 `patient_nbr` 分组划分**；`scripts/08_leakage_experiment.py`
专门量化了随机划分带来的乐观偏差。
