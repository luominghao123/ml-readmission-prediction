# 糖尿病住院患者 30 天再入院风险预测

**一个"不依赖 scikit-learn"的端到端机器学习项目：从数据层 → 方法层 → 分析层**

* 数据：UCI *Diabetes 130-US hospitals for years 1999–2008*（101,766 次住院 / 50 字段）
* 任务：二分类，预测本次住院后 30 天内是否再入院（正类占 11.39%）
* 特色：所有算法（逻辑回归、朴素贝叶斯、CART、随机森林、直方图梯度提升树、
  校准、共形预测、DeLong / McNemar / Nadeau-Bengio 检验、Shapley 值…）
  **全部用 numpy / scipy / torch 从零实现**，并配有 53 项正确性验证
* 最好结果：自研直方图 GBDT，测试集 **AUROC 0.6797**（95% CI 0.6678–0.6907）、
  AUPRC 0.2227、Brier 0.0962、ECE 0.0065

---

## 1. 目录结构

```
.
├── run_all.py                    一键复现（可按步骤号单独运行）
├── requirements.txt
├── data/
│   ├── README.md                 数据来源、字段说明、清洗决策记录
│   ├── raw/                      原始 CSV（未入库，脚本自动下载）
│   └── processed/                features.csv.gz（派生特征表）、splits.npz（划分方案）
├── src/
│   ├── config.py                 路径、随机种子、代价参数等全局常量
│   ├── data_pipeline.py          清洗 → 领域特征工程 → 泄露安全编码
│   ├── models.py                 10 个模型的注册表（统一 fit / predict_proba 接口）
│   ├── parallel.py               线程池并行（本机沙箱禁用命名管道，故不用 multiprocessing）
│   ├── viz.py                    绘图风格与保存
│   └── ml/                       ★ 自研机器学习库
│       ├── metrics.py            AUROC / AUPRC / Brier / ECE / 敏感度@特异度 / Cox 校准斜率
│       ├── validation.py         分组分层 K 折 / bootstrap CI / DeLong / McNemar / Nadeau-Bengio
│       ├── linear.py             标准化 + L2 / L1 正则逻辑回归（L-BFGS-B + FISTA）
│       ├── baselines.py          先验基线、高斯朴素贝叶斯
│       ├── trees.py              分位数分桶 + 直方图 CART + 随机森林
│       ├── gbdt.py               直方图梯度提升树（二阶牛顿近似，XGBoost 风格）
│       ├── mlp.py                PyTorch 表格深度模型（类别嵌入 + MLP + 早停）
│       ├── calibration.py        Platt / Isotonic 重校准、可靠性曲线、Brier 分解
│       ├── interpret.py          分组置换重要性、PDP/ICE、分组蒙特卡洛 Shapley、代理模型
│       └── conformal.py          分裂共形预测（分布无关覆盖率保证）
├── scripts/                      01→08 按顺序组成完整流水线
├── tests/
│   └── test_ml_correctness.py    53 项正确性验证（暴力枚举 / 独立实现交叉校验）
└── results/
    ├── tables/                   全部结果表（CSV / JSON / TXT）
    ├── figures/                  全部图（PNG）
    ├── predictions/              每个模型的折外预测与测试集预测（.npy，可复算任何指标）
    └── models/                   4 个代表模型的序列化文件（供可解释性分析复用）
```

## 2. 环境与复现

```bash
pip install -r requirements.txt     # numpy pandas scipy matplotlib torch joblib

python run_all.py --list            # 查看步骤
python run_all.py                   # 全流程（约 30–45 分钟，取决于机器）
python run_all.py 05 06 07          # 只跑指定步骤（复用已保存的预测，很快）

python tests/test_ml_correctness.py # 方法层正确性验证（53 项，约 5 秒）
```

| 步骤 | 脚本 | 作用 | 典型耗时 |
| --- | --- | --- | --- |
| 01 | `01_download_data.py` | 下载并解压 UCI 数据（幂等） | 秒级 |
| 02 | `02_eda.py` | 清洗报告 + 6 组 EDA 图 + 3 张表 | 1 分钟 |
| 03 | `03_preprocess.py` | 生成分组 / 随机两套划分与 5 折 CV 折 | 0.5 分钟 |
| 04a | `04a_gbdt_gridsearch.py` | GBDT 超参数网格搜索（6 组合 × 3 折） | 约 11 分钟 |
| 04 | `04_train_models.py` | 10 个模型 × (5 折 CV + 全量重拟合) | 约 27 分钟 |
| 05 | `05_compare_models.py` | 主对比表、DeLong / 校正 t 检验、学习曲线 | 约 12 分钟 |
| 06 | `06_interpret.py` | 置换重要性、PDP/ICE、Shapley、代理模型 | 约 5 分钟 |
| 07 | `07_decision_analysis.py` | 校准、代价敏感决策、共形预测、亚群审计 | 约 3 分钟 |
| 08 | `08_leakage_experiment.py` | 患者级泄露对照实验 | 约 3 分钟 |

> 说明：本机环境的 HTTPS 被抑制，`pip` 与 `archive.ics.uci.edu` 的 https 端点不可用，
> 因此 `01_download_data.py` 使用了 UCI 的 http 端点；若网络受限，也可手动把
> `dataset_diabetes.zip` 放到 `data/raw/` 后再运行。
> 另外本机沙箱禁止进程间命名管道，`multiprocessing`/`joblib` 会抛 `WinError 5`，
> 所以并行改用 `concurrent.futures.ThreadPoolExecutor`（见 `src/parallel.py`）。

## 3. 数据层

### 3.1 清洗（`table_cleaning_report.csv`）

| 步骤 | 影响 | 理由 |
| --- | --- | --- |
| `?` → NaN | — | 原始数据用 `?` 表示缺失 |
| 剔除 `discharge_disposition_id ∈ {11,13,14,19,20,21}` | −2,423 | 死亡 / 临终关怀出院，患者不可能再入院 |
| 剔除 `gender = Unknown/Invalid` | −3 | 仅 3 条 |
| 丢弃 `weight`(96.9% 缺失)、`payer_code`(39.6%)、`encounter_id` | — | 缺失率过高 / 标识列 |
| 23 个药物列聚合成 4 个特征 | — | 多列为常量（`examide`、`citoglipton` 全为 "No"） |

清洗后 **99,340** 次住院、**69,987** 名患者；其中 **23.3%** 的住院属于"住院超过一次"
的患者（最多 40 次）——这正是后续必须按患者分组划分的原因。

缺失率（清洗前）：`weight` 96.9%、`max_glu_serum` 94.7%、`A1Cresult` 83.3%、
`medical_specialty` 49.1%、`payer_code` 39.6%、`race` 2.2%、`diag_3` 1.4%。
其中 `max_glu_serum` / `A1Cresult` 的缺失在临床上是"本次未做该检验"，因此**保留**并
作为独立类别 `None`，而不是当缺失值删掉。

### 3.2 特征工程（20 个数值特征 + 16 个类别特征 → 140 维设计矩阵）

* **ICD-9 诊断章节**：把 `diag_1/2/3` 的原始编码映射到 17 个临床章节（Circulatory、
  Respiratory、Digestive、Diabetes…），并派生"循环系统诊断个数""糖尿病诊断个数"
  "缺失诊断个数"。这是本项目最主要的**领域知识特征**。
* **住院利用率**：`total_prior_visits = 门诊 + 急诊 + 住院`、`log_prior_visits`、
  `inpatient_share`、`emergency_share`。
* **住院强度**：`meds_per_day`、`labs_per_day`。
* **用药**：`n_diabetes_drugs`（在用药物数）、`n_drug_changes`（剂量上调/下调数）、
  `insulin`、`metformin` 状态。
* **出院去向**：按 `IDs_mapping.csv` 的官方描述归并为 6 类（home / home_health /
  transfer_facility / transfer_hospital / left_ama / outpatient_return）。
* 类别特征**只在训练集上拟合类别字典**（出现频率 < 1% 的并入 `__OTHER__`），
  数值标准化参数同样只在训练集上估计。

**EDA 关键发现**（`table_eda_numeric_summary.csv`、`table_eda_readmission_by_group.csv`）：

* 再入院率随既往住院次数单调上升：0 次 8.6% → 1 次 13.3% → 2 次 17.9% →
  3–4 次 22.0% → ≥5 次 **37.1%**（这是最强的单变量信号，Cohen's *d* = 0.42）。
* 再入院率随出院去向变化：回家 9.3% → 家庭医疗 12.7% → 转院 16.1% → 转护理机构 16.4%。
* 类别极不平衡：正类 11.39%（负正比 7.78:1），因此**所有指标都以 AUPRC、Brier、
  敏感度@特异度为主**，不看准确率（全预测"不再入院"的准确率就有 88.6%）。

### 3.3 划分协议（`splits.npz`）

| 协议 | 训练 | 测试 | 患者重叠 |
| --- | --- | --- | --- |
| **主协议：按患者分组** | 79,469 | 19,871 | **0** |
| 对照组：随机分层（仅用于泄露实验） | 79,471 | 19,869 | 6,783（测试集 41.4% 的记录来自训练集中出现过的患者） |

训练集内部再做 5 折**分组分层**交叉验证（`src/ml/validation.py` 自研的
`stratified_group_kfold`：按组大小降序贪心分配，同时均衡折大小与正类比例；
实测 5 折大小 15,885–15,899、正类率 0.1136–0.1143）。

## 4. 方法层：10 个自研模型

### 4.1 算法实现要点

| 模型 | 实现要点 |
| --- | --- |
| `prior` | 只输出训练集先验概率，作为 sanity check |
| `gnb` | 高斯朴素贝叶斯，含方差平滑 |
| `logreg_l2` | L2 逻辑回归，解析梯度 + L-BFGS-B；标准化参数只在训练集拟合 |
| `logreg_l1` | L1 逻辑回归，FISTA 近端梯度 + 软阈值（截距不惩罚） |
| `logreg_balanced` | 同 L2，但加类别平衡权重（`w_i ∝ 1/n_{c}`） |
| `dtree` | 直方图 CART（基尼准则，深度 8，叶最少 50） |
| `rf` | 随机森林 300 棵，bootstrap + 每层 sqrt(140)≈11 个特征子集，OOB 评估 |
| `gbdt` | **自研直方图梯度提升树**：二阶牛顿近似、L2 叶正则、行列采样、按层生长 |
| `gbdt_balanced` | 与 `gbdt` 完全相同的超参数，仅加类别权重（纯消融对照） |
| `mlp` | PyTorch 类别嵌入 + 2 层隐藏层(256,128) + BN + Dropout + 早停（GPU 训练） |

**GBDT 的核心公式**（对数损失下的牛顿近似）：

```
g_i = p_i − y_i ,      h_i = p_i (1 − p_i)
Gain = G_L²/(H_L+λ) + G_R²/(H_R+λ) − G²/(H+λ) − γ
w*   = −G / (H + λ)
```

工程实现上的三个关键设计（也是本项目最花时间的部分）：

1. **直方图 + 按层向量化**：把每个特征按分位数切成 ≤32 个桶，同一层的全部节点共享
   一次数据遍历，用 `np.bincount` 一次性统计 (节点 × 桶) 的加权和，
   再用 `cumsum` + 向量化增益公式一次算出所有 (特征 × 节点 × 切分点) 的增益。
2. **同一套建树内核支持两种准则**：梯度提升用二阶增益，分类树/随机森林用加权基尼
   下降（`2G(H−G)/H`），两者都只需要 (G, H) 两个加权直方图。
3. **树压缩**：建树用满二叉树布局（便于向量化），之后只保留可达节点并重编号，
   300 棵深度 14 的随机森林（满二叉树布局约 236 MB）压到 **6.4 MB**
   （`src/ml/trees.py::compress_tree`），否则模型文件无法入库。

### 4.2 方法层验证：`tests/test_ml_correctness.py`（**53/53 通过**）

不是"跑通就算"，而是用**独立实现 / 暴力枚举 / 已知解析结论**交叉验证：
AUROC 与暴力两两比较一致（含并列分数）、AUPRC 与逐步阈值累加一致、平均秩与
`scipy.stats.rankdata` 一致、Brier 分解恒等式、逻辑回归系数与独立实现的 IRLS
牛顿法一致（最大差 2e-9）、深度 1 的树等于最优单阈值切分、GBDT 在 XOR 型非线性
问题上 0.875 vs 逻辑回归 0.486、随机森林 OOB ≈ 测试 AUROC、Platt 把过度自信模型
的 ECE 从 0.133 降到 0.009、共形预测经验覆盖率 0.9007（名义 0.90）、DeLong 自比较
p=1 而显著差异 p=8e-9……

> 这套测试在本项目中抓出过 3 个真实 bug：树只在根节点分裂（`leaf` 语义写错，
> 导致所有树退化成树桩）、基尼增益符号写反、AUPRC 未处理并列分数。
> 完整输出见 `results/tables/table_method_validation.txt`。

### 4.3 超参数搜索（`table_gbdt_gridsearch.csv`）

在训练集的 50% 子样本上做 3 折分组 CV，搜索树深 × 最小叶权重（学习率固定 0.08）：

| max_depth | min_child_weight | CV AUROC |
| --- | --- | --- |
| **4** | **5** | **0.6590 ± 0.0035** |
| 4 | 20 | 0.6588 ± 0.0036 |
| 6 | 20 | 0.6566 ± 0.0050 |
| 6 | 5 | 0.6563 ± 0.0039 |
| 8 | 20 | 0.6552 ± 0.0052 |
| 8 | 5 | 0.6483 ± 0.0055 |

浅树更好——说明这份数据的信号以**主效应和少量交互**为主，深树的额外方差得不偿失
（与下节"线性模型 0.6646 vs GBDT 0.6797"的差距很小互相印证）。

### 4.4 模型对比（`table_model_comparison.csv`，独立测试集 n=19,871）

| 模型 | CV AUROC | 测试 AUROC | 95% CI | AUPRC | Brier | ECE | 敏感度@90%特异度 | 校准斜率 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| prior | 0.4994 | 0.5000 | 0.5000–0.5000 | 0.1140 | 0.1010 | 0.0002 | 0.0909 | 0.996 |
| gnb | 0.6064 | 0.6202 | 0.6079–0.6316 | 0.1809 | 0.2724 | 0.2731 | 0.1981 | 病态 |
| dtree | 0.6347 | 0.6476 | 0.6352–0.6602 | 0.1960 | 0.0980 | 0.0135 | 0.2405 | 0.799 |
| logreg_l1 | 0.6444 | 0.6568 | 0.6446–0.6687 | 0.2054 | 0.0976 | 0.0200 | 0.2418 | 1.276 |
| logreg_l2 | 0.6483 | 0.6646 | 0.6526–0.6751 | 0.2068 | 0.0993 | 0.0367 | 0.2436 | 3.468 |
| logreg_balanced | 0.6508 | 0.6670 | 0.6553–0.6777 | 0.2072 | 0.2358 | 0.3724 | 0.2427 | 2.148 |
| mlp | 0.6577 | 0.6733 | 0.6619–0.6846 | 0.2183 | 0.2205 | 0.3424 | 0.2538 | 0.994 |
| rf | 0.6607 | 0.6759 | 0.6640–0.6866 | 0.2215 | 0.0966 | 0.0120 | 0.2568 | 1.250 |
| gbdt_balanced | 0.6629 | 0.6791 | 0.6671–0.6903 | 0.2211 | 0.2210 | 0.3453 | 0.2648 | 1.092 |
| **gbdt** | **0.6635** | **0.6797** | **0.6678–0.6907** | **0.2227** | **0.0962** | **0.0065** | **0.2661** | **1.091** |

（`gnb` 的 Cox 校准斜率是病态解：它的预测几乎是从少数几个常数值里取的，回归不可辨识，
故记为"病态"而不是硬报一个数字——完整说明见 `src/ml/metrics.py` 的实现。）

**统计检验**（不是"看着高就算赢"）：

* **DeLong 检验**（`table_delong_vs_best.csv`）：`gbdt` 显著优于 prior / gnb / dtree /
  logreg_l1 / logreg_l2 / logreg_balanced / mlp（p ≤ 0.0033，Bonferroni 校正后仍显著）；
  与 `rf` 的差距（+0.0038）在 Bonferroni 校正后不再显著（p=0.029 → 0.264）；
  与 `gbdt_balanced` 无差异（p=0.52）。
* **Nadeau-Bengio 校正重采样 t 检验**（`table_cv_significance.csv`，基于 5 折 CV 折配对）：
  `gbdt` 优于 logreg_l2（p=0.0017）、mlp（p=0.0026）、dtree（p=0.0007）；
  与 `rf`（p=0.18）、`gbdt_balanced`（p=0.36）不显著。
* **CV 与测试集的关系**：CV AUROC 普遍比测试集低约 0.01–0.02，这不是"泄露"，
  而是**训练集大小不同**——CV 每折只用 63.5k 条，最终模型用 79.5k 条。
  学习曲线正好证明了这一点（下表）。

**学习曲线**（`table_learning_curve.csv`，测试集 AUROC）：

| 训练样本量 | 2,000 | 5,000 | 10,000 | 20,000 | 79,469 |
| --- | --- | --- | --- | --- | --- |
| logreg_l2 | 0.6268 | 0.6497 | 0.6609 | 0.6623 | 0.6646 |
| gbdt | 0.6027 | 0.6311 | 0.6506 | 0.6615 | **0.6797** |

线性模型在 20k 之后就饱和，GBDT 到 79k 仍在明显上升（+0.018）——**瓶颈是数据量，
不是模型复杂度**。这也是本项目最实用的一条结论。

## 5. 分析层

### 5.1 概率校准（`table_calibration.csv`、`cal_reliability.png`）

| 模型 | 校准方式 | ECE | Brier | 校准截距 | 校准斜率 | AUROC |
| --- | --- | --- | --- | --- | --- | --- |
| gbdt | 原始 | 0.0065 | 0.0962 | 0.177 | 1.091 | 0.6797 |
| gbdt | Platt | 0.0063 | 0.0962 | 0.161 | 1.085 | 0.6797 |
| gbdt | Isotonic | 0.0045 | 0.0966 | −0.020 | 0.990 | 0.6713 |
| gbdt_balanced | 原始 | 0.3453 | 0.2210 | −2.022 | 1.092 | 0.6791 |
| gbdt_balanced | Platt | 0.0078 | 0.0963 | 0.162 | 1.089 | 0.6791 |
| mlp | 原始 | 0.3424 | 0.2205 | −2.012 | 0.994 | 0.6733 |
| mlp | Platt | 0.0089 | 0.0966 | 0.105 | 1.042 | 0.6733 |
| logreg_l2 | 原始 | 0.0367 | 0.0993 | 4.990 | **3.468** | 0.6646 |
| logreg_l2 | Platt | 0.0120 | 0.0974 | 0.111 | 1.058 | 0.6646 |
| rf | 原始 | 0.0120 | 0.0966 | 0.489 | 1.250 | 0.6759 |

四条值得写进报告的观察：

1. **不加类别权重的 GBDT 校准已经极好**（ECE 0.0065，斜率 1.09，截距 0.18），
   Platt 几乎无增益——GBDT 直接在 logloss 上优化，概率天然接近真实频率；
2. **Isotonic 提升 ECE（0.0045）却降低 AUROC（0.6713，比 Platt 低 0.008）**——
   等渗回归把预测压成阶梯形，制造大量并列分数，牺牲了排序分辨率。
   这是"校准 ≠ 判别力"的一个具体反例；
3. **类别平衡权重严重破坏校准**（ECE 0.35、Brier 0.22，截距 −2.02 说明风险绝对值
   被整体抬高了 ~8 倍），但 AUROC 完全相同（0.6791 vs 0.6797）。这与上表
   `gbdt` / `gbdt_balanced` 的纯消融对照一致：**加权只改变概率的尺度，不改变排序**
   ——因此要用它做决策，应当调"阈值"而不是调"权重"；加了权重的模型必须做 Platt
   重校准（0.345 → 0.008）才能用于代价计算；
4. **线性模型的斜率 3.468、截距 4.990** 暴露了 ECE 看不见的问题：逻辑回归的预测
   被压在基率附近（极度欠自信），单个 ECE 值（0.0367）看起来"还行"，但校准斜率
   差得离谱。Platt 缩放把它修正到 (0.111, 1.058)，ECE 降到 0.0120。这说明
   **报告校准必须同时给 ECE 与 (截距, 斜率)**，只看 ECE 会漏掉系统性偏差。

### 5.2 代价敏感决策（`table_cost_analysis.csv`、`cost_and_dca.png`）

设定 C_FN = 15,000（漏掉一次真实再入院：再住院费用 + 风险）、C_FP = 1,500
（对未再入院者多做一次随访干预），理论最优阈值为 C_FP/(C_FP+C_FN) = **0.0909**。

| 策略 | 每患者期望代价 | 相对"全员不干预"节省 |
| --- | --- | --- |
| 全员不干预（漏掉所有再入院） | 1,710.5 | — |
| 全员干预 | 1,328.9 | 22.3% |
| gbdt 阈值 0.5（默认） | 1,709.3 | 0.1% |
| **gbdt + Platt，阈值 0.09（代价最优）** | **1,090.3** | **36.3%** |
| gbdt + Platt，阈值 0.1845（90% 特异度约束） | 1,388.2 | 18.8% |

* 代价曲线在 0.09 附近有明确最小值，与理论阈值吻合（`cost_and_dca.png` 左）；
* 决策曲线分析显示模型在 0.01–0.25 的阈值区间内净收益始终高于"全员干预"和
  "全员不干预"两条参考线（右）；
* **默认阈值 0.5 在代价上几乎等于不做决策**（这与 11% 的患病率有关），
  说明"把阈值调到业务代价对应处"比"把 AUROC 再提 0.01"更有价值；
* 若采用机器学习里常见的 90% 特异度约束，代价会从 1,090 上升到 1,388——
  **算法指标上的"安全线"与经济学上的最优并不一致**，这个差异应当写进任何部署方案。

### 5.3 分裂共形预测：带覆盖率保证的三级分诊（`table_conformal.csv`）

用训练集的折外预测作为校准集，得到分布无关的覆盖率保证：

| α | 名义覆盖率 | 经验覆盖率 | 平均集合大小 | 可判定"低风险" | 需人工判断 | 可判定"高风险" |
| --- | --- | --- | --- | --- | --- | --- |
| 0.05 | 95% | **95.08%** | 1.343 | 65.7% | 34.3% | 0.0% |
| 0.10 | 90% | **90.06%** | 1.047 | 95.3% | 4.7% | 0.0% |
| 0.20 | 80% | **79.65%** | 0.880 | 88.0% | 0.0% | 0.0% |

在 α=0.10 下的实际分诊效果：被判为"低风险"的 18,938 名患者真实再入院率 10.4%，
"需人工判断"的 933 名患者真实再入院率 **31.1%**（是前者的 3 倍）。

**诚实的负结果**：任何 α 下都**没有**患者被判定为"必然高风险"——因为模型输出的
最大概率只有 0.619，不足以把"不再入院"这一类排除出预测集合。也就是说，在 90%
覆盖率要求下，共形预测只能用来**排除**低风险患者（把 31% 高危人群筛出来），
而不能给出肯定的高风险判定。若要得到有意义的"高风险"层，需要更低的名义覆盖率，
或者按类别做 Mondrian 条件共形。

### 5.4 可解释性（`table_permutation_importance.csv`、`table_shap_global.csv` 等）

**分组置换重要性**（同一原始特征的 one-hot 列作为一个整体置换，测试集 10k 子样本，
3 次重复；指标为 AUROC 下降量），GBDT：

| 排名 | 特征 | AUROC 下降 |
| --- | --- | --- |
| 1 | **discharge_disposition**（出院去向） | **0.0452** |
| 2 | inpatient_share | 0.0062 |
| 3 | number_inpatient | 0.0061 |
| 4 | number_diagnoses | 0.0055 |
| 5 | log_prior_visits | 0.0052 |
| 6 | diag_1_chapter（主诊断章节） | 0.0041 |
| 7 | total_prior_visits | 0.0025 |
| 8 | age_mid | 0.0020 |

按特征家族汇总（`table_importance_by_family.csv`）：出院去向 0.045 > 住院利用率 0.021 >
本次住院强度 0.015 > 诊断 0.008 > 人口学 0.004 > 用药 0.002 > 检验 0.0006。

* **出院去向是最重要的单一特征**（重要性是第二名的 7 倍），且方向符合临床常识：
  回家者 9.3% 再入院，转护理机构者 16.4%。这提示"出院后的照护安排"是干预抓手。
* **置换重要性 vs Shapley 值不一致是可以解释的**：Shapley 排序里
  `A1Cresult`(0.0076)、`max_glu_serum`(0.0059) 排在前面，但置换重要性几乎为 0。
  Shapley 衡量"对预测值的贡献"，置换重要性衡量"对区分能力的贡献"——
  检验结果会整体抬高/降低某位患者的绝对风险（影响校准），但几乎不帮助区分谁更容易再入院。
* **跨模型一致性**（`table_importance_rank_agreement.csv`，Spearman）：
  GBDT vs LogReg **0.89**、GBDT vs RF 0.78、GBDT vs MLP 0.72、MLP vs RF 0.69。
  线性模型与树集成的解释高度一致，说明这份数据里的信号主要是可加的。
* **PDP/ICE**（`interp_pdp_ice.png`）：`number_inpatient` 的偏依赖单调上升
  （0 次 → 5+ 次，预测风险 0.10 → 0.16），其余特征基本平坦；ICE 曲线分散说明
  存在明显的个体异质性（同样是"住院 5 天"，不同患者风险差异很大）。
* **线性代理模型**（`table_surrogate_linear_coefs.csv`）：`log_prior_visits` +0.231、
  `number_inpatient` +0.141、`discharge_disposition=home` −0.115、
  `discharge_disposition=transfer_facility` +0.114、`number_outpatient` −0.104。
  注意代理模型给出的是**平均线性效应**，与置换重要性（模型对该特征的**依赖程度**）
  是两回事，两者排序不同并不矛盾。
* **个案解释**（`interp_shap_cases.png`）：对最高危患者与接近决策阈值患者各给出
  前 10 个特征组的 Shapley 贡献（基准值 0.114 → 个案预测值）。

### 5.5 亚组公平性审计（`table_subgroup_audit.csv`、`subgroup_audit.png`）

以 GBDT + Platt 校准、全局 90% 特异度阈值为准：

| 亚组 | n | 实际再入院率 | 平均预测 | AUROC (95% CI) | 敏感度 | ECE |
| --- | --- | --- | --- | --- | --- | --- |
| 女性 | 10,792 | 0.119 | 0.115 | 0.682 (0.666–0.696) | 0.265 | 0.011 |
| 男性 | 9,079 | 0.108 | 0.114 | 0.677 (0.659–0.695) | 0.267 | 0.010 |
| 非裔美国人 | 3,702 | 0.108 | 0.112 | 0.665 (0.639–0.694) | 0.238 | 0.013 |
| 白人 | 14,841 | 0.117 | 0.116 | 0.681 (0.668–0.693) | 0.275 | 0.008 |
| 西班牙裔 | 441 | 0.116 | 0.106 | 0.773 (0.709–0.839) | 0.353 | 0.062 |
| 其他 | 309 | 0.071 | 0.098 | 0.594 (0.478–0.710) | 0.182 | 0.051 |
| 20–30 岁 | 347 | 0.130 | 0.136 | 0.848 (0.788–0.901) | 0.689 | 0.059 |
| 80–90 岁 | 3,257 | 0.129 | 0.124 | 0.611 (0.577–0.638) | 0.174 | 0.017 |
| 90–100 岁 | 556 | 0.124 | 0.130 | 0.603 (0.538–0.670) | 0.174 | 0.040 |

* **性别上没有差异**（AUROC 差 0.005、敏感度差 0.002）；
* **种族上表面差距最大（AUROC 差 0.179），但小样本亚组的置信区间互相覆盖**
  （"其他" n=309，CI 0.478–0.710），因此不能断言存在种族歧视；需要更大样本或
  分层建模才能下结论——这一点必须诚实说明；
* **年龄上有实质差异**：AUROC 从 20–30 岁的 0.848 降到 90–100 岁的 0.603，
  在**统一阈值**下敏感度差 0.515（年轻人 0.689 vs 高龄 0.174）。高龄人群基数大、
  再入院率相近，但模型对他们的区分能力明显更弱——这是需要按年龄分层建模或
  分层设阈值的直接证据；
* 各组校准误差都 ≤0.06，最大偏差出现在小样本亚组（西班牙裔 0.062）。

### 5.6 患者级泄露实验（`table_leakage_experiment.csv`，**结论与直觉相反**）

| 模型 | 按患者分组划分 | 随机划分 | 差 |
| --- | --- | --- | --- |
| logreg_l2 | 0.6646 | 0.6514 | **−0.0131** |
| gbdt | 0.6797 | 0.6687 | **−0.0111** |

进一步拆分随机划分的测试集：

| 测试记录类型 | n | logreg_l2 | gbdt |
| --- | --- | --- | --- |
| 患者在训练集中出现过 | 8,224 | 0.5244 | 0.5542 |
| 患者未出现过 | 11,645 | 0.6748 | 0.6963 |

**随机划分并没有高估性能，反而低估了**（−0.011 ~ −0.013）。原因是机制性的：
能同时出现在训练与测试两侧的患者必然是"多次住院患者"，而同一个患者不同次住院的
结局往往相反（一次再入院、一次没有）。模型对这类患者的预测必然收敛到"该患者的
平均风险"，**患者内部无法区分**，于是这 41.4% 记录的 AUROC 只有 0.52–0.55，
把整体指标拉低了。

所以正确的结论有两层：
1. 随机划分在这里确实"不干净"，但它带来的偏差方向取决于数据生成机制，
   **不能想当然地认为"随机划分一定让指标虚高"**；
2. 按患者分组划分仍然应当作为主协议——因为它估计的是"面对新患者"的性能，
   而这正是临床部署时的真实场景（并把 0.6797 与"新患者子集"的 0.6963 对齐）。

## 6. 结果讨论：AUROC 0.68 意味着什么

* 这个量级与该数据集已发表工作的区间一致（多数研究报告 AUROC 0.65–0.70）。
  30 天再入院本质上是一个**弱可预测事件**：大量决定因素（出院后依从性、
  家庭支持、社会经济状况）根本不在数据里。
* 项目内部也印证了这一点：线性模型 0.6646 与最复杂的 GBDT 0.6797 只差 0.015，
  且 GBDT 与 RF 的差异在多重比较校正后不显著。**在这份数据上，模型的复杂化
  已经接近收益边界，真正的瓶颈是特征与数据量**（见学习曲线）。
* 因此本项目的重点不是"刷高 AUROC"，而是回答四个更实际的问题：
  概率能不能直接用（校准）、阈值定在哪（代价）、要不要介入（共形预测）、
  对谁不公平（亚群审计）。

## 7. 局限

1. **单中心历史数据**：1999–2008 年美国 130 家医院，不保证适用于当下或其他医疗体系。
2. **只做了一次 80/20 的患者分组划分，未做嵌套交叉验证**：GBDT 超参数在同一训练集
   上搜索、又在同一训练集上做 5 折 CV，存在轻微的选择偏差（测试集始终未参与任何选择，
   因此主对比表仍是干净的）。
3. **未做重采样类不平衡处理**（SMOTE 等）：本项目用代价敏感阈值与类别权重替代，
   后者在消融实验中被证明只改变尺度、不改变排序。
4. **公平性分析是描述性的**：亚组样本量差异大，除性别外多数差距的置信区间重叠，
   不能据此作歧视性判定。
5. **共形预测的校准集来自 5 折模型而非独立划分**，与最终模型（用全部训练数据）
   存在轻微的分布差异，实测覆盖率略高于名义值（90.06% vs 90%），偏保守。
6. **`medical_specialty`、`payer_code` 等高缺失字段被丢弃**，可能损失部分信息。
7. **设计矩阵里有少量全零列**：`FeatureBuilder` 对每个类别特征都固定追加一个
   `__OTHER__` 列，而部分特征（如 `gender`、`change`）在训练集里所有类别都达到频率阈值，
   于是该列恒为 0。这只会让维度从 140 略微冗余，树模型会通过
   `n_bins == 1` 的分桶检查自动跳过，线性模型得到系数 0，不影响结论。

## 8. 结果文件索引

**表（`results/tables/`）**

| 文件 | 内容 |
| --- | --- |
| `table_cleaning_report.csv` | 清洗每一步删除的样本量与理由 |
| `table_eda_numeric_summary.csv` | 数值特征的类别均值差、Cohen's *d* |
| `table_eda_readmission_by_group.csv` | 各字段水平上的再入院率与样本量 |
| `table_design_summary.csv` | 设计矩阵各列的类型与基数 |
| `table_gbdt_gridsearch.csv` | GBDT 网格搜索全部结果 |
| `table_training_log.csv` | 10 个模型的 CV/测试指标与训练耗时 |
| `table_model_comparison.csv` | **主对比表**（含 bootstrap CI、校准、代价相关列） |
| `table_delong_vs_best.csv` | DeLong 检验（含 Bonferroni 校正） |
| `table_cv_significance.csv` | Nadeau-Bengio 校正 t 检验 |
| `table_learning_curve.csv` | 样本量-性能学习曲线 |
| `table_method_validation.txt` | 方法层 53 项正确性验证的完整输出 |
| `table_calibration.csv` | 各模型 raw / Platt / Isotonic 三套校准指标 |
| `table_cost_analysis.csv` | 代价最优阈值、期望代价、与平凡策略对比 |
| `table_conformal.csv` | 共形预测的覆盖率为 α 的变化 |
| `table_conformal_triage.csv` | α=0.10 时三级分诊的人数与真实再入院率 |
| `table_permutation_importance.csv` | 4 个模型族的分组置换重要性（长表） |
| `table_importance_by_family.csv` | 按特征家族汇总的重要性 |
| `table_importance_rank_agreement.csv` | 模型间重要性的 Spearman / Kendall 一致性 |
| `table_shap_global.csv` | 分组蒙特卡洛 Shapley 的全局重要性 |
| `table_pdp_curves.csv` | PDP 曲线数值 |
| `table_surrogate_linear_coefs.csv` | 线性代理模型的带符号系数 |
| `table_subgroup_audit.csv` | 亚组 AUROC(CI) / 敏感度 / 校准审计 |
| `table_subgroup_gaps.json` | 亚组间最大差距汇总 |
| `table_leakage_experiment.csv` / `table_leakage_bias_summary.csv` | 泄露实验结果与乐观偏差汇总 |

**图（`results/figures/`）**

| 文件 | 内容 |
| --- | --- |
| `eda_target_distribution.png` | 三分类/二分类标签分布与不平衡程度 |
| `eda_missingness.png` | 原始字段缺失率 |
| `eda_encounters_per_patient.png` | 每位患者的住院次数（分组划分的动机） |
| `eda_readmission_by_feature.png` | 4 个关键字段的再入院率 |
| `eda_numeric_distributions.png` | 数值特征分布 |
| `eda_correlation.png` | 数值特征与目标的相关矩阵 |
| `model_roc.png` / `model_pr.png` | 10 个模型的 ROC / PR 曲线 |
| `model_metric_bars.png` | AUROC / AUPRC / Brier / 敏感度对比 |
| `model_cv_vs_test.png` | 交叉验证与测试集性能对照 |
| `model_learning_curve.png` | 学习曲线 |
| `interp_top_importance.png` / `interp_family_importance.png` | 置换重要性 |
| `interp_pdp_ice.png` | 6 个特征的 PDP + ICE |
| `interp_shap_global.png` / `interp_shap_cases.png` | Shapley 全局重要性与个案解释 |
| `interp_surrogate_coefs.png` | 代理线性模型系数 |
| `cal_reliability.png` | 可靠性曲线（校准前后） |
| `cost_and_dca.png` | 代价曲线与决策曲线分析 |
| `conformal_triage.png` | 共形分诊的风险实现与覆盖率检验 |
| `subgroup_audit.png` | 亚组 AUROC |
| `leakage_bias.png` | 随机划分 vs 分组划分 |

**可复算的中间产物**：`results/predictions/*.npy` 保存了每个模型的折外预测与测试集预测，
任何指标都可以在不重新训练的情况下复算；`results/models/*.joblib` 保存了 4 个代表模型。

## 9. 参考文献

1. Strack, B. et al. *Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of
   70,000 Clinical Database Patient Records*. BioMed Research International, 2014.（数据集来源）
2. Chen, T. & Guestrin, C. *XGBoost: A Scalable Tree Boosting System*. KDD 2016.
3. Ke, G. et al. *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*. NeurIPS 2017.
4. DeLong, E. R. et al. *Comparing the Areas under Two or More Correlated ROC Curves*.
   Biometrics, 1988.
5. Nadeau, C. & Bengio, Y. *Inference for the Generalization Error*. Machine Learning, 2003.
6. Niculescu-Mizil, A. & Caruana, R. *Predicting Good Probabilities with Supervised Learning*. ICML 2005.
7. Vickers, A. J. & Elkin, E. B. *Decision Curve Analysis*. Medical Decision Making, 2006.
8. Angelopoulos, A. N. & Bates, S. *A Gentle Introduction to Conformal Prediction*. 2021.
9. Lundberg, S. & Lee, S.-I. *A Unified Approach to Interpreting Model Predictions*. NeurIPS 2017.
10. Molnar, C. *Interpretable Machine Learning*（置换重要性、PDP、代理模型部分）.

## 10. 数据许可

数据集来自 UCI Machine Learning Repository（id = 296），许可 **CC BY 4.0**。
本项目仅用于课程学习与研究，不构成任何医疗建议。
