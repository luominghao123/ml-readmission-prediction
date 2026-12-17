"""一键复现整个项目：按顺序执行 scripts/01 → 08。

用法：
    python run_all.py            # 全流程
    python run_all.py 04 07      # 只跑指定步骤
    python run_all.py --list     # 列出步骤

注意：全流程需要较长时间（约 30–45 分钟，取决于机器）。
本仓库已包含跑好的结果（results/ 与 data/processed/），因此只跑分析类步骤时
无需重复训练。
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = [
    ("01", "01_download_data.py", "下载并解压 UCI 数据集"),
    ("02", "02_eda.py", "探索性数据分析（清洗报告 + EDA 图表）"),
    ("03", "03_preprocess.py", "生成划分方案与设计矩阵摘要"),
    ("04a", "04a_gbdt_gridsearch.py", "自研 GBDT 超参数网格搜索"),
    ("04", "04_train_models.py", "训练 10 个模型（5 折分组 CV + 测试集）"),
    ("05", "05_compare_models.py", "模型对比与统计检验"),
    ("06", "06_interpret.py", "可解释性分析"),
    ("07", "07_decision_analysis.py", "校准 / 代价敏感决策 / 共形预测 / 亚群审计"),
    ("08", "08_leakage_experiment.py", "患者级泄露对照实验"),
]


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--list" in sys.argv:
        for key, script, desc in SCRIPTS:
            print(f"{key:>4}  {script:32s} {desc}")
        return
    todo = SCRIPTS if not args else [s for s in SCRIPTS if s[0] in args]
    if not todo:
        print("未找到匹配的步骤，用 --list 查看可用步骤")
        return

    t_all = time.time()
    for key, script, desc in todo:
        path = ROOT / "scripts" / script
        print(f"\n{'=' * 78}\n>>> [{key}] {desc}  ({script})\n{'=' * 78}", flush=True)
        t0 = time.time()
        proc = subprocess.run([sys.executable, str(path)], cwd=ROOT)
        status = "OK" if proc.returncode == 0 else f"FAILED (exit {proc.returncode})"
        print(f"<<< [{key}] {status}，用时 {time.time() - t0:.0f}s", flush=True)
        if proc.returncode != 0:
            sys.exit(proc.returncode)
    print(f"\n全部完成，总用时 {(time.time() - t_all) / 60:.1f} 分钟")


if __name__ == "__main__":
    main()
