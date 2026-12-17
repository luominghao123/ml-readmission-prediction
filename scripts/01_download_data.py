"""步骤 1：下载并解压 UCI 糖尿病再入院数据集（幂等，可重复运行）。

数据：Diabetes 130-US hospitals for years 1999-2008 (UCI id=296)，CC BY 4.0。
本脚本优先使用 data/raw 下已解压的文件；否则从 UCI 下载并解压。

注：本机环境抑制 HTTPS，因此使用 UCI 的 http 端点；如网络受限，也可手动
下载 zip 放到 data/raw/dataset_diabetes.zip。
"""
from __future__ import annotations

import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DATASET_ZIP, DATA_RAW, DATA_URL, RAW_CSV, RAW_MAPPING  # noqa: E402


def main():
    if RAW_CSV.exists() and RAW_MAPPING.exists():
        print(f"[skip] 数据已存在：{RAW_CSV}")
        print(f"       行数：{sum(1 for _ in open(RAW_CSV, encoding='utf-8')) - 1}")
        return

    if not DATASET_ZIP.exists():
        print(f"[download] {DATA_URL}")
        DATA_RAW.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(DATA_URL, timeout=180) as r:
            data = r.read()
        DATASET_ZIP.write_bytes(data)
        print(f"[download] 已保存 {DATASET_ZIP} ({len(data) / 1e6:.2f} MB)")

    target = DATA_RAW / "extracted"
    with zipfile.ZipFile(DATASET_ZIP) as zf:
        zf.extractall(target)
    print(f"[unzip] 解压到 {target}")
    for p in sorted(target.rglob("*")):
        if p.is_file():
            print(f"        {p.stat().st_size:>10} {p}")
    assert RAW_CSV.exists() and RAW_MAPPING.exists(), "解压后未找到 csv"
    print("[ok] 数据准备完成")


if __name__ == "__main__":
    main()
