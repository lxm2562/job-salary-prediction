# -*- coding: utf-8 -*-
"""一键生成实践二全部产物：质量检查 → 整合 → EDA → 候选集 → 划分，并汇总报告用数据。"""
import json
from pathlib import Path
import pandas as pd
from src.preprocess.quality_check import main as qc_main
from src.preprocess.integrate import main as int_main
from src.eda.analyze import main as eda_main
from src.datasets.split import main as split_main

R = Path(__file__).resolve().parents[2]
R2 = R / "results2"; R2.mkdir(exist_ok=True)

def main():
    qc_main(); int_main(); df = eda_main(); split_main()
    r2 = {f.stem: pd.read_csv(f).to_dict("records") for f in sorted((R / "results2").glob("*.csv"))}
    (R / "results2" / "_all.json").write_text(json.dumps(r2, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n[results2 文件] " + ", ".join(f.name for f in sorted(R2.glob('*'))))
    print("[figures2] " + ", ".join(f.name for f in sorted((R / "results" / "figures2").glob('*'))))

if __name__ == "__main__":
    main()
