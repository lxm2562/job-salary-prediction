# -*- coding: utf-8 -*-
"""
步骤 5+6：构建并比较候选数据集，确定后续建模使用的数据集

六套候选数据集（同一任务：预测岗位薪资中位数，千元/月）
--------------------------------------------------------
D1 基线全集         不做任何筛选，全字段（含薪资区间上下界）
D2 无泄漏全集       去掉 salary_high_k / salary_range_k，只保留岗位本身可观测信息
D3 技能子集         仅含技能文本可解析（skill_count>=1）的岗位，字段同 D2
D4 经验明确子集     仅含经验要求明确的岗位，字段同 D2
D5 去外部特征       在 D2 基础上去掉省级工资基准与高校资源，检验外部数据增量
D6 大公司子集       仅含规模标注为 1000 人以上/已上市的岗位，字段同 D2

输出 data/processed/dataset_registry.json（比较表）
     data/processed/candidates/D*/candidate.csv
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROC_DIR = PROJECT_ROOT / "data" / "processed"
CAND_DIR = PROC_DIR / "candidates"
CAND_DIR.mkdir(parents=True, exist_ok=True)

LEAK_COLS = ["salary_low_k", "salary_high_k", "salary_range_k"]
EXTERN_COLS = ["avg_wage_yuan", "univ_total", "univ_benke", "univ_985",
               "univ_211", "univ_density", "has_985"]


def _base() -> pd.DataFrame:
    df = pd.read_csv(PROC_DIR / "model_table.csv")
    df["salary_mid_k"] = pd.to_numeric(df["salary_mid_k"], errors="coerce")
    df = df.dropna(subset=["salary_mid_k"])
    return df


def build() -> tuple[pd.DataFrame, list[dict]]:
    df = _base()
    n0 = len(df)
    registry = []

    def register(key, name, sub, dropped, basis, target_note):
        sub = sub.copy()
        out = CAND_DIR / key
        out.mkdir(parents=True, exist_ok=True)
        sub.to_csv(out / "candidate.csv", index=False, encoding="utf-8")
        registry.append({
            "编号": key, "数据集名称": name,
            "调整内容": dropped or "无（保留全部原始字段与样本）",
            "设计依据": basis,
            "样本数量": int(len(sub)),
            "相对全集保留比例": round(len(sub) / n0, 4),
            "目标均值(千元/月)": round(float(sub["salary_mid_k"].mean()), 3),
            "目标中位数(千元/月)": round(float(sub["salary_mid_k"].median()), 3),
            "目标P90(千元/月)": round(float(sub["salary_mid_k"].quantile(.9)), 3),
            "覆盖公司数": int(sub["brandName"].nunique()),
            "覆盖城市数": int(sub["city"].nunique()),
            "输入字段数": int(sub.shape[1] - 1),
        })
        return sub

    # D1 基线全集
    register("D1", "D1 基线全集（含薪资区间）", df, [],
             "复现实践一设定，作为上界对照：薪资区间上下界与目标是同一段文本拆出来的，"
             "指标会虚高，仅用于说明信息泄漏的量级。",
             "全集")

    d2 = df.drop(columns=[c for c in LEAK_COLS if c in df])
    register("D2", "D2 无泄漏全集（推荐）", d2, LEAK_COLS,
             "EDA Q6 显示薪资区间可解析率接近 100%，区间上下界直接决定中位数，"
             "属于预测时不可得的未来信息；剔除后才是真实可部署的输入。",
             "全集，仅剔除泄漏字段")

    d3 = d2[d2["skill_count"].fillna(0) >= 1]
    register("D3", "D3 技能子集", d3, LEAK_COLS + ["skill_count==0 的岗位"],
             "EDA Q6 显示技能标签数量与薪资单调相关，且技能文本是本任务唯一的文本特征；"
             "无技能标签的岗位文本为空，模型在该子集上噪声更大。",
             "仅保留技能可解析岗位")

    d4 = d2[~d2["jobExperience"].astype(str).isin(["不限", "未知"])]
    register("D4", "D4 经验明确子集", d4, LEAK_COLS + ["jobExperience 为 不限/未知 的岗位"],
             "EDA Q3 显示『不限/未知』经验占比不低且薪资居中，会稀释经验档位差异；"
             "该子集用于检验结论在经验信息完整时是否成立。",
             "仅保留经验要求明确岗位")

    d5 = d2.drop(columns=[c for c in EXTERN_COLS if c in d2])
    register("D5", "D5 去外部特征", d5, LEAK_COLS + EXTERN_COLS,
             "EDA Q5 显示省级工资基准与城市 One-Hot 共线，需量化统计局与教育部两份外部数据的增量价值。",
             "全集，去掉两源外部特征")

    big = d2["brandScaleName"].astype(str).str.contains("1000|10000|万人|上市", na=False)
    register("D6", "D6 大公司子集", d2[big], LEAK_COLS + ["规模小于 1000 人的公司"],
             "EDA Q7 显示头部公司样本集中，薪资定价机制可能不同；该子集检验模型在"
             "大公司群体上的适用性与误差水平。",
             "仅保留 1000 人以上/已上市公司")

    reg = pd.DataFrame(registry)
    reg.to_json(PROC_DIR / "dataset_registry.json", orient="records",
                force_ascii=False, indent=2)
    reg.to_csv(PROC_DIR / "dataset_registry.csv", index=False, encoding="utf-8-sig")
    print("\n[候选数据集比较表]\n" + reg[
        ["编号", "数据集名称", "样本数量", "相对全集保留比例", "目标中位数(千元/月)",
         "覆盖公司数"]].to_string(index=False))

    selected = ["D2", "D3", "D6"]
    print(f"\n[选定] 后续建模使用：{selected}")
    return df, registry


if __name__ == "__main__":
    build()
