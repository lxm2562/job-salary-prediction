# -*- coding: utf-8 -*-
"""
步骤 7：数据划分、保存形式、字段说明与划分记录

划分方式
--------
按公司（brandName）分组切分：同一家公司的岗位只能出现在训练或测试的一侧，
避免模型记住「这家公司给多少钱」造成指标虚高（EDA Q7）。
比例 训练 70% / 验证 10% / 留出测试 20%，分组随机种子 42。
每个候选数据集各自产出一份划分记录。

输出
----
data/processed/evaluation_set.csv      留出集（公司完全未见过，锁定不参与调参）
data/processed/splits/D*/split_record.csv
data/processed/field_spec.csv          入选数据集字段说明
data/processed/split_record.csv        入选数据集划分记录
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROC_DIR = PROJECT_ROOT / "data" / "processed"
SPLIT_DIR = PROC_DIR / "splits"
SPLIT_DIR.mkdir(parents=True, exist_ok=True)
SEED = 42

FIELD_SPEC = [
    ("encryptJobId", "标识", "string", "否", "岗位唯一编号，仅作主键与分组，不进特征"),
    ("job_title", "文本", "string", "是", "岗位名称，TF-IDF 字符 2-3gram 特征来源"),
    ("job_family", "类别", "string", "是", "岗位大类（搜索关键词归一），One-Hot"),
    ("city", "类别", "string", "是", "工作城市，One-Hot"),
    ("province", "类别", "string", "否", "省份，用于与两个省级外部源匹配，不直接入模"),
    ("jobExperience", "类别", "string", "是", "经验要求，缺失填『未知』，One-Hot"),
    ("jobDegree", "类别", "string", "是", "学历要求，缺失填『未知』，One-Hot"),
    ("brandIndustry", "类别", "string", "是", "公司所属行业，One-Hot"),
    ("brandScaleName", "类别", "string", "是", "公司规模档位，One-Hot"),
    ("brandStageName", "类别", "string", "是", "融资阶段，One-Hot"),
    ("skill_text", "文本", "string", "是", "技能标签空格拼接串，TF-IDF 词项特征来源"),
    ("skill_count", "数值", "int", "是", "技能标签数量，StandardScaler"),
    ("welfare_count", "数值", "int", "是", "福利标签数量，StandardScaler"),
    ("salaryDesc", "原始字段", "string", "否", "薪资原文，**仅留作溯源与核查，禁止入模**"),
    ("salary_mid_k", "目标", "float", "目标", "薪资中位数（千元/月），回归目标 y"),
    ("log_salary", "目标", "float", "目标", "log(薪资中位数)，供线性模型使用"),
    ("salary_missing", "标志", "int", "是", "原薪资是否为『面议』（经填充），1=曾缺失"),
    ("avg_wage_yuan", "数值", "float", "是", "省级城镇单位平均工资（元/年），换算万元后入模"),
    ("univ_total", "数值", "int", "是", "省级高校总数"),
    ("univ_density", "数值", "float", "是", "省级高校密度（相对最大值归一）"),
    ("has_985", "数值", "int", "是", "该省是否有 985 高校，0/1"),
    ("brandName", "分组键", "string", "否", "公司名称，**仅作 GroupShuffleSplit 分组，禁止入模**"),
]


def split_one(key: str, df: pd.DataFrame, write_eval: bool = False) -> dict:
    out = SPLIT_DIR / key
    out.mkdir(parents=True, exist_ok=True)
    groups = df["brandName"].astype(str)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    tr_val_idx, te_idx = next(gss.split(df, groups=groups))
    df_trval, df_te = df.iloc[tr_val_idx], df.iloc[te_idx]
    # 从训练部分再切验证集（同样按公司分组）
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.125, random_state=SEED)  # 0.125*0.8=0.1
    tr_idx, va_idx = next(gss2.split(df_trval, groups=df_trval["brandName"].astype(str)))
    df_tr, df_va = df_trval.iloc[tr_idx], df_trval.iloc[va_idx]

    assert set(df_tr["brandName"]) & set(df_te["brandName"]) == set(), "训练/测试公司泄漏"

    for part, d in (("train", df_tr), ("valid", df_va), ("test", df_te)):
        d.to_csv(out / f"{part}.csv", index=False, encoding="utf-8")

    rec = []
    for part, d in (("train", df_tr), ("valid", df_va), ("test", df_te), ("合计", df)):
        rec.append({"数据集": key, "划分": part, "样本数": int(len(d)),
                    "公司数": int(d["brandName"].nunique()),
                    "目标均值": round(float(d["salary_mid_k"].mean()), 3),
                    "目标中位数": round(float(d["salary_mid_k"].median()), 3),
                    "划分方式": "GroupShuffleSplit(brandName)",
                    "随机种子": SEED})
    pd.DataFrame(rec).to_csv(out / "split_record.csv", index=False, encoding="utf-8-sig")

    if write_eval:
        df_te.to_csv(PROC_DIR / "evaluation_set.csv", index=False, encoding="utf-8")
        pd.DataFrame(rec).to_csv(PROC_DIR / "split_record.csv",
                                 index=False, encoding="utf-8-sig")
    return {"key": key, "train": len(df_tr), "valid": len(df_va), "test": len(df_te),
            "公司数_train": df_tr["brandName"].nunique(),
            "公司数_test": df_te["brandName"].nunique()}


def main() -> None:
    from .build_candidates import build, CAND_DIR
    _, registry = build()
    summary = []
    for i, r in enumerate(registry):
        df = pd.read_csv(CAND_DIR / r["编号"] / "candidate.csv")
        summary.append(split_one(r["编号"], df, write_eval=(r["编号"] == "D2")))
    pd.DataFrame(summary).to_csv(PROC_DIR / "split_summary.csv",
                                 index=False, encoding="utf-8-sig")
    pd.DataFrame(FIELD_SPEC, columns=["字段", "类型", "取值形式", "是否入模", "用途说明"]).to_csv(
        PROC_DIR / "field_spec.csv", index=False, encoding="utf-8-sig")
    print("\n[划分汇总]\n" + pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
