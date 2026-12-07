# -*- coding: utf-8 -*-
"""
步骤 1+2：原始数据盘点 与 数据质量检查

对三个数据源分别统计记录数、覆盖范围（省份/城市/岗位大类/年份）、关键字段，
并按统一规则检查：完整性、重复、格式与单位一致性、取值合理性。
检查结果落盘 results2/quality_*.csv，供数据集报告直接引用。

检查规则（R1-R8）
-----------------
R1 主键唯一      encryptJobId 不重复
R2 关键字段非空  salaryDesc / jobName / cityName / jobDegree / jobExperience / brandName
R3 薪资可解析     salaryDesc 能解析出 下限<=上限 的千元/月区间
R4 单位一致       解析后薪资落在 [1, 200] 千元/月 的合理区间
R5 区间不倒挂     下限 <= 上限
R6 枚举合法       学历/经验取值在规定词表内
R7 时间范围       采集时间不晚于采集日、不早于 2015 年
R8 参照完整性     cityName 能映射到省份
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .clean import CITY2PROV, parse_salary

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
OUT_DIR = PROJECT_ROOT / "results2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

VALID_DEGREE = {"初中及以下", "高中", "中专/中技", "大专", "本科", "硕士", "博士", "不限"}
VALID_EXP = {"在校/应届", "1年以内", "1-3年", "3-5年", "5-10年", "10年以上", "不限", "经验不限"}


def inventory() -> pd.DataFrame:
    """盘点三源：记录数、覆盖范围、关键字段、用途"""
    rows = []

    f = RAW_DIR / "boss_jobs_raw.json"
    if f.exists():
        jobs = pd.DataFrame(json.loads(f.read_text(encoding="utf-8")))
        rows.append({
            "数据源": "BOSS 直聘岗位搜索接口（主数据）",
            "文件": "data/raw/boss_jobs_raw.json",
            "记录数": len(jobs),
            "覆盖范围": f"{jobs['cityName'].nunique()} 城市 / "
                        f"{jobs['brandName'].nunique()} 公司 / "
                        f"{jobs['search_keyword'].nunique()} 岗位大类",
            "关键字段": "encryptJobId, jobName, salaryDesc, cityName, jobDegree, "
                        "jobExperience, skills, brandName, brandIndustry, brandScaleName",
            "用途": "提供目标变量（薪资中位数）与全部岗位级输入特征",
        })
    else:
        jobs = pd.DataFrame()

    f = RAW_DIR / "stats_wage.csv"
    if f.exists():
        w = pd.read_csv(f)
        rows.append({
            "数据源": "国家统计局「国家数据」分省城镇单位就业人员平均工资",
            "文件": "data/raw/stats_wage.csv",
            "记录数": len(w),
            "覆盖范围": f"{w['region'].nunique()} 个省级地区 / 年度 {sorted(w['year'].unique()) if 'year' in w else '-'}",
            "关键字段": "region, year, avg_wage_yuan（元/年）",
            "用途": "提供城市（省级）工资基准，作为外部经济环境特征",
        })
    else:
        w = pd.DataFrame()

    f = RAW_DIR / "moe_universities.csv"
    if f.exists():
        u = pd.read_csv(f)
        rows.append({
            "数据源": "教育部全国高等学校名单",
            "文件": "data/raw/moe_universities.csv",
            "记录数": len(u),
            "覆盖范围": f"{u['所在地'].nunique()} 个省级地区",
            "关键字段": "学校名称, 所在地, 办学层次, 备注（985/211 标记）",
            "用途": "聚合为省级高校资源（总数/本科数/985/211/密度），表征人才供给",
        })
    else:
        u = pd.DataFrame()

    inv = pd.DataFrame(rows)
    inv.to_csv(OUT_DIR / "quality_inventory.csv", index=False, encoding="utf-8-sig")
    print("[盘点]\n" + inv.to_string(index=False))
    return inv


def check_jobs(jobs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """对岗位主数据跑 R1-R8，返回 (规则汇总, 实际记录示例)"""
    n = len(jobs)
    rules, samples = [], []

    def rec(rid, desc, bad_mask, handling, example_cols=None):
        bad = int(bad_mask.fillna(True).sum()) if bad_mask is not None else 0
        rules.append({"规则": rid, "检查项": desc, "违反记录数": bad,
                      "占比": round(bad / n, 4) if n else 0, "处理方式": handling})
        if bad and example_cols:
            s = jobs.loc[bad_mask.fillna(False), example_cols].head(2).copy()
            s.insert(0, "规则", rid)
            samples.append(s)

    # R1
    dup = jobs.duplicated(subset=["encryptJobId"], keep="first") if "encryptJobId" in jobs else pd.Series(False, index=jobs.index)
    rec("R1", "主键 encryptJobId 唯一", dup, "按 encryptJobId 去重，保留首条",
        ["encryptJobId", "jobName", "cityName"])
    # R2
    for col in ("salaryDesc", "jobName", "cityName", "jobDegree", "jobExperience", "brandName"):
        miss = jobs[col].isna() | (jobs[col].astype(str).str.strip().isin(["", "nan", "None"]))
        rec("R2", f"关键字段非空：{col}", miss,
            "字典类（学历/经验）填『未知』并保留缺失标志；岗位名/城市缺失则丢弃")
    # R3
    parsed = jobs["salaryDesc"].apply(parse_salary)
    bad_sal = parsed.apply(lambda t: any(pd.isna(x) for x in t))
    rec("R3", "薪资文本可解析为区间", bad_sal,
        "salaryDesc 为『面议/保密』等 -> 目标变量缺失，逐级中位数填充并置 salary_missing=1",
        ["encryptJobId", "jobName", "salaryDesc"])
    low = parsed.apply(lambda t: t[0]); high = parsed.apply(lambda t: t[1])
    # R4
    rng = (~bad_sal) & ((low < 1) | (high > 200))
    rec("R4", "解析后薪资落在 [1,200] 千元/月", rng,
        "超界视为录入/单位异常，丢弃该条目标变量", ["encryptJobId", "jobName", "salaryDesc"])
    # R5
    rev = (~bad_sal) & (low > high)
    rec("R5", "薪资区间不倒挂（下限<=上限）", rev, "倒挂为脏数据，直接丢弃",
        ["encryptJobId", "jobName", "salaryDesc"])
    # R6
    if "jobDegree" in jobs:
        bad_deg = ~jobs["jobDegree"].fillna("").isin(VALID_DEGREE)
        rec("R6", "学历取值在规定词表内", bad_deg, "非标准取值归入『未知』")
    if "jobExperience" in jobs:
        bad_exp = ~jobs["jobExperience"].fillna("").isin(VALID_EXP)
        rec("R6", "经验取值在规定词表内", bad_exp, "非标准取值归入『未知』")
    # R7
    if "crawlTime" in jobs:
        t = pd.to_datetime(jobs["crawlTime"], errors="coerce")
        bad_t = (t > pd.Timestamp("2026-12-07")) | (t < pd.Timestamp("2015-01-01"))
        rec("R7", "采集时间在 [2015-01-01, 采集日] 内", bad_t.fillna(True), "时间越界则丢弃")
    # R8
    if "cityName" in jobs:
        bad_city = ~jobs["cityName"].astype(str).str.strip().isin(CITY2PROV)
        rec("R8", "城市名能映射到省份（参照完整性）", bad_city,
            "未覆盖城市归入『其他』省份，不参与省级特征匹配（标记为未匹配）",
            ["encryptJobId", "cityName"])

    r = pd.DataFrame(rules)
    r.to_csv(OUT_DIR / "quality_rules.csv", index=False, encoding="utf-8-sig")
    s = pd.concat(samples, ignore_index=True) if samples else pd.DataFrame()
    s.to_csv(OUT_DIR / "quality_examples.csv", index=False, encoding="utf-8-sig")
    print("\n[质量检查]\n" + r.to_string(index=False))
    return r, s


def main() -> None:
    inventory()
    f = RAW_DIR / "boss_jobs_raw.json"
    if f.exists():
        check_jobs(pd.DataFrame(json.loads(f.read_text(encoding="utf-8"))))


if __name__ == "__main__":
    main()
