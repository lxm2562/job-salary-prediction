# -*- coding: utf-8 -*-
"""
数据整理与整合：把三源原始产物合并成一张建模用的宽表

输入
----
data/raw/boss_jobs_raw.json     岗位主数据（BOSS 直聘，或结构一致的样例）
data/raw/stats_wage.csv         分省城镇单位平均工资（国家统计局）
data/raw/moe_universities.csv   全国高校名单（教育部）

输出
----
data/processed/jobs_clean.csv   清洗后的岗位表（含解析出的薪资上下界与中位数）
data/processed/city_features.csv 城市级特征（工资基准 + 高校资源）
data/processed/model_table.csv  最终建模宽表

关键处理
--------
1. 薪资文本解析：'15-25K' -> (15, 25)；'150-250元/天' -> 折算为月薪(×21.75天/8…按日薪×21.75)；
   '面议'/缺失 -> NaN，后续按「同城市×同岗位大类」中位数填充，并加 missing 标志位。
2. 去重：以 encryptJobId 去重；同一岗位被多个关键词命中时保留一条。
3. 城市名归一：BOSS 返回 '深圳' 而统计局是 '广东省'，用 province_map 对齐。
4. 高校名单聚合到省级：高校总数、本科院校数、985/211 数、每千万人高校数。
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROC_DIR = PROJECT_ROOT / "data" / "processed"

# 城市 -> 省份（对齐统计局省口径）
CITY2PROV = {
    "北京": "北京", "上海": "上海", "广州": "广东", "深圳": "广东", "杭州": "浙江",
    "成都": "四川", "武汉": "湖北", "西安": "陕西", "长沙": "湖南", "南宁": "广西",
    "桂林": "广西", "南京": "江苏", "重庆": "重庆", "郑州": "河南", "济南": "山东",
    "合肥": "安徽", "福州": "福建", "昆明": "云南", "贵阳": "贵州", "南昌": "江西",
    "天津": "天津", "苏州": "江苏", "东莞": "广东", "佛山": "广东", "宁波": "浙江",
    "厦门": "福建", "青岛": "山东", "大连": "辽宁", "沈阳": "辽宁", "哈尔滨": "黑龙江",
    "长春": "吉林", "石家庄": "河北", "太原": "山西", "兰州": "甘肃", "海口": "海南",
    "呼和浩特": "内蒙古", "乌鲁木齐": "新疆", "银川": "宁夏", "西宁": "青海",
    "拉萨": "西藏", "珠海": "广东", "无锡": "江苏", "常州": "江苏",
}

SALARY_K_PAT = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\s*[Kk]\s*(?:[·•]\s*\d+薪)?\s*$")
SALARY_YUAN_PAT = re.compile(r"^\s*(\d+)\s*-\s*(\d+)\s*元\s*/\s*(天|日|小时)\s*$")
SALARY_MONTH_PAT = re.compile(r"^\s*(\d+)\s*-\s*(\d+)\s*元\s*/\s*月\s*$")
MISSING_TOKENS = {"", "面议", "薪资面议", "薪酬面议", "待遇面议", "保密", None}


def parse_salary(text: str) -> tuple[float, float]:
    """返回 (月薪下限千元, 月薪上限千元)。无法解析返回 (nan, nan)。"""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return np.nan, np.nan
    s = str(text).strip()
    if s in MISSING_TOKENS:
        return np.nan, np.nan

    m = SALARY_K_PAT.match(s)
    if m:
        return float(m.group(1)), float(m.group(2))

    m = SALARY_MONTH_PAT.match(s)
    if m:
        return float(m.group(1)) / 1000.0, float(m.group(2)) / 1000.0

    m = SALARY_YUAN_PAT.match(s)
    if m:
        lo, hi, unit = float(m.group(1)), float(m.group(2)), m.group(3)
        if unit == "小时":
            lo_m, hi_m = lo * 8 * 21.75, hi * 8 * 21.75
        else:  # 天/日
            lo_m, hi_m = lo * 21.75, hi * 21.75
        return lo_m / 1000.0, hi_m / 1000.0

    # 兜底：抓出所有数字，取前两个
    nums = re.findall(r"(\d+(?:\.\d+)?)", s)
    if len(nums) >= 2:
        a, b = float(nums[0]), float(nums[1])
        if a <= b and b > 0:
            # 启发式：数值像「元/月」就除 1000
            if b > 1000:
                return a / 1000.0, b / 1000.0
            return a, b
    return np.nan, np.nan


def load_jobs() -> pd.DataFrame:
    f = RAW_DIR / "boss_jobs_raw.json"
    if not f.exists():
        raise FileNotFoundError(f"缺少 {f}，请先跑 src.crawl.boss_crawler 或 src.utils.make_sample_data")
    df = pd.DataFrame(json.loads(f.read_text(encoding="utf-8")))
    print(f"[load] 岗位原始 {len(df)} 条")
    return df


def clean_jobs(df: pd.DataFrame) -> pd.DataFrame:
    n0 = len(df)
    # 去重
    if "encryptJobId" in df.columns:
        df = df.drop_duplicates(subset=["encryptJobId"]).copy()
    # 解析薪资
    parsed = df["salaryDesc"].apply(parse_salary)
    df["salary_low_k"] = parsed.apply(lambda t: t[0])
    df["salary_high_k"] = parsed.apply(lambda t: t[1])
    df["salary_mid_k"] = (df["salary_low_k"] + df["salary_high_k"]) / 2
    df["salary_missing"] = df["salary_mid_k"].isna()

    # 薪资上下界倒挂的丢弃（脏数据）
    bad = (df["salary_low_k"] > df["salary_high_k"]).fillna(False)
    df = df[~bad].copy()

    # 城市 / 省份
    df["city"] = df.get("cityName", pd.Series("", index=df.index)).astype(str).str.strip()
    df["province"] = df["city"].map(CITY2PROV).fillna("其他")

    # 学历、经验缺失 -> 「未知」，保留缺失信息而不是直接众数填充
    for col in ("jobDegree", "jobExperience", "brandIndustry", "brandScaleName", "brandStageName"):
        if col in df.columns:
            df[col] = df[col].replace({"": np.nan, "nan": np.nan, "None": np.nan})
    df["jobDegree"] = df["jobDegree"].fillna("未知")
    df["jobExperience"] = df["jobExperience"].fillna("未知")
    df["brandIndustry"] = df["brandIndustry"].fillna("未知")
    df["brandScaleName"] = df["brandScaleName"].fillna("未知")
    df["brandStageName"] = df["brandStageName"].fillna("未知")

    # skills -> 计数 + 拼接文本
    if "skills" not in df.columns:
        df["skills"] = [[] for _ in range(len(df))]
    df["skills"] = df["skills"].apply(
        lambda x: x if isinstance(x, list) else ([] if (x is None or (isinstance(x, float) and np.isnan(x))) else [str(x)])
    )
    df["skill_count"] = df["skills"].apply(len)
    df["skill_text"] = df["skills"].apply(lambda xs: " ".join(str(s) for s in xs))

    # 岗位名 -> 岗位大类（避免同义岗位名把模型带偏，也便于分层）
    df["job_family"] = df["search_keyword"].fillna("未知")
    df["job_title"] = df["jobName"].fillna("未知").astype(str)

    # 福利数量
    if "welfareList" in df.columns:
        df["welfare_count"] = df["welfareList"].apply(
            lambda x: len(x) if isinstance(x, list) else 0
        )
    else:
        df["welfare_count"] = 0

    print(f"[clean] {n0} -> {len(df)} 条；薪资缺失 {df['salary_missing'].sum()} 条 "
          f"({df['salary_missing'].mean():.1%})")
    return df


# ---------------- 统计局工资 ----------------
def load_wage() -> pd.DataFrame:
    f = RAW_DIR / "stats_wage.csv"
    if not f.exists():
        print("[warn] 缺少 stats_wage.csv，城市工资基准特征将不可用")
        return pd.DataFrame(columns=["province", "avg_wage_yuan"])
    d = pd.read_csv(f)
    d["region"] = d["region"].astype(str).str.replace(r"(省|市|自治区|维吾尔|壮族|回族)$", "", regex=True)
    d = d.rename(columns={"region": "province"})
    d["avg_wage_yuan"] = pd.to_numeric(d["avg_wage_yuan"], errors="coerce")
    d = d.groupby("province", as_index=False)["avg_wage_yuan"].median()
    print(f"[load] 统计局工资 {len(d)} 个地区")
    return d


# ---------------- 教育部高校 ----------------
def load_universities() -> pd.DataFrame:
    f = RAW_DIR / "moe_universities.csv"
    if not f.exists():
        print("[warn] 缺少 moe_universities.csv，高校资源特征将不可用")
        return pd.DataFrame(columns=["province"])
    d = pd.read_csv(f)
    # 兼容不同年份名单的列名差异
    ren = {}
    for src, dst in (("所在地", "province"), ("学校名称", "school_name"),
                     ("办学层次", "level"), ("备注", "remark")):
        if src in d.columns and dst not in d.columns:
            ren[src] = dst
    d = d.rename(columns=ren)
    if "province" not in d.columns:
        print("[warn] 高校名单缺少地区列，跳过")
        return pd.DataFrame(columns=["province"])
    d["province"] = d["province"].astype(str).str.replace(r"(省|市|自治区)$", "", regex=True)
    d["level"] = d.get("level", pd.Series("", index=d.index)).fillna("").astype(str)
    d["remark"] = d.get("remark", pd.Series("", index=d.index)).fillna("").astype(str)
    g = d.groupby("province").agg(
        univ_total=("school_name", "size"),
        univ_benke=("level", lambda s: int(s.str.contains("本科").sum())),
        univ_985=("remark", lambda s: int(s.str.contains("985").sum())),
        univ_211=("remark", lambda s: int(s.str.contains("211").sum())),
    ).reset_index()
    print(f"[load] 教育部高校名单 {len(d)} 所 -> {len(g)} 个省级聚合")
    return g


def build_city_features() -> pd.DataFrame:
    wage = load_wage()
    univ = load_universities()
    if wage.empty and univ.empty:
        return pd.DataFrame(columns=["province"])
    if wage.empty:
        city = univ
    elif univ.empty:
        city = wage
    else:
        city = wage.merge(univ, on="province", how="outer")
    # 全省平均工资用全国中位数补齐；高校数用 0 补齐
    if "avg_wage_yuan" in city.columns:
        city["avg_wage_yuan"] = city["avg_wage_yuan"].fillna(city["avg_wage_yuan"].median())
    for c in ("univ_total", "univ_benke", "univ_985", "univ_211"):
        if c not in city.columns:
            city[c] = 0
        city[c] = city[c].fillna(0)
    # 归一化：高校资源用「每所高校的相对密度」，避免量纲压制其他特征
    mx = city["univ_total"].max()
    city["univ_density"] = (city["univ_total"] / mx) if mx and mx > 0 else 0.0
    city["has_985"] = (city["univ_985"] > 0).astype(int)
    return city


def impute_salary(df: pd.DataFrame) -> pd.DataFrame:
    """薪资中位数缺失：按 省份×岗位大类 中位数 -> 岗位大类中位数 -> 全表中位数 逐级填充。"""
    df = df.copy()
    key = ["province", "job_family"]
    df["salary_mid_k"] = df["salary_mid_k"].fillna(
        df.groupby(key)["salary_mid_k"].transform("median")
    )
    df["salary_mid_k"] = df["salary_mid_k"].fillna(
        df.groupby("job_family")["salary_mid_k"].transform("median")
    )
    df["salary_mid_k"] = df["salary_mid_k"].fillna(df["salary_mid_k"].median())
    return df


def main() -> None:
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    jobs = clean_jobs(load_jobs())
    city = build_city_features()

    jobs = impute_salary(jobs)
    if not city.empty:
        df = jobs.merge(city, on="province", how="left")
        for c in ("univ_total", "univ_benke", "univ_985", "univ_211"):
            df[c] = df[c].fillna(0)
        df["univ_density"] = df["univ_density"].fillna(0.0)
        df["has_985"] = df["has_985"].fillna(0).astype(int)
        df["avg_wage_yuan"] = df["avg_wage_yuan"].fillna(df["avg_wage_yuan"].median())
    else:
        df = jobs

    # 目标变量：薪资中位数（千元/月）。做一个对数变换列供线性模型使用
    df["log_salary"] = np.log(df["salary_mid_k"].clip(lower=0.1))

    keep = [
        "encryptJobId", "job_title", "job_family", "city", "province",
        "jobExperience", "jobDegree", "brandIndustry", "brandScaleName", "brandStageName",
        "brandName", "skill_text", "skill_count", "welfare_count",
        "salary_low_k", "salary_high_k", "salary_mid_k", "log_salary", "salary_missing",
        "avg_wage_yuan", "univ_total", "univ_benke", "univ_985", "univ_211",
        "univ_density", "has_985", "search_keyword",
    ]
    keep = [c for c in keep if c in df.columns]
    # 分组切分需要公司名（不进模型特征，只做 GroupKFold 的 group）
    if "brandName" not in keep and "brandName" in df.columns:
        keep.append("brandName")
    df[keep].to_csv(PROC_DIR / "model_table.csv", index=False, encoding="utf-8")
    if not city.empty:
        city.to_csv(PROC_DIR / "city_features.csv", index=False, encoding="utf-8")

    print(f"\n[save] {PROC_DIR/'model_table.csv'}  {df.shape[0]} 行 × {len(keep)} 列")
    print(f"[stat] 目标变量 salary_mid_k: 均值 {df['salary_mid_k'].mean():.2f}K, "
          f"中位数 {df['salary_mid_k'].median():.2f}K, "
          f"P90 {df['salary_mid_k'].quantile(.9):.2f}K")
    return df


if __name__ == "__main__":
    main()
