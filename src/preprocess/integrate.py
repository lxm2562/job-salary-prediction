# -*- coding: utf-8 -*-
"""步骤 3：多源数据整合与结果核查。岗位表(city->province) 左连接两张省级表（多对一）。
输出 data/processed/model_table.csv、city_features.csv、
results2/integrate_match.csv、results2/integrate_lineage.csv"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .clean import build_city_features, clean_jobs, impute_salary, load_jobs

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROC_DIR = PROJECT_ROOT / "data" / "processed"
OUT_DIR = PROJECT_ROOT / "results2"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _read_json(path: Path):
    obj = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(obj, dict):
        for key in ("data", "items", "list", "records", "result"):
            if key in obj and isinstance(obj[key], list):
                return obj[key]
        return [obj]
    return list(obj)


def integrate(return_df: bool = False) -> pd.DataFrame | None:
    jobs_raw = _read_json(RAW_DIR / "boss_jobs_raw.json")
    n_raw = len(jobs_raw)
    df = impute_salary(clean_jobs(load_jobs()))
    n_clean = len(df)

    city = build_city_features()
    df = df.merge(city, left_on="city", right_on="province", how="left", validate="many_to_one", suffixes=("", "_ref)"))
    df = df.drop(columns=[c for c in df.columns if c.endswith("_ref)")])
    df["province"] = df["province"].fillna("其他")
    for col in ("avg_wage_yuan", "univ_total", "univ_benke", "univ_985", "univ_211", "univ_density", "has_985"):
        if col in df.columns:
            df[col] = df[col].fillna({"univ_total": 0, "univ_benke": 0, "univ_985": 0,
                                      "univ_211": 0, "univ_density": 0, "has_985": 0}.get(col, df[col].median()))
    assert len(df) == n_clean, "连接后行数变化，存在重复生成样本"

    matched = int(df["province"].ne("其他").sum()) if "province" in df else 0
    rows = [
        {"环节": "岗位主数据原始记录", "记录数": n_raw, "说明": "BOSS 直聘采集产物"},
        {"环节": "清洗后岗位记录", "记录数": n_clean, "说明": "R1 去重 + R5 去倒挂"},
        {"环节": "省级参照表记录数", "记录数": int(len(city)), "说明": "统计局工资 × 教育部高校，按省份外连接"},
        {"环节": "成功匹配到省级特征的岗位", "记录数": matched,
         "说明": f"匹配率 {matched / max(n_clean, 1):.1%}"},
        {"环节": "未匹配岗位", "记录数": n_clean - matched,
         "说明": "城市不在映射表（如海外/未覆盖地市），归入『其他』省份"},
        {"环节": "整合后总记录数", "记录数": len(df),
         "说明": f"与清洗后一致：{len(df) == n_clean}（many_to_one 校验通过，未重复生成样本）"},
    ]
    pd.DataFrame(rows).to_csv(OUT_DIR / "integrate_match.csv", index=False, encoding="utf-8-sig")
    print("\n[整合核查]\n" + pd.DataFrame(rows).to_string(index=False))

    # 样本溯源
    try:
        pick = df[df["province"].ne("其他")].head(1) if df["province"].ne("其他").any() else df.head(1)
        rid = pick.iloc[0]["encryptJobId"]
        raw_rec = next((r for r in jobs_raw if str(r.get("encryptJobId")) == str(rid)), {})
        prov = pick.iloc[0]["province"]
        wage = pd.read_csv(RAW_DIR / "stats_wage.csv")
        wage_rec = wage[wage["region"].astype(str).str.contains(prov, na=False)]
        uni = pd.read_csv(RAW_DIR / "moe_universities.csv")
        uni_rec = uni[uni["所在地"].astype(str).str.contains(prov, na=False)]
        lineage = [
            {"整合字段组": "岗位身份/特征", "来源数据源": "BOSS 直聘", "匹配键": "encryptJobId",
             "原始记录（截取）": json.dumps({k: raw_rec.get(k) for k in
                                        ("encryptJobId", "jobName", "salaryDesc", "cityName",
                                         "jobDegree", "jobExperience", "skills", "brandName",
                                         "brandIndustry", "brandScaleName")}, ensure_ascii=False)[:400]},
            {"整合字段组": "省级工资基准", "来源数据源": "国家统计局", "匹配键": f"cityName->{prov}",
             "原始记录（截取）": wage_rec.head(3).to_json(orient="records", force_ascii=False)[:400]},
            {"整合字段组": "省级高校资源", "来源数据源": "教育部高校名单", "匹配键": f"cityName->{prov}",
             "原始记录（截取）": json.dumps({"本省高校条数": int(len(uni_rec)),
                                        "示例": uni_rec[["学校名称", "所在地", "办学层次"]].head(3).to_dict("records")},
                                       ensure_ascii=False)[:400]},
        ]
        pd.DataFrame(lineage).to_csv(OUT_DIR / "integrate_lineage.csv", index=False, encoding="utf-8-sig")
        print("\n[样本溯源]\n" + pd.DataFrame(lineage)[["整合字段组", "来源数据源", "匹配键"]].to_string(index=False))
    except Exception as e:  # noqa: BLE001
        print(f"[warn] 样本溯源失败: {e}")

    PROC_DIR.mkdir(parents=True, exist_ok=True)
    city.to_csv(PROC_DIR / "city_features.csv", index=False, encoding="utf-8")
    keep = [
        "encryptJobId", "job_title", "job_family", "city", "province",
        "jobExperience", "jobDegree", "brandIndustry", "brandScaleName", "brandStageName",
        "brandName", "skill_text", "skill_count", "welfare_count",
        "salaryDesc", "salary_low_k", "salary_high_k", "salary_mid_k", "salary_missing",
        "avg_wage_yuan", "univ_total", "univ_benke", "univ_985", "univ_211",
        "univ_density", "has_985", "search_keyword",
    ]
    keep = [c for c in keep if c in df.columns]
    df[keep].to_csv(PROC_DIR / "model_table.csv", index=False, encoding="utf-8")
    print(f"\n[save] {PROC_DIR / 'model_table.csv'}  {len(df)} 行 × {len(keep)} 列")
    return df if return_df else None


def main(return_df: bool = False):
    from .quality_check import inventory
    inventory()
    if return_df:
        return integrate(return_df=True)
    integrate()
    return None


if __name__ == "__main__":
    main()
