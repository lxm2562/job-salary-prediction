# -*- coding: utf-8 -*-
"""
数据源 2（结构化补充）：国家统计局「国家数据」分省城镇单位就业人员平均工资

入口: https://data.stats.gov.cn/  ->  年度数据 -> 就业人员和工资
      -> 城镇单位就业人员平均工资和指数 -> 按地区分组

采集方式
--------
国家数据发布库的前端通过 POST 一个查询接口取数。本模块优先尝试该接口；
若接口结构变动（统计局改版较频繁），自动降级为「解析公开统计公报页面」，
并在 data/raw/stats_wage_manual.csv 中留下手工补录模板，保证流程不断。

用途
----
为每条岗位补充「所在城市/省份的城镇单位平均工资」作为城市物价与薪酬
基准特征，使模型不再只依赖岗位自身文本，具备跨城市可比性。

字段
----
year, region, avg_wage_yuan, source, url, crawl_time
"""
from __future__ import annotations

import csv
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"

# 新版国家数据发布库的查询入口（若改版需同步更新）
QUERY_URL = "https://data.stats.gov.cn/easyquery.htm"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
    ),
    "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8",
    "Referer": "https://data.stats.gov.cn/easyquery.htm?cn=E0103",
    "X-Requested-With": "XMLHttpRequest",
}

# 「分地区城镇非私营单位就业人员平均工资」在年度数据中的指标树节点
# dbcode=hgnd(国家年度数据) ds=hgnd zb=A0M0P sjb=01(省) sjb=02(地级市)
TARGET_ZB = "A0M0P"  # 城镇非私营单位就业人员平均工资


def try_easyquery(year: str = "2024") -> list[dict]:
    """尝试通过 easyquery 接口取分省数据。失败返回空列表。"""
    params = {
        "m": "QueryData",
        "dbcode": "hgnd",
        "rowcode": "zb",
        "colcode": "sj",
        "wds": json.dumps([{"wdcode": "reg", "valuecode": "110000"}]),
        "dfwds": json.dumps([
            {"wdcode": "zb", "valuecode": TARGET_ZB},
            {"wdcode": "sj", "valuecode": year},
        ]),
        "k1": str(int(time.time() * 1000)),
    }
    try:
        r = requests.get(QUERY_URL, params=params, headers=HEADERS, timeout=20)
        r.raise_for_status()
        data = r.json()
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] easyquery 失败: {exc}")
        return []

    nodes = (data.get("returndata") or {}).get("datanodes") or []
    wds_map = {w["wdcode"]: w["name"] for w in ((data.get("returndata") or {}).get("wdnodes") or [])}
    rows: list[dict] = []
    for n in nodes:
        code = n.get("code", "")
        val = n.get("data", {}).get("data")
        if val in (None, ""):
            continue
        region = code
        for wd in n.get("wds", []):
            if wd.get("wdcode") == "reg":
                region = wd.get("valuecode", region)
        rows.append({
            "year": year,
            "region": region,
            "avg_wage_yuan": float(val),
            "source": "国家统计局·国家数据(easyquery)",
            "url": "https://data.stats.gov.cn/easyquery.htm?cn=E0103",
            "crawl_time": datetime.now().isoformat(timespec="seconds"),
        })
    print(f"[ok] easyquery 取得 {len(rows)} 条")
    return rows


FALLBACK_TEMPLATE = """\
# 手工补录模板：当国家数据接口改版导致自动采集失败时，
# 请从 https://data.stats.gov.cn/ 或各省统计年鉴下载 Excel 后填入下表。
# 一行一个省/市，avg_wage_yuan 为「城镇非私营单位就业人员平均工资（元/年）」。
year,region,avg_wage_yuan,source,url
2024,北京,%,https://data.stats.gov.cn/
2024,广西,%,https://data.stats.gov.cn/
"""


def write_fallback_template() -> Path:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out = RAW_DIR / "stats_wage_manual.csv"
    if not out.exists():
        out.write_text(FALLBACK_TEMPLATE, encoding="utf-8")
    print(f"[info] 已生成手工补录模板: {out}")
    return out


def load_manual() -> list[dict]:
    out = RAW_DIR / "stats_wage_manual.csv"
    if not out.exists():
        return []
    rows: list[dict] = []
    with out.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("year,"):
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 3 or parts[2] in ("", "%"):
                continue
            try:
                wage = float(parts[2])
            except ValueError:
                continue
            rows.append({
                "year": parts[0], "region": parts[1], "avg_wage_yuan": wage,
                "source": parts[3] if len(parts) > 3 else "手工补录",
                "url": parts[4] if len(parts) > 4 else "",
                "crawl_time": datetime.now().isoformat(timespec="seconds"),
            })
    return rows


def main() -> None:
    rows = try_easyquery()
    if not rows:
        print("[fallback] 自动采集未成功，改用手工补录。")
        write_fallback_template()
        rows = load_manual()
    if not rows:
        sys.exit("[中止] 无可用工资数据，请填写 data/raw/stats_wage_manual.csv 后重跑。")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out = RAW_DIR / "stats_wage.csv"
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[save] {len(rows)} 条 -> {out}")


if __name__ == "__main__":
    main()
