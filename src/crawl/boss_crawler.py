# -*- coding: utf-8 -*-
"""
数据源 1（主数据）：BOSS 直聘岗位搜索接口采集

接口: GET https://www.zhipin.com/wapi/zpgeek/search/joblist.json
返回: JSON，岗位列表在 zpData.jobList

合规说明
--------
1. 该接口为非官方公开接口，需要浏览器登录态 Cookie。本模块不会绕过任何
   鉴权机制，不使用代理解封、不伪造签名，只携带使用者本人在浏览器中
   登录后可获得的 Cookie。
2. 严格遵守目标站点 robots.txt 与《用户协议》；采集前请先阅读
   https://www.zhipin.com/robots.txt 并确认允许抓取的路径。
3. 默认限速 3~6 秒随机间隔、单关键词最多 10 页，避免对服务方造成压力。
4. 采集结果仅用于学术研究，不对外发布原始岗位数据；报告中只出现统计量。
5. 不得采集简历、聊天记录、HR 联系方式等个人信息。本模块只取岗位公开字段。

用法
----
export BOSS_COOKIE='你在浏览器登录后复制的完整 Cookie 字符串'
python -m src.crawl.boss_crawler --keywords 数据分析 机器学习 --cities 南宁 深圳 --pages 5
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Iterable

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"

# 城市 -> BOSS 城市编码（常用城市，完整表见 https://www.zhipin.com/wapi/zpCommon/data/city.json）
CITY_CODES = {
    "全国": "100010000",
    "北京": "101010100",
    "上海": "101020100",
    "广州": "101280100",
    "深圳": "101280600",
    "南宁": "101300100",
    "桂林": "101300500",
    "成都": "101270100",
    "杭州": "101210100",
    "武汉": "101200100",
    "西安": "101110100",
    "长沙": "101250100",
    "南京": "101190100",
    "重庆": "101040100",
    "郑州": "101180100",
    "济南": "101120100",
    "合肥": "101220100",
    "福州": "101230100",
    "昆明": "101290100",
    "贵阳": "101260100",
    "南昌": "101240100",
}

BASE_URL = "https://www.zhipin.com/wapi/zpgeek/search/joblist.json"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "zh-CN,zh;q=0.9",
    "Referer": "https://www.zhipin.com/web/geek/job",
    "X-Requested-With": "XMLHttpRequest",
}


def _build_session() -> requests.Session:
    cookie = os.environ.get("BOSS_COOKIE", "").strip()
    if not cookie:
        sys.exit(
            "[中止] 未检测到环境变量 BOSS_COOKIE。\n"
            "        请在浏览器登录 BOSS 直聘后，从 DevTools -> Network -> 任一请求\n"
            "        的 Request Headers 中复制 Cookie，然后执行：\n"
            "        export BOSS_COOKIE='粘贴的内容'"
        )
    sess = requests.Session()
    sess.headers.update(HEADERS)
    sess.headers["Cookie"] = cookie
    return sess


def fetch_page(sess: requests.Session, keyword: str, city_code: str, page: int,
               retries: int = 3) -> list[dict]:
    """抓取单页。返回 jobList；失败返回空列表。"""
    params = {
        "scene": "1",
        "query": keyword,
        "city": city_code,
        "page": page,
        "pageSize": "30",
        "experience": "", "payType": "", "partTime": "", "degree": "",
        "industry": "", "scale": "", "stage": "", "position": "",
        "jobType": "", "salary": "", "multiBusinessDistrict": "", "multiSubway": "",
    }
    for attempt in range(1, retries + 1):
        try:
            resp = sess.get(BASE_URL, params=params, timeout=15)
            if resp.status_code != 200:
                print(f"  [warn] HTTP {resp.status_code}，第 {attempt} 次重试")
                time.sleep(2 ** attempt)
                continue
            payload = resp.json()
            code = payload.get("code")
            if code not in (0, None):
                # code 37 / 302 等均代表风控或登录态失效
                print(f"  [warn] 接口返回 code={code}, msg={payload.get('message')}")
                if attempt == retries:
                    return []
                time.sleep(3 ** attempt)
                continue
            return (payload.get("zpData") or {}).get("jobList") or []
        except Exception as exc:  # noqa: BLE001
            print(f"  [warn] 第 {attempt} 次异常: {exc}")
            time.sleep(2 ** attempt)
    return []


# 只保留建模需要的公开字段，不落库任何个人信息
KEEP_FIELDS = [
    "encryptJobId", "jobName", "salaryDesc", "cityName", "areaDistrict",
    "businessDistrict", "jobExperience", "jobDegree", "skills",
    "brandName", "brandIndustry", "brandScaleName", "brandStageName",
    "welfareList", "jobLabels",
]


def _slim(item: dict, keyword: str, city: str) -> dict:
    row = {k: item.get(k) for k in KEEP_FIELDS}
    row["search_keyword"] = keyword
    row["search_city"] = city
    row["crawl_time"] = datetime.now().isoformat(timespec="seconds")
    # skills 可能是 list 或逗号串，统一成 list
    sk = row.get("skills")
    if isinstance(sk, str):
        row["skills"] = [s.strip() for s in sk.replace("，", ",").split(",") if s.strip()]
    elif not isinstance(sk, list):
        row["skills"] = []
    return row


def crawl(keywords: Iterable[str], cities: Iterable[str], max_pages: int = 5,
          delay: tuple[float, float] = (3.0, 6.0)) -> list[dict]:
    sess = _build_session()
    records: list[dict] = []
    for city in cities:
        city_code = CITY_CODES.get(city)
        if not city_code:
            print(f"[skip] 未知城市: {city}")
            continue
        for kw in keywords:
            print(f"[crawl] 城市={city} 关键词={kw}")
            for page in range(1, max_pages + 1):
                items = fetch_page(sess, kw, city_code, page)
                if not items:
                    print(f"        第 {page} 页无数据，停止该组合")
                    break
                for it in items:
                    records.append(_slim(it, kw, city))
                print(f"        第 {page} 页 +{len(items)}，累计 {len(records)}")
                time.sleep(random.uniform(*delay))
    return records


def save(records: list[dict], filename: str = "boss_jobs_raw.json") -> Path:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out = RAW_DIR / filename
    out.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[save] {len(records)} 条 -> {out}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="BOSS 直聘岗位采集")
    ap.add_argument("--keywords", nargs="+", default=["数据分析", "机器学习", "算法工程师"])
    ap.add_argument("--cities", nargs="+", default=["南宁", "深圳"])
    ap.add_argument("--pages", type=int, default=5, help="每个城市×关键词最多抓几页")
    args = ap.parse_args()
    recs = crawl(args.keywords, args.cities, max_pages=args.pages)
    save(recs)


if __name__ == "__main__":
    main()
