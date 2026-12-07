# -*- coding: utf-8 -*-
"""
数据源 3（教育侧补充）：教育部「全国高等学校名单」

入口: 教育部政府门户网站 -> 公开 -> 全国高等学校名单
      例: https://www.moe.gov.cn/jyb_xxgk/s5743/s5744/202606/W020260618307096078684.xls
      （每年更新一次，最新链接请从 https://www.moe.gov.cn/jyb_xxgk/s5743/s5744/
        列表页解析「全国普通高等学校名单」中附件的真实 href，不要硬编码）

采集方式
--------
1. 解析公开列表页，正则匹配标题含「全国普通高等学校名单」的条目，取其 .xls 链接；
2. requests 下载 xls；
3. pandas.read_excel 读取，跨行的「XX省(NN所)」分组行向下填充为省份；
4. 输出规范 CSV：school_name, school_code, authority, province, level, remark

用途
----
提供「岗位所在城市的高校资源密度 / 是否有 985·211 院校」这一教育供给特征，
用于检验城市教育供给与该城市岗位薪酬水平之间的关系。
这是完全独立于招聘平台的第三方数据源，可做交叉核验。
"""
from __future__ import annotations

import re
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"

LIST_PAGE = "https://www.moe.gov.cn/jyb_xxgk/s5743/s5744/"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
    ),
    "Referer": "https://www.moe.gov.cn/",
}

# 已知的历史附件（列表页解析失败时兜底，使用时请替换为最新一期）
KNOWN_XLS = [
    "https://www.moe.gov.cn/jyb_xxgk/s5743/s5744/202606/W020260618307096078684.xls",
]


def resolve_xls_url() -> str:
    """从教育部公开列表页解析出最新一期名单的 xls 链接。"""
    try:
        r = requests.get(LIST_PAGE, headers=HEADERS, timeout=20)
        r.encoding = r.apparent_encoding
        html = r.text
        # 找 <a href="...xls">全国普通高等学校名单...</a>
        pat = re.compile(
            r'href="([^"]+\.xls)"[^>]*>([^<]*(?:全国普通高等学校名单|高等学校名单)[^<]*)</a>'
        )
        hits = pat.findall(html)
        if hits:
            url = hits[0][0]
            if url.startswith("./"):
                url = LIST_PAGE + url[2:]
            elif url.startswith("/"):
                url = "https://www.moe.gov.cn" + url
            print(f"[ok] 解析到名单附件: {hits[0][1].strip()} -> {url}")
            return url
        print("[warn] 列表页未匹配到名单链接，使用已知附件")
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] 列表页解析失败: {exc}")
    return KNOWN_XLS[0]


def download(url: str) -> bytes:
    print(f"[get] {url}")
    r = requests.get(url, headers=HEADERS, timeout=60)
    r.raise_for_status()
    return r.content


def parse(blob: bytes) -> pd.DataFrame:
    import io
    try:
        df = pd.read_excel(io.BytesIO(blob))
    except Exception:
        # 有的年份是 HTML 伪装的 xls
        dfs = pd.read_html(io.BytesIO(blob))
        df = max(dfs, key=lambda d: d.shape[0])
    df.columns = [str(c).strip() for c in df.columns]

    # 定位列（不同年份表头文字略有差异，按关键字模糊匹配）
    def find_col(*keys: str) -> str | None:
        for c in df.columns:
            if any(k in c for k in keys):
                return c
        return None

    c_name = find_col("学校名称")
    c_code = find_col("学校标识码", "标识码")
    c_auth = find_col("主管部门")
    c_prov = find_col("所在地", "省份", "地区")
    c_level = find_col("办学层次", "层次")
    c_remark = find_col("备注")
    if not c_name:
        sys.exit("[中止] 无法识别「学校名称」列，请检查名单格式")

    out = pd.DataFrame({
        "school_name": df[c_name].astype(str).str.strip(),
        "school_code": df[c_code].astype(str).str.strip() if c_code else "",
        "authority": df[c_auth].astype(str).str.strip() if c_auth else "",
        "province": df[c_prov].astype(str).str.strip() if c_prov else "",
        "level": df[c_level].astype(str).str.strip() if c_level else "",
        "remark": df[c_remark].astype(str).str.strip() if c_remark else "",
    })

    # 「北京市(92所)」这类分组行 -> 向下填充省份
    prov_pat = re.compile(r"^([\u4e00-\u9fa5]{2,4}?)(?:省|市|自治区|特别行政区)?\s*[\(（]\d+所[\)）]$")
    cur_prov = None
    keep = []
    for _, row in out.iterrows():
        m = prov_pat.match(row["school_name"])
        if m:
            cur_prov = m.group(1)
            continue
        if cur_prov and row["province"] in ("", "nan", "None"):
            row["province"] = cur_prov
        keep.append(row)
    out = pd.DataFrame(keep)
    out = out[out["school_name"].str.len() >= 2]
    out["crawl_time"] = datetime.now().isoformat(timespec="seconds")
    return out.reset_index(drop=True)


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    url = resolve_xls_url()
    blob = download(url)
    (RAW_DIR / "moe_universities.xls").write_bytes(blob)
    df = parse(blob)
    out = RAW_DIR / "moe_universities.csv"
    df.to_csv(out, index=False, encoding="utf-8")
    print(f"[save] {len(df)} 所高校 -> {out}")
    print(df.groupby("province").size().sort_values(ascending=False).head(10))


if __name__ == "__main__":
    main()
