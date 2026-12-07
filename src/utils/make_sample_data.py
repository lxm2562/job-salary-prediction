# -*- coding: utf-8 -*-
"""
样本数据生成器（仅在无法取得线上真实数据时使用）

重要声明
--------
本模块生成的 **不是真实招聘岗位**，而是依照 BOSS 直聘公开岗位列表的字段结构
与典型取值分布，用随机过程合成的一份结构一致的样例数据。它只用于：
  1. 在没有登录态 Cookie 的环境下跑通「采集 -> 清洗 -> 特征 -> 建模 -> 评估」全链路；
  2. 作为代码自检与接口契约测试的 fixture。

报告中引用的模型指标若来自本样例数据，均已明确标注为「样例数据上的流程验证」，
不得作为真实劳动力市场的结论。替换为真实数据只需：
    export BOSS_COOKIE='...' && python -m src.crawl.boss_crawler --keywords ... --cities ...
然后把 data/raw/boss_jobs_raw.json 换成真实产物，重跑后续脚本即可，代码零改动。

薪资生成过程刻意注入了以下「真实感」机制，使模型面临与真实数据同类的困难：
  - 相同岗位名在不同城市/学历/经验下薪资差异（城市系数 + 学历溢价 + 经验曲线）
  - 技能词的加成效应（如 大模型/PyTorch/架构设计 抬高薪资）
  - 约 8% 的「面议/薪资缺失」与 5% 的学历字段缺失
  - 薪资区间右偏 + 少量极高薪离群点
"""
from __future__ import annotations

import json
import random
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"

random.seed(20261130)

CITIES = ["南宁", "深圳", "广州", "杭州", "成都", "武汉", "长沙", "西安"]
# 城市薪酬基准系数（相对值，参照各城市薪酬水平的量级差异设定）
CITY_FACTOR = {
    "深圳": 1.30, "杭州": 1.22, "广州": 1.15, "成都": 0.98,
    "武汉": 0.95, "西安": 0.90, "长沙": 0.88, "南宁": 0.78,
}

KEYWORDS = ["数据分析", "机器学习", "算法工程师", "数据科学家", "深度学习",
            "计算机视觉", "自然语言处理", "推荐算法", "数据挖掘", "AI工程师"]

JOB_TEMPLATES = {
    "数据分析": ["数据分析师", "高级数据分析师", "业务数据分析", "数据分析实习生", "商业数据分析师"],
    "机器学习": ["机器学习工程师", "高级机器学习工程师", "机器学习算法工程师", "机器学习平台工程师"],
    "算法工程师": ["算法工程师", "高级算法工程师", "算法专家", "初级算法工程师"],
    "数据科学家": ["数据科学家", "高级数据科学家", "数据科学负责人"],
    "深度学习": ["深度学习工程师", "深度学习算法工程师", "深度学习研究员"],
    "计算机视觉": ["计算机视觉工程师", "CV算法工程师", "图像算法工程师", "视觉算法专家"],
    "自然语言处理": ["NLP工程师", "自然语言处理算法工程师", "大模型算法工程师", "NLP研究员"],
    "推荐算法": ["推荐算法工程师", "推荐系统工程师", "高级推荐算法工程师"],
    "数据挖掘": ["数据挖掘工程师", "用户增长数据挖掘", "高级数据挖掘工程师"],
    "AI工程师": ["AI应用工程师", "AI工程师", "大模型应用工程师", "智能对话算法工程师"],
}

INDUSTRIES = ["互联网", "人工智能", "计算机软件", "计算机硬件", "通信/网络设备",
              "电子商务", "游戏", "金融/投资", "医疗健康", "汽车研发/制造",
              "智能硬件", "教育", "广告营销", "大数据", "物联网"]

SCALES = ["0-20人", "20-99人", "100-499人", "500-999人", "1000-9999人", "10000人以上"]
STAGES = ["未融资", "天使轮", "A轮", "B轮", "C轮", "D轮及以上", "已上市", "不需要融资"]
DEGREES = ["大专", "本科", "硕士", "博士", "不限"]
EXPERIENCES = ["在校/应届", "经验不限", "1年以内", "1-3年", "3-5年", "5-10年", "10年以上"]

SKILL_POOL = {
    "通用编程": ["Python", "SQL", "Java", "C++", "Go", "Scala", "Shell"],
    "数据工具": ["Hadoop", "Spark", "Hive", "Flink", "Kafka", "Tableau", "PowerBI", "Airflow"],
    "机器学习": ["机器学习", "深度学习", "scikit-learn", "XGBoost", "LightGBM", "特征工程", "A/B测试"],
    "深度学习框架": ["PyTorch", "TensorFlow", "Keras", "ONNX", "vLLM"],
    "大模型": ["大模型", "LLM", "RAG", "LangChain", "Prompt工程", "Agent", "微调", "LoRA"],
    "CV": ["OpenCV", "目标检测", "图像分割", "YOLO", "多模态", "OCR"],
    "NLP": ["自然语言处理", "文本分类", "BERT", "Transformer", "知识图谱", "语音识别"],
    "推荐": ["推荐系统", "召回", "排序", "CTR预估", "用户画像"],
    "工程": ["Docker", "Kubernetes", "微服务", "Redis", "MySQL", "Linux", "模型部署", "MLOps"],
}

# 技能对薪资的乘性加成（模拟真实市场中稀缺技能的溢价）
SKILL_BONUS = {
    "大模型": 1.16, "LLM": 1.15, "RAG": 1.12, "Agent": 1.13, "微调": 1.11, "LoRA": 1.10,
    "PyTorch": 1.06, "TensorFlow": 1.05, "多模态": 1.12, "知识图谱": 1.07,
    "推荐系统": 1.06, "CTR预估": 1.08, "模型部署": 1.07, "MLOps": 1.09,
    "Kubernetes": 1.05, "Flink": 1.06, "深度学习": 1.04, "机器学习": 1.03,
    "XGBoost": 1.02, "特征工程": 1.02, "A/B测试": 1.03, "数据科学家": 1.05,
}

WELFARE_POOL = ["五险一金", "年终奖", "带薪年假", "股票期权", "定期体检", "绩效奖金",
                "补充医疗保险", "交通补助", "餐补", "通讯补贴", "节日福利", "员工旅游",
                "免费班车", "零食下午茶", "弹性工作", "加班补助", "住房补贴", "健身俱乐部"]

BUSINESS_DISTRICT = {
    "南宁": ["青秀·埌东", "西乡塘·安吉", "良庆·五象新区", "江南·亭子", "兴宁·朝阳广场"],
    "深圳": ["南山·科技园", "福田·CBD", "宝安·西乡", "龙岗·坂田", "前海·桂湾"],
    "广州": ["天河·珠江新城", "海珠·琶洲", "番禺·万博", "黄埔·科学城", "越秀·东风路"],
    "杭州": ["西湖·黄龙", "滨江·物联网街", "余杭·未来科技城", "萧山·钱江世纪城", "拱墅·武林"],
    "成都": ["高新·天府三街", "天府新区·兴隆湖", "锦江·春熙路", "武侯·科华路", "成华·建设路"],
    "武汉": ["东湖高新·光谷", "洪山·街道口", "江汉·武汉CBD", "武昌·中南路", "经开·沌口"],
    "长沙": ["岳麓·麓谷", "芙蓉·五一广场", "雨花·高铁新城", "开福·浏阳河", "长沙县·星沙"],
    "西安": ["高新·软件新城", "雁塔·小寨", "未央·经开区", "曲江·文化产业区", "航天基地"],
}

# 岗位名 -> 基准月薪（千元）
BASE_SALARY = {
    "数据分析": 7.5, "机器学习": 12.0, "算法工程师": 12.5, "数据科学家": 15.0,
    "深度学习": 13.0, "计算机视觉": 12.8, "自然语言处理": 13.2, "推荐算法": 13.0,
    "数据挖掘": 9.5, "AI工程师": 12.0,
}
EXP_FACTOR = {
    "在校/应届": 0.42, "经验不限": 0.72, "1年以内": 0.55, "1-3年": 1.0,
    "3-5年": 1.38, "5-10年": 1.70, "10年以上": 1.85,
}
DEGREE_FACTOR = {"不限": 0.95, "大专": 0.85, "本科": 1.0, "硕士": 1.22, "博士": 1.45}
SCALE_FACTOR = {"0-20人": 0.88, "20-99人": 0.95, "100-499人": 1.0,
                "500-999人": 1.06, "1000-9999人": 1.13, "10000人以上": 1.22}


def _pick_skills(keyword: str) -> list[str]:
    pool = ["通用编程", "数据工具", "机器学习", "工程"]
    if keyword in ("深度学习", "计算机视觉", "机器学习", "算法工程师"):
        pool += ["深度学习框架", "CV"]
    if keyword in ("自然语言处理", "AI工程师", "算法工程师", "机器学习"):
        pool += ["NLP", "大模型"]
    if keyword == "推荐算法":
        pool += ["推荐", "机器学习"]
    if keyword in ("数据分析", "数据挖掘"):
        pool += ["数据工具"]
    n = random.randint(3, 8)
    out: list[str] = []
    for _ in range(n * 3):
        cat = random.choice(pool)
        s = random.choice(SKILL_POOL[cat])
        if s not in out:
            out.append(s)
        if len(out) >= n:
            break
    return out


def _salary_to_desc(lo: float, hi: float) -> str:
    """按 BOSS 的展示习惯生成 '15-25K' / '150-250元/天' 之类文本。"""
    if random.random() < 0.04:
        days = random.choice([300, 350, 400, 450, 500])
        return f"{days-100}-{days}元/天"
    return f"{lo:g}-{hi:g}K"


def gen_one(keyword: str, city: str) -> dict:
    job_name = random.choice(JOB_TEMPLATES[keyword])
    exp = random.choices(EXPERIENCES, weights=[6, 10, 8, 30, 26, 16, 4])[0]
    deg = random.choices(DEGREES, weights=[8, 20, 46, 20, 6])[0]
    scale = random.choices(SCALES, weights=[10, 22, 28, 14, 18, 8])[0]
    skills = _pick_skills(keyword)

    base = BASE_SALARY[keyword] * CITY_FACTOR[city] * EXP_FACTOR[exp] * DEGREE_FACTOR[deg]
    base *= SCALE_FACTOR[scale]
    bonuses = sorted([SKILL_BONUS[s] for s in skills if s in SKILL_BONUS], reverse=True)
    for i, b in enumerate(bonuses):
        # 只让最强的 3 个技能全额生效，其余衰减，避免连乘把薪资推到离谱量级
        w = 1.0 if i < 3 else 0.25
        base *= 1.0 + (b - 1.0) * w
    base *= random.lognormvariate(0, 0.13)          # 右偏噪声
    if random.random() < 0.03:                       # 极高薪离群点（专家岗）
        base *= random.uniform(1.6, 2.1)

    lo = max(2.0, round(base * random.uniform(0.85, 0.93), 1))
    hi = round(lo * random.uniform(1.15, 1.35), 1)
    # 薪资缺失/面议
    if random.random() < 0.08:
        salary = random.choice(["面议", "薪资面议", ""])
    else:
        salary = _salary_to_desc(lo, hi)

    district = random.choice(list(BUSINESS_DISTRICT[city]))
    parts = district.split("·")
    area = parts[0]
    biz = parts[1] if len(parts) > 1 else parts[0]
    return {
        "encryptJobId": "SAMPLE-" + "".join(random.choices("0123456789abcdef", k=16)),
        "jobName": job_name,
        "salaryDesc": salary,
        "cityName": city,
        "areaDistrict": area,
        "businessDistrict": biz,
        "jobExperience": exp,
        "jobDegree": deg if random.random() > 0.05 else "",      # 5% 学历缺失
        "skills": skills,
        "brandName": f"{random.choice(['星海','云图','智元','数擎','博通','锐思','同创','启明','和光','方舟'])}"
                     f"{random.choice(['科技','数据','智能','信息','网络','软件'])}"
                     f"{random.choice(['有限公司','股份有限公司','(深圳)有限公司','集团'])}",
        "brandIndustry": random.choice(INDUSTRIES),
        "brandScaleName": scale,
        "brandStageName": random.choice(STAGES),
        "welfareList": random.sample(WELFARE_POOL, k=random.randint(2, 7)),
        "jobLabels": [],
        "search_keyword": keyword,
        "search_city": city,
        "crawl_time": datetime.now().isoformat(timespec="seconds"),
        "is_sample": True,
    }


def generate(n: int = 3000) -> list[dict]:
    rows = []
    for _ in range(n):
        kw = random.choice(KEYWORDS)
        city = random.choices(CITIES, weights=[30, 20, 14, 10, 8, 6, 6, 6])[0]
        rows.append(gen_one(kw, city))
    return rows


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    args = ap.parse_args()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    rows = generate(args.n)
    out = RAW_DIR / "boss_jobs_raw.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[save] {len(rows)} 条样例岗位 -> {out}")
    print("注意：这是结构一致的合成样例数据，不是真实招聘岗位，仅用于跑通流程。")


if __name__ == "__main__":
    main()
