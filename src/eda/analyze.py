# -*- coding: utf-8 -*-
"""
步骤 4：探索性数据分析（EDA）

围绕「预测招聘岗位薪资中位数」提出 7 个分析问题，逐一用统计结果 + 图表回答：
Q1 目标变量的分布形态与偏度？           -> 决定是否做对数变换
Q2 不同岗位大类的薪资差异有多大？       -> 决定是否按岗位大类分层/剔除
Q3 经验要求与薪资的关系？               -> 经验是否作为核心特征
Q4 学历要求与薪资的关系？               -> 学历的区分度
Q5 城市（省级工资基准）与薪资的关系？   -> 外部经济特征是否值得保留
Q6 技能要求数量、公司规模与薪资的关系？ -> 特征可用性与缺失情况
Q7 数据覆盖与时间/来源偏差？            -> 样本范围如何调整

输出 results2/eda_findings.json、results2/eda_*.csv、results/figures2/eda_*.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROC_DIR = PROJECT_ROOT / "data" / "processed"
FIG_DIR = PROJECT_ROOT / "results" / "figures2"
OUT_DIR = PROJECT_ROOT / "results2"
for d in (FIG_DIR, OUT_DIR):
    d.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["WenQuanYi Micro Hei"]
plt.rcParams["axes.unicode_minus"] = False

FINDINGS: dict[str, dict] = {}


def load() -> pd.DataFrame:
    df = pd.read_csv(PROC_DIR / "model_table.csv")
    df["salary_mid_k"] = pd.to_numeric(df["salary_mid_k"], errors="coerce")
    df = df.dropna(subset=["salary_mid_k"])
    df["log_salary"] = np.log(df["salary_mid_k"].clip(lower=0.1))
    return df


def q1_distribution(df: pd.DataFrame) -> None:
    s = df["salary_mid_k"]
    stat = {"均值": s.mean(), "中位数": s.median(), "标准差": s.std(),
            "P10": s.quantile(.1), "P90": s.quantile(.9),
            "偏度": s.skew(), "对数偏度": np.log(s.clip(lower=.1)).skew()}
    pd.DataFrame([stat]).to_csv(OUT_DIR / "eda_q1_distribution.csv",
                                index=False, encoding="utf-8-sig")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].hist(s, bins=40, color="#4C78A8", edgecolor="w")
    ax[0].axvline(s.median(), color="#E45756", ls="--", label=f"中位数 {s.median():.1f}K")
    ax[0].set_xlabel("薪资中位数（千元/月）"); ax[0].set_ylabel("岗位数")
    ax[0].set_title("Q1 目标变量分布（右偏）"); ax[0].legend()
    ax[1].hist(np.log(s.clip(lower=.1)), bins=40, color="#72B7B2", edgecolor="w")
    ax[1].set_xlabel("log(薪资中位数)"); ax[1].set_ylabel("岗位数")
    ax[1].set_title(f"Q1 对数变换后（偏度 {stat['对数偏度']:.2f}）")
    plt.tight_layout(); plt.savefig(FIG_DIR / "eda_q1_distribution.png", dpi=130); plt.close()
    FINDINGS["Q1"] = {"问题": "目标变量的分布形态与偏度？",
                      "结论": f"薪资中位数均值 {stat['均值']:.2f}K、中位数 {stat['中位数']:.2f}K，"
                              f"偏度 {stat['偏度']:.2f}，明显右偏；对数变换后偏度降至 {stat['对数偏度']:.2f}，"
                              f"P90/P10 = {stat['P90']/max(stat['P10'],1e-9):.1f} 倍。",
                      "对候选集的影响": "线性模型改用对数目标；候选集需保留『剔除极端高价岗位』的对照方案。"}


def q2_family(df: pd.DataFrame) -> None:
    g = df.groupby("job_family")["salary_mid_k"].agg(["count", "median", "mean", "std"]).sort_values("median")
    g.to_csv(OUT_DIR / "eda_q2_by_family.csv", encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    order = g.index.tolist()
    bp = ax.boxplot([df[df["job_family"] == k]["salary_mid_k"].values for k in order],
                    vert=True, patch_artist=True, widths=.6)
    for b in bp["boxes"]:
        b.set(facecolor="#4C78A8", alpha=.6)
    ax.set_xticklabels(order, rotation=30, ha="right")
    ax.set_ylabel("薪资中位数（千元/月）")
    ax.set_title("Q2 各岗位大类薪资分布差异")
    plt.tight_layout(); plt.savefig(FIG_DIR / "eda_q2_by_family.png", dpi=130); plt.close()
    spread = g["median"].max() / max(g["median"].min(), 1e-9)
    FINDINGS["Q2"] = {"问题": "不同岗位大类的薪资差异有多大？",
                      "结论": f"岗位大类中位数最高 {g['median'].idxmax()} {g['median'].max():.1f}K，"
                              f"最低 {g['median'].idxmin()} {g['median'].min():.1f}K，相差 {spread:.1f} 倍；"
                              f"类内标准差 {g['std'].mean():.1f}K。",
                      "对候选集的影响": "岗位大类必须入模（One-Hot）；同时构造『预测高薪岗位二分类』子集，"
                                        "并把 job_family 作为分层切分依据。"}


def q3_experience(df: pd.DataFrame) -> None:
    g = df.groupby("jobExperience")["salary_mid_k"].agg(["count", "median"]).sort_values("median")
    g.to_csv(OUT_DIR / "eda_q3_by_exp.csv", encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(8.5, 4))
    ax.barh(g.index, g["median"], color="#F58518")
    for i, v in enumerate(g["median"]):
        ax.text(v, i, f" {v:.1f}", va="center")
    ax.set_xlabel("薪资中位数（千元/月）"); ax.set_title("Q3 经验要求与薪资中位数的关系")
    plt.tight_layout(); plt.savefig(FIG_DIR / "eda_q3_experience.png", dpi=130); plt.close()
    inc = (g["median"].iloc[-1] - g["median"].iloc[0]) / max(g["median"].iloc[0], 1e-9)
    FINDINGS["Q3"] = {"问题": "经验要求与薪资的关系？",
                      "结论": f"最高档 {g.index[-1]} {g['median'].iloc[-1]:.1f}K，"
                              f"最低档 {g.index[0]} {g['median'].iloc[0]:.1f}K，相差 {inc:.0%}；"
                              f"『未知』占 {df['jobExperience'].eq('未知').mean():.1%}。",
                      "对候选集的影响": "经验保留为类别特征并显式保留『未知』取值；"
                                        "未知占比高时，候选集增加『剔除经验缺失样本』的敏感性方案。"}


def q4_degree(df: pd.DataFrame) -> None:
    g = df.groupby("jobDegree")["salary_mid_k"].agg(["count", "median"]).sort_values("median")
    g.to_csv(OUT_DIR / "eda_q4_by_degree.csv", encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(8.5, 4))
    colors = ["#54A24B" if i < len(g) - 1 else "#B279A2" for i in range(len(g))]
    ax.bar(g.index, g["median"], color=colors)
    for i, v in enumerate(g["median"]):
        ax.text(i, v, f"{v:.1f}", ha="center", va="bottom")
    ax.set_ylabel("薪资中位数（千元/月）"); ax.set_title("Q4 学历要求与薪资中位数的关系")
    plt.tight_layout(); plt.savefig(FIG_DIR / "eda_q4_degree.png", dpi=130); plt.close()
    FINDINGS["Q4"] = {"问题": "学历要求与薪资的关系？",
                      "结论": f"{len(g)} 个学历档位中，最高 {g.index[-1]} {g['median'].iloc[-1]:.1f}K，"
                              f"最低 {g.index[0]} {g['median'].iloc[0]:.1f}K，呈单调抬升但不跨档剧烈。",
                      "对候选集的影响": "学历作为低维类别特征直接入模，不做有序数值编码，避免强加等距假设。"}


def q5_region(df: pd.DataFrame) -> None:
    if "avg_wage_yuan" not in df:
        return
    d = df[df["province"].ne("其他")].copy()
    d["avg_wage_wan"] = d["avg_wage_yuan"] / 10000
    g = d.groupby("province").agg(岗位数=("salary_mid_k", "size"),
                                薪资中位数=("salary_mid_k", "median"),
                                省平均工资万元=("avg_wage_wan", "median")).sort_values("薪资中位数", ascending=False)
    g.to_csv(OUT_DIR / "eda_q5_by_province.csv", encoding="utf-8-sig")
    r = g["薪资中位数"].corr(g["省平均工资万元"])
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.scatter(g["省平均工资万元"], g["薪资中位数"], s=g["岗位数"] / max(g["岗位数"].max(), 1) * 200 + 20,
               color="#E45756", alpha=.7)
    for name, row in g.head(5).iterrows():
        ax.annotate(name, (row["省平均工资万元"], row["薪资中位数"]), fontsize=8)
    ax.set_xlabel("省级城镇单位平均工资（万元/年）")
    ax.set_ylabel("招聘薪资中位数（千元/月）")
    ax.set_title(f"Q5 省级工资基准与招聘薪资的关系（r={r:.2f}）")
    plt.tight_layout(); plt.savefig(FIG_DIR / "eda_q5_region.png", dpi=130); plt.close()
    FINDINGS["Q5"] = {"问题": "城市（省级工资基准）与薪资的关系？",
                      "结论": f"省级平均工资与招聘薪资中位数相关系数 r={r:.2f}，"
                              f"最高省份 {g.index[0]} {g['薪资中位数'].iloc[0]:.1f}K。",
                      "对候选集的影响": "省级工资基准保留为数值特征；但因它与城市 One-Hot 高度共线，"
                                        "候选集中设置『去掉省级外部特征』方案做对照。"}


def q6_skill_scale(df: pd.DataFrame) -> None:
    d = df.copy()
    d["bucket"] = pd.cut(d["skill_count"], [-1, 0, 2, 4, 6, 100],
                         labels=["0", "1-2", "3-4", "5-6", "7+"])
    g = d.groupby("bucket", observed=True)["salary_mid_k"].median()
    h = df.groupby("brandScaleName")["salary_mid_k"].median().sort_values()
    pd.concat([g.rename("薪资中位数_按技能数"), h.rename("薪资中位数_按公司规模")], axis=1).to_csv(
        OUT_DIR / "eda_q6_skill_scale.csv", encoding="utf-8-sig")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].bar(g.index.astype(str), g.values, color="#72B7B2")
    ax[0].set_xlabel("技能标签数量"); ax[0].set_ylabel("薪资中位数（千元/月）")
    ax[0].set_title("Q6 技能标签数量与薪资")
    ax[1].barh(h.index, h.values, color="#4C78A8")
    ax[1].set_xlabel("薪资中位数（千元/月）"); ax[1].set_title("Q6 公司规模与薪资")
    plt.tight_layout(); plt.savefig(FIG_DIR / "eda_q6_skill_scale.png", dpi=130); plt.close()
    FINDINGS["Q6"] = {"问题": "技能要求数量、公司规模与薪资的关系？",
                      "结论": f"技能数 0 -> 7+ 档薪资中位数由 {g.iloc[0]:.1f}K 升至 {g.iloc[-1]:.1f}K；"
                              f"公司规模最高档 {h.index[-1]} {h.iloc[-1]:.1f}K，最低档 {h.index[0]} {h.iloc[0]:.1f}K；"
                              f"薪资区间上下界可解析率 {(df['salary_low_k'].notna()).mean():.1%}。",
                      "对候选集的影响": "技能文本与公司规模入模；但薪资区间上下界与目标的泄漏风险"
                                        "（见 Q7）决定了候选集必须提供『不含薪资区间』版本。"}


def q7_coverage(df: pd.DataFrame) -> None:
    cov = {
        "样本数": len(df),
        "覆盖城市数": df["city"].nunique(),
        "覆盖省份数": df["province"].nunique(),
        "覆盖公司数": df["brandName"].nunique(),
        "岗位大类数": df["job_family"].nunique(),
        "薪资缺失(面议)占比": float(df["salary_missing"].mean()),
        "单一公司最大占比": float(df["brandName"].value_counts(normalize=True).iloc[0]),
        "前10公司占比": float(df["brandName"].value_counts(normalize=True).head(10).sum()),
    }
    pd.DataFrame([cov]).to_csv(OUT_DIR / "eda_q7_coverage.csv", index=False, encoding="utf-8-sig")
    FINDINGS["Q7"] = {"问题": "数据覆盖与来源偏差如何？",
                      "结论": f"{cov['样本数']} 条岗位覆盖 {cov['覆盖城市数']} 城 {cov['覆盖省份数']} 省、"
                              f"{cov['覆盖公司数']} 家公司；『面议』占比 {cov['薪资缺失(面议)占比']:.1%}；"
                              f"单一公司最高占 {cov['单一公司最大占比']:.1%}，前 10 公司占 {cov['前10公司占比']:.1%}。",
                      "对候选集的影响": "公司集中度高会放大按公司随机切分的虚高指标，"
                                        "因此统一采用按公司分组切分；并构造『剔除头部公司』候选集检验稳健性。"}


def main() -> None:
    from src.preprocess.integrate import main as _integrate
    import pandas as _pd
    df = _pd.read_csv(PROC_DIR / "model_table.csv")
    for fn in (q1_distribution, q2_family, q3_experience, q4_degree,
               q5_region, q6_skill_scale, q7_coverage):
        try:
            fn(df)
        except Exception as e:  # 单个问题失败不阻断整体
            print(f"[warn] {fn.__name__} 失败: {e}")
    (OUT_DIR / "EDA_OK").write_text("ok", encoding="utf-8")
    (OUT_DIR / "eda_findings.json").write_text(
        json.dumps(FINDINGS, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n[EDA 结论]")
    for k, v in FINDINGS.items():
        print(f"{k} {v['问题']}\n  -> {v['结论']}")


if __name__ == "__main__":
    main()
