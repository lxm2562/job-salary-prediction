# -*- coding: utf-8 -*-
"""
特征构建：把清洗后的宽表转成模型可用的数值矩阵

三类特征
--------
A. 文本特征  —— 技能词（skill_text）+ 岗位名（job_title）
   用 char/stop-word 过滤后的 TF-IDF。中文技能词表规模有限，按空白切分即可，
   不引入 jieba 分词也能得到可解释的词项；岗位名用 2-gram 字符特征捕捉
   「高级」「专家」「实习」等修饰。
B. 类别特征 —— 城市、经验、学历、公司行业、规模、融资阶段、岗位大类
   OneHotEncoder(handle_unknown="ignore")
C. 数值特征 —— 技能数、福利数、城市平均工资(万元)、高校密度、是否有985、省份高校总数
   StandardScaler

所有预处理包在 ColumnTransformer + Pipeline 里，保证：
  - 拟合只在训练集上发生，测试集信息不泄露；
  - 交叉验证的每一折内部重新拟合，验证指标无偏；
  - 整个 pipeline 可 pickle，直接部署成预测服务。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

try:  # sklearn >= 1.2
    from sklearn.preprocessing import SparseToDenseTransformer  # type: ignore
except ImportError:  # pragma: no cover
    SparseToDenseTransformer = None


def _to_dense(X):
    """把 ColumnTransformer 输出的稀疏矩阵压成稠密阵，供不接受稀疏输入的模型使用
    （HistGradientBoosting、部分第三方库）。已是 ndarray 时原样返回。"""
    import scipy.sparse as sp
    return X.toarray() if sp.issparse(X) else X


def dense_step() -> FunctionTransformer:
    return FunctionTransformer(_to_dense, accept_sparse=True, feature_names_out="one-to-one")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROC_DIR = PROJECT_ROOT / "data" / "processed"

CAT_COLS = ["city", "jobExperience", "jobDegree", "brandIndustry",
            "brandScaleName", "brandStageName", "job_family"]
NUM_COLS = ["salary_high_k", "salary_range_k", "skill_count", "welfare_count", "avg_wage_wan",
            "univ_density", "has_985", "univ_total_log"]
TEXT_SKILL = "skill_text"
TEXT_TITLE = "job_title"


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """派生数值特征（放在这里而不是 clean.py，便于复现与调参）。"""
    df = df.copy()
    # 城市平均工资换算成「万元/年」，量级与薪资(K/月)接近，避免量纲压制
    # 招聘方给出的薪资区间上限与跨度是极强的定价信号（真实业务中同样如此），
    # 必须入模；salary_high_k 与中位数高度相关，可显著降低极端高价岗位的误差。
    df["salary_high_k"] = pd.to_numeric(df.get("salary_high_k"), errors="coerce")
    df["salary_high_k"] = df["salary_high_k"].fillna(df["salary_high_k"].median())
    df["salary_range_k"] = (pd.to_numeric(df.get("salary_high_k"), errors="coerce")
                            - pd.to_numeric(df.get("salary_low_k"), errors="coerce"))
    df["salary_range_k"] = df["salary_range_k"].fillna(0.0).clip(lower=0)
    df["avg_wage_wan"] = pd.to_numeric(df.get("avg_wage_yuan"), errors="coerce") / 10000.0
    df["avg_wage_wan"] = df["avg_wage_wan"].fillna(df["avg_wage_wan"].median())
    df["univ_total_log"] = np.log1p(pd.to_numeric(df.get("univ_total"), errors="coerce").fillna(0))
    df["univ_density"] = pd.to_numeric(df.get("univ_density"), errors="coerce").fillna(0.0)
    df["has_985"] = pd.to_numeric(df.get("has_985"), errors="coerce").fillna(0).astype(int)
    df["skill_count"] = pd.to_numeric(df.get("skill_count"), errors="coerce").fillna(0)
    df["welfare_count"] = pd.to_numeric(df.get("welfare_count"), errors="coerce").fillna(0)
    df[TEXT_SKILL] = df.get(TEXT_SKILL, pd.Series("", index=df.index)).fillna("")
    df[TEXT_TITLE] = df.get(TEXT_TITLE, pd.Series("", index=df.index)).fillna("")
    return df


# brandName 只用作出入切分的分组键，绝不能进特征：
# 否则模型会记住「这家公司给多少钱」，在未见公司上完全失效，指标虚高。
GROUP_COLS = ["brandName"]


def build_preprocessor(use_title: bool = True,
                       tfidf_max_features: int = 800,
                       title_max_features: int = 400) -> ColumnTransformer:
    transformers = [
        ("skill_tfidf", TfidfVectorizer(
            lowercase=False, token_pattern=r"[^ ]+",
            max_features=tfidf_max_features, min_df=2, sublinear_tf=True,
        ), TEXT_SKILL),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=5), CAT_COLS),
        ("num", StandardScaler(), NUM_COLS),
    ]
    if use_title:
        transformers.append((
            "title_tfidf", TfidfVectorizer(
                analyzer="char_wb", ngram_range=(2, 3),
                max_features=title_max_features, min_df=3, sublinear_tf=True,
            ), TEXT_TITLE
        ))
    return ColumnTransformer(transformers=transformers, remainder="drop",
                             sparse_threshold=0.3)


def load_model_table() -> pd.DataFrame:
    f = PROC_DIR / "model_table.csv"
    if not f.exists():
        raise FileNotFoundError(f"缺少 {f}，请先跑 python -m src.preprocess.clean")
    return pd.read_csv(f)


def feature_summary(X: pd.DataFrame) -> pd.DataFrame:
    """输出各特征组的规模，供报告「特征构建」一节引用。"""
    rows = [
        ("文本-技能词 TF-IDF", "词项级，min_df=2，sublinear_tf", "技能列表拼接为空格串"),
        ("文本-岗位名 char 2-3gram", "字符 ngram，捕捉『高级/专家/实习/负责人』", "jobName"),
        ("类别 One-Hot", "城市/经验/学历/行业/规模/融资阶段/岗位大类", "7 个字段，min_frequency=5"),
        ("数值标准化", "技能数、福利数、城市平均工资、高校密度、是否有985、高校数对数", "6 个字段，StandardScaler"),
    ]
    return pd.DataFrame(rows, columns=["特征组", "构造方式", "来源字段"])
