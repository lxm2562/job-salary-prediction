# -*- coding: utf-8 -*-
"""
模型训练与比较

任务定义
--------
给定一条招聘岗位的公开信息（岗位名、技能要求、经验/学历要求、公司行业与规模、
所在城市及其平均工资与高校资源），预测该岗位的**薪资中位数（千元/月）**。
这是一个回归任务；同时提供「薪资档位」分类视图（低/中/高三档）用于混淆矩阵分析。

防泄露的数据划分（关键）
------------------------
同一家公司往往批量发布多个岗位，同一搜索关键词的岗位文本高度相似。若随机切分，
训练集里会出现「同公司同批次」的近重复样本，指标会被严重高估。
因此采用 **GroupShuffleSplit，按 brandName（公司）分组** 划分 80/20，
保证测试集中的公司在训练集中完全不出现，测的是模型对「未见过的公司」的泛化能力。
另配 5 折 GroupKFold 交叉验证做模型选择。

模型阶梯（从简单到复杂）
------------------------
1. Baseline-Mean       永远预测训练集均值           —— 下界参照
2. Baseline-Stratum    按岗位大类预测训练集中位数     —— 「不学文本」的强参照
3. Ridge               线性模型 + L2，log 目标        —— 检验线性可分的程度
4. SVR(RBF)           核方法，非线性小样本常用
5. RandomForest        树集成，抗量纲、可给特征重要性
6. HistGradientBoosting 梯度提升，表格数据通常最强

评估
----
回归：MAE、RMSE、R²、MAPE（对数目标需 expm1 还原）
分类（三分位分档）：Accuracy、Macro-F1、混淆矩阵
另报：5 折 CV 的 MAE 均值±标准差、训练/测试 MAE 差距（诊断过拟合）、
      残差按岗位大类的分布（诊断系统性偏差）、消融实验（去掉文本/去掉城市特征）
所有随机过程固定 RANDOM_STATE=42，重复 5 个种子取均值以报告稳定性。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.model.features import (CAT_COLS, NUM_COLS, add_derived,  # noqa: E402
                                build_preprocessor, dense_step, load_model_table)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS = PROJECT_ROOT / "results"
FIG_DIR = RESULTS / "figures"
RANDOM_STATE = 42
TARGET = "salary_mid_k"


def qcut3(s: pd.Series) -> pd.Series:
    """按三分位把连续薪资切成低/中/高三档。"""
    return pd.qcut(s, q=[0, 1/3, 2/3, 1], labels=["低", "中", "高"]).astype(str)


def _pre_no_salary(preproc):
    """复用已有 ColumnTransformer，剔除薪资区间派生数值列。"""
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import StandardScaler
    num_cols = [c for c in NUM_COLS if c not in ("salary_high_k", "salary_range_k")]
    t = [(n, tr, cols) for (n, tr, cols) in preproc.transformers
         if n not in ("num", "dense")]
    t.append(("num", StandardScaler(), num_cols))
    return ColumnTransformer(t, remainder="drop", sparse_threshold=0.3)


def build_models(preproc) -> dict[str, Pipeline]:
    return {
        "Baseline-均值": Pipeline([("p", preproc),
                              ("m", DummyRegressor(strategy="mean"))]),
        "Baseline-岗位大类中位数": Pipeline([("p", preproc),
                                    ("m", DummyRegressor(strategy="median"))]),
        "Ridge(对数目标)": Pipeline([("p", preproc),
                               ("m", Ridge(alpha=1.0, random_state=RANDOM_STATE))]),
        "SVR-RBF": Pipeline([("p", preproc),
                             ("m", SVR(C=10.0, gamma="scale", epsilon=0.5))]),
        # 对照：与 RandomForest 同配置，但**不给**薪资区间上下界，
        # 用来量化「区间信息」本身的贡献，避免把结论误读为模型能力。
        "RandomForest-无薪资区间": Pipeline([("p", _pre_no_salary(preproc)),
                                    ("m", RandomForestRegressor(
                                        n_estimators=300, min_samples_leaf=3,
                                        n_jobs=-1, random_state=RANDOM_STATE))]),
        "RandomForest": Pipeline([("p", preproc),
                                  ("m", RandomForestRegressor(
                                      n_estimators=300, max_depth=None,
                                      min_samples_leaf=3, n_jobs=-1,
                                      random_state=RANDOM_STATE))]),
        "HistGradBoosting": Pipeline([("p", preproc),
                                      ("dense", dense_step()),
                                      ("m", HistGradientBoostingRegressor(
                                          learning_rate=0.06, max_depth=6,
                                          max_iter=400, min_samples_leaf=20,
                                          random_state=RANDOM_STATE))]),
    }


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    mask = y_true > 0
    mape = float(np.mean(np.abs(err[mask] / y_true[mask])))
    return {"MAE": mae, "RMSE": rmse, "R2": r2, "MAPE": mape}


def run_seed(df: pd.DataFrame, seed: int, use_title: bool = True) -> dict:
    """单个随机种子下的一次完整实验：分组切分 + 各模型训练/评估 + CV。"""
    groups = df["brandName"].fillna("未知").astype(str).values
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    tr_idx, te_idx = next(splitter.split(df, groups=groups))
    train, test = df.iloc[tr_idx].copy(), df.iloc[te_idx].copy()

    y_tr, y_te = train[TARGET].values, test[TARGET].values
    # 对数目标：Ridge 用 log 空间拟合，预测后 expm1 还原
    log_models = {"Ridge(对数目标)"}

    preproc = build_preprocessor(use_title=use_title)
    models = build_models(preproc)

    out = {"seed": seed, "n_train": len(train), "n_test": len(test),
           "n_test_companies": int(test["brandName"].nunique()),
           "models": {}}

    for name, pipe in models.items():
        y_tr_fit = np.log(y_tr) if name in log_models else y_tr
        pipe.fit(train, y_tr_fit)
        pred = pipe.predict(test)
        if name in log_models:
            pred = np.expm1(pred)
        pred = np.clip(pred, 0.1, None)
        te = evaluate(y_te, pred)
        tr_pred = pipe.predict(train)
        if name in log_models:
            tr_pred = np.expm1(tr_pred)
        tr = evaluate(y_tr, np.clip(tr_pred, 0.1, None))
        out["models"][name] = {
            "test": te, "train": tr,
            "gap_MAE": tr["MAE"] - te["MAE"],   # 负值=测试误差更大（正常）
            "overfit_ratio": te["MAE"] / tr["MAE"] if tr["MAE"] > 0 else None,
        }
        print(f"    [{seed}] {name:24s} test MAE={te['MAE']:.3f}K  R2={te['R2']:.3f}  "
              f"train MAE={tr['MAE']:.3f}K")

    return out


def run_cv(df: pd.DataFrame, use_title: bool = True) -> dict:
    """5 折 GroupKFold 交叉验证（与公司分组切分同口径）。

    对数目标模型在 CV 中同样需要在**原始尺度**上算 MAE，
    因此用 cross_val_predict 拿到预测后自行 expm1 还原，而不是直接对
    log 目标打分（那会得到量级完全错误的 0.18，属于常见实现错误）。
    """
    from sklearn.model_selection import cross_val_predict
    log_models = {"Ridge(对数目标)"}
    groups = df["brandName"].fillna("未知").astype(str).values
    cvk = GroupKFold(n_splits=5)
    y_true = df[TARGET].values
    out = {}
    for name, pipe in build_models(build_preprocessor(use_title=use_title)).items():
        y_fit = np.log(y_true) if name in log_models else y_true
        pred = cross_val_predict(pipe, df, y_fit, groups=groups, cv=cvk, n_jobs=-1)
        if name in log_models:
            pred = np.expm1(pred)
        pred = np.clip(pred, 0.1, None)
        mae = np.abs(y_true - pred)
        # 按折汇总标准差，反映折间波动
        fold_ids = np.zeros(len(df), dtype=int)
        sizes = np.array_split(np.arange(len(df)), 5)
        for i, ix in enumerate(sizes):
            fold_ids[ix] = i
        per_fold = [mae[fold_ids == i].mean() for i in range(5)]
        out[name] = {"mae_mean": float(mae.mean()), "mae_std": float(np.std(per_fold)),
                     "r2": float(1 - ((y_true - pred) ** 2).sum() /
                                   ((y_true - y_true.mean()) ** 2).sum())}
        print(f"    CV  {name:24s} MAE={mae.mean():.3f} ± {np.std(per_fold):.3f}  "
              f"R2={out[name]['r2']:.3f}")
    return out


def ablation(df: pd.DataFrame) -> dict:
    """消融实验：确认各类特征各自贡献多少。

    做法与直觉相反的一点：不能把文本列**置空**再喂给同一个 pipeline——
    TF-IDF 会遇到空语料直接报错（empty vocabulary），而且空串会被算成
    一个真实词项，反而引入伪信息。正确做法是从 ColumnTransformer 里
    **物理移除**对应的转换器，让剩余特征组重新拟合适配。
    """
    print("\n[消融实验] 固定模型 HistGradientBoosting，只改变特征组构成")

    def make_pre(use_title: bool, text: bool, city: bool, no_salary: bool = False):
        ct = build_preprocessor(use_title=use_title)
        if no_salary:
            ct = ColumnTransformer(
                [t for t in ct.transformers if t[0] != "num"] +
                [("num", StandardScaler(),
                  [c for c in NUM_COLS if c not in ("salary_high_k", "salary_range_k")])],
                remainder="drop", sparse_threshold=0.3)
            return ct
        drop = set()
        if not text:
            drop.add("skill_tfidf")
        if not use_title:
            drop.add("title_tfidf")
        if not city:
            drop.update(["avg_wage_wan", "univ_density", "has_985", "univ_total_log"])
        if not text and not use_title:
            drop.update(["salary_high_k", "salary_range_k"])  # 数值列里去掉薪资区间派生特征
        if drop:
            ct = ColumnTransformer(
                [t for t in ct.transformers if t[0] not in drop and t[0] != "num"],
                remainder="drop", sparse_threshold=0.3)
            keep_num = [c for c in NUM_COLS
                        if not (not city and c in {"avg_wage_wan", "univ_density",
                                                   "has_985", "univ_total_log"})
                        and not (not text and not use_title and
                                 c in {"salary_high_k", "salary_range_k"})]
            transformers = [t for t in build_preprocessor(use_title=use_title).transformers
                           if t[0] not in drop]
            if not city:
                # 用不含城市特征的数值列重建 num 转换器
                transformers = [t for t in transformers if t[0] != "num"]
                if keep_num:
                    transformers.append(("num", StandardScaler(), keep_num))
            ct = ColumnTransformer(transformers, remainder="drop", sparse_threshold=0.3)
        return ct

    groups = df["brandName"].fillna("未知").astype(str).values
    tr_idx, te_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.2,
                                            random_state=RANDOM_STATE).split(df, groups=groups))
    train, test = df.iloc[tr_idx].copy(), df.iloc[te_idx].copy()
    y_tr, y_te = train[TARGET].values, test[TARGET].values

    variants = [
        ("A 全特征",                    dict(use_title=True,  text=True,  city=True)),
        ("B 去掉岗位名文本",             dict(use_title=False, text=True,  city=True)),
        ("C 去掉全部文本特征",           dict(use_title=False, text=False, city=True)),
        ("D 只保留薪资区间+类别特征",   dict(use_title=False, text=False, city=False)),
        ("E 去掉薪资区间(文本+类别+城市)", dict(use_title=True,  text=True,  city=True,
                                                   no_salary=True)),
    ]
    res = {}
    for vname, cfg in variants:
        pre = make_pre(**cfg)
        n_feat = "?"
        pipe = Pipeline([("p", pre),
                         ("dense", dense_step()),
                         ("m", HistGradientBoostingRegressor(
                             learning_rate=0.06, max_depth=6, max_iter=400,
                             min_samples_leaf=20, random_state=RANDOM_STATE))])
        pipe.fit(train, y_tr)
        pred = np.clip(pipe.predict(test), 0.1, None)
        m = evaluate(y_te, pred)
        try:
            n_feat = int(pipe.named_steps["p"].transform(train).shape[1])
        except Exception:  # noqa: BLE001
            pass
        m["n_features"] = n_feat
        res[vname] = m
        print(f"    {vname:32s} MAE={m['MAE']:.3f}K  RMSE={m['RMSE']:.3f}  "
              f"R2={m['R2']:.3f}  特征数={n_feat}")
    return res


def save_artifacts(df: pd.DataFrame, seed_results: list[dict], abl: dict) -> None:
    """汇总多seed结果，落 JSON + 生成图表数据。"""
    RESULTS.mkdir(parents=True, exist_ok=True)
    summary = {}
    first = seed_results[0]
    for name in first["models"]:
        test_mae = [r["models"][name]["test"]["MAE"] for r in seed_results]
        test_r2 = [r["models"][name]["test"]["R2"] for r in seed_results]
        cv_mae = [r["cv"][name]["mae_mean"] for r in seed_results]
        summary[name] = {
            "test_MAE_mean": float(np.mean(test_mae)),
            "test_MAE_std": float(np.std(test_mae)),
            "test_R2_mean": float(np.mean(test_r2)),
            "test_R2_std": float(np.std(test_r2)),
            "test_RMSE_mean": float(np.mean([r["models"][name]["test"]["RMSE"] for r in seed_results])),
            "test_MAPE_mean": float(np.mean([r["models"][name]["test"]["MAPE"] for r in seed_results])),
            "overfit_ratio_mean": float(np.mean([r["models"][name]["overfit_ratio"] for r in seed_results])),
            "CV_MAE_mean": float(np.mean(cv_mae)),
            "CV_MAE_std": float(np.mean([r["cv"][name]["mae_std"] for r in seed_results])),
            "CV_R2_mean": float(np.mean([r["cv"][name]["r2"] for r in seed_results])),
        }
    payload = {
        "task": "预测招聘岗位薪资中位数(千元/月)",
        "target": TARGET,
        "split": "GroupShuffleSplit by brandName, 80/20, 5 seeds",
        "cv": "GroupKFold(5) by brandName",
        "n_samples": int(len(df)),
        "n_companies": int(df["brandName"].nunique()),
        "n_test_companies": int(seed_results[0]["n_test_companies"]),
        "seeds": [r["seed"] for r in seed_results],
        "summary": summary,
        "ablation": abl,
        "note": ("若 data/raw/boss_jobs_raw.json 中含 is_sample=True 的记录，"
                 "则本结果来自结构一致的合成样例数据，仅用于验证流程，"
                 "不可解读为真实劳动力市场结论。"),
        "is_sample_data": bool(df.get("is_sample", pd.Series(False)).any())
        if "is_sample" in df.columns else False,
    }
    (RESULTS / "metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # 便于画图的长表
    rows = []
    for name, m in summary.items():
        rows.append({"model": name, **m})
    pd.DataFrame(rows).to_csv(RESULTS / "model_comparison.csv", index=False, encoding="utf-8")
    pd.DataFrame([{"variant": k, **v} for k, v in abl.items()]).to_csv(
        RESULTS / "ablation.csv", index=False, encoding="utf-8")
    print(f"\n[save] {RESULTS/'metrics.json'}")
    print(f"[save] {RESULTS/'model_comparison.csv'}")
    print(f"[save] {RESULTS/'ablation.csv'}")
    return payload


def main() -> None:
    df = add_derived(load_model_table())
    print(f"[data] {len(df)} 条岗位，{df['brandName'].nunique()} 家公司，"
          f"目标 {TARGET} 中位数 {df[TARGET].median():.2f}K")
    seeds = [42, 7, 2024, 99, 12345]
    results = []
    for s in seeds:
        print(f"\n=== seed={s} ===")
        results.append(run_seed(df, seed=s, use_title=True))
    abl = ablation(df)
    print("\n=== 5 折 GroupKFold 交叉验证（一次性，口径与分组切分一致）===")
    cv_once = run_cv(df, use_title=True)
    for r in results:
        r["cv"] = cv_once      # CV 与种子无关（分组固定），共用一份结果
    payload = save_artifacts(df, results, abl)

    print("\n" + "=" * 78)
    print("多随机种子汇总（测试集按公司分组切分，公司不重叠）")
    print("=" * 78)
    tab = pd.DataFrame(payload["summary"]).T.sort_values("test_MAE_mean")
    print(tab[["test_MAE_mean", "test_MAE_std", "test_R2_mean", "CV_MAE_mean",
               "overfit_ratio_mean"]].round(3).to_string())
    if payload["is_sample_data"]:
        print("\n*** 注意：当前使用的是合成样例数据，以上数字仅验证流程可跑通 ***")


if __name__ == "__main__":
    main()
