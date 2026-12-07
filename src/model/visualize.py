# -*- coding: utf-8 -*-
"""
结果可视化：把 results/metrics.json 与一次固定的预测结果画成报告配图

输出 results/figures/*.png（中文字体 WenQuanYi Micro Hei）
  1. model_comparison.png   各模型测试集 MAE / R² 对比（含误差棒）
  2. overfit_diagnosis.png  训练-测试 MAE 差距，诊断过拟合
  3. ablation.png           消融实验：特征组贡献
  4. residual_analysis.png  最优模型的预测-真实散点 + 残差分布 + 按岗位大类残差
  5. salary_eda.png         目标变量分布与关键分组差异（数据探索）
  6. feature_importance.png 线性模型系数 + 树模型特征重要性
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.model.features import add_derived, build_preprocessor, dense_step, load_model_table  # noqa: E402
from src.model.train import TARGET, build_models, evaluate  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS = PROJECT_ROOT / "results"
FIG = RESULTS / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["WenQuanYi Micro Hei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130
plt.rcParams["savefig.bbox"] = "tight"
PALETTE = ["#2E5B8A", "#D97A3A", "#5B9279", "#B0413E", "#8A6D3B", "#6C5B8F"]


def fig_model_comparison(metrics: dict) -> None:
    df = pd.DataFrame(metrics["summary"]).T.sort_values("test_MAE_mean")
    names = list(df.index)
    mae = df["test_MAE_mean"].values
    err = df["test_MAE_std"].values
    r2 = df["test_R2_mean"].values

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    colors = [PALETTE[3] if "Baseline" in n else PALETTE[0] for n in names]
    ax = axes[0]
    y = np.arange(len(names))
    ax.barh(y, mae, xerr=err, color=colors, capsize=3, alpha=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("测试集 MAE（千元/月，越低越好）")
    ax.set_title("(a) 各模型预测误差对比\n（5 个随机种子均值，误差棒为标准差）", fontsize=10)
    ax.set_xlim(0, max(mae + err) * 1.30)
    ax.grid(axis="x", alpha=0.3)
    for i, v in enumerate(mae):
        ax.text(v + err[i] + 0.10, i, f"{v:.2f}", va="center", fontsize=8.5)

    ax = axes[1]
    r2err = df["test_R2_std"].values if "test_R2_std" in df.columns else np.zeros(len(df))
    ax.barh(y, r2, xerr=r2err, color=colors, capsize=3, alpha=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("测试集 R²（越高越好）")
    ax.set_title("(b) 各模型解释力对比", fontsize=10)
    ax.set_xlim(min(-0.10, r2.min() * 1.15), max(0.12, r2.max() * 1.15))
    ax.axvline(0, color="k", lw=0.8)
    ax.grid(axis="x", alpha=0.3)
    for i, v in enumerate(r2):
        ax.text(v + (0.012 if v >= 0 else -0.012), i, f"{v:.3f}",
                va="center", ha="left" if v >= 0 else "right", fontsize=8.5)
    note = ("样例数据（合成），仅用于验证流程" if metrics.get("is_sample_data")
            else "真实采集数据")
    fig.text(0.5, -0.06,
             f"数据：{note}；n={metrics['n_samples']} 条岗位，{metrics['n_companies']} 家公司；"
             f"RandomForest-无薪资区间为同配置但不输入薪资上下界的对照模型",
             ha="center", fontsize=9, color="#555555")
    fig.suptitle("按公司分组的 80/20 测试集上的模型比较（测试集公司未出现在训练集中）",
                 fontsize=11, y=1.04)
    fig.savefig(FIG / "model_comparison.png", bbox_inches="tight")
    plt.close(fig)
    print("[fig] model_comparison.png")


def fig_overfit(metrics: dict) -> None:
    df = pd.DataFrame(metrics["summary"]).T.sort_values("overfit_ratio_mean")
    names = list(df.index)
    ratio = df["overfit_ratio_mean"].values
    tr = df["test_MAE_mean"].values / ratio  # 反推训练 MAE 用于展示
    te = df["test_MAE_mean"].values

    fig, ax = plt.subplots(figsize=(10, 4.4))
    x = np.arange(len(names))
    w = 0.36
    ax.bar(x - w/2, tr, w, label="训练集 MAE", color=PALETTE[4], alpha=0.85)
    ax.bar(x + w/2, te, w, label="测试集 MAE", color=PALETTE[0], alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=18, ha="right", fontsize=9)
    ax.set_ylabel("MAE（千元/月）")
    ax.set_title("训练-测试误差差距：线性模型几乎不过拟合，树模型差距明显\n"
                 "（测试集 MAE / 训练集 MAE 标注于柱顶，越接近 1 越稳）", fontsize=10.5)
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.3)
    for i, r in enumerate(ratio):
        ax.text(i, max(tr[i], te[i]) + 0.18, f"{r:.2f}×", ha="center", fontsize=9,
                color=PALETTE[3] if r > 1.5 else PALETTE[2])
    fig.savefig(FIG / "overfit_diagnosis.png")
    plt.close(fig)
    print("[fig] overfit_diagnosis.png")


def fig_ablation(metrics: dict) -> None:
    abl = pd.DataFrame(metrics["ablation"]).T
    order = list(abl.index)
    mae = abl["MAE"].values
    base = mae[0]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    ax = axes[0]
    cols = [PALETTE[2] if i == 0 else (PALETTE[3] if v > base else PALETTE[0])
            for i, v in enumerate(mae)]
    ax.bar(range(len(order)), mae, color=cols, alpha=0.9)
    ax.axhline(base, color=PALETTE[3], ls="--", lw=1, alpha=0.7)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([o.split(" ")[0] for o in order], fontsize=10)
    ax.set_ylabel("测试集 MAE（千元/月）")
    ax.set_title("(a) 逐组剔除特征后的误差变化\n（虚线=全特征基准）", fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    for i, v in enumerate(mae):
        ax.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=8.5)

    ax = axes[1]
    delta = (mae - base)
    labels = [o.split(" ", 1)[1] if " " in o else o for o in order][1:]
    d = delta[1:]
    ax.barh(range(len(d)), d,
            color=[PALETTE[3] if v > 0 else PALETTE[2] for v in d], alpha=0.9)
    ax.set_yticks(range(len(d)))
    ax.set_yticklabels(labels, fontsize=8.8)
    ax.invert_yaxis()
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("相对全特征的 MAE 增量（正值=该特征组有用）")
    ax.set_title("(b) 各特征组的边际贡献", fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    for i, v in enumerate(d):
        ax.text(v + (0.004 if v >= 0 else -0.004), i, f"{v:+.3f}",
                va="center", ha="left" if v >= 0 else "right", fontsize=8.5)
    fig.suptitle("消融实验（固定 HistGradientBoosting，公司分组切分）", fontsize=11, y=1.02)
    fig.savefig(FIG / "ablation.png")
    plt.close(fig)
    print("[fig] ablation.png")


def _fit_best(df: pd.DataFrame):
    """复现 seed=42 的切分，训练全部模型，返回 (test, y_te, preds, pipes)。"""
    groups = df["brandName"].fillna("未知").astype(str).values
    tr_idx, te_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.2,
                                            random_state=42).split(df, groups=groups))
    train, test = df.iloc[tr_idx].copy(), df.iloc[te_idx].copy()
    y_tr, y_te = train[TARGET].values, test[TARGET].values
    preds, pipes = {}, {}
    for name, pipe in build_models(build_preprocessor(use_title=True)).items():
        yfit = np.log(y_tr) if name == "Ridge(对数目标)" else y_tr
        pipe.fit(train, yfit)
        p = pipe.predict(test)
        if name == "Ridge(对数目标)":
            p = np.expm1(p)
        preds[name] = np.clip(p, 0.1, None)
        pipes[name] = pipe
    return test, y_te, preds, pipes


def fig_residuals(df: pd.DataFrame) -> None:
    test, y_te, preds, _ = _fit_best(df)
    best = "RandomForest"
    pred = preds[best]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    ax = axes[0]
    hb = ax.hexbin(pred, y_te, gridsize=28, cmap="viridis", mincnt=1)
    lim = [0, max(y_te.max(), pred.max()) * 1.05]
    ax.plot(lim, lim, "--", color=PALETTE[3], lw=1.4, label="理想预测 y=ŷ")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("预测薪资中位数（千元/月）")
    ax.set_ylabel("真实薪资中位数（千元/月）")
    ax.set_title(f"(a) {best}：预测 vs 真实\n颜色=样本密度", fontsize=9.5)
    ax.legend(frameon=False, fontsize=8.5)
    fig.colorbar(hb, ax=ax, fraction=0.046, pad=0.03)

    ax = axes[1]
    res = pred - y_te
    ax.hist(res, bins=45, color=PALETTE[0], alpha=0.85, edgecolor="none")
    ax.axvline(0, color=PALETTE[3], ls="--", lw=1.3)
    ax.axvline(res.mean(), color=PALETTE[2], lw=1.3, label=f"均值={res.mean():+.2f}K")
    ax.set_xlabel("残差（预测 − 真实，千元/月）")
    ax.set_ylabel("岗位数")
    ax.set_title(f"(b) 残差分布\nMAE={evaluate(y_te, pred)['MAE']:.2f}K，"
                 f"中位数绝对误差={np.median(np.abs(res)):.2f}K", fontsize=9.5)
    ax.legend(frameon=False, fontsize=8.5)

    ax = axes[2]
    tmp = pd.DataFrame({"fam": test["job_family"].values, "res": res, "y": y_te})
    g = tmp.groupby("fam").agg(mae=("res", lambda s: np.mean(np.abs(s))),
                               bias=("res", "mean"),
                               n=("res", "size")).sort_values("mae")
    yy = np.arange(len(g))
    ax.barh(yy, g["mae"], color=PALETTE[4], alpha=0.8, label="MAE")
    ax.scatter(g["bias"], yy, color=PALETTE[3], s=42, zorder=3, label="平均偏差")
    ax.set_yticks(yy); ax.set_yticklabels(g.index, fontsize=8.6)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("千元/月")
    ax.set_title("(c) 按岗位大类的误差与系统性偏差\n"
                 "（偏差>0 表示该类被高估）", fontsize=9.5)
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(axis="x", alpha=0.3)
    fig.suptitle("最优模型的误差结构分析（测试集，公司未出现在训练集）", fontsize=11, y=1.02)
    fig.savefig(FIG / "residual_analysis.png")
    plt.close(fig)
    print("[fig] residual_analysis.png")
    return g


def fig_eda(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.2))
    y = df[TARGET]

    ax = axes[0, 0]
    ax.hist(y, bins=48, color=PALETTE[0], alpha=0.85, edgecolor="none")
    ax.axvline(y.median(), color=PALETTE[3], ls="--", lw=1.4,
               label=f"中位数={y.median():.1f}K")
    ax.axvline(y.mean(), color=PALETTE[2], ls="-.", lw=1.4, label=f"均值={y.mean():.1f}K")
    ax.set_xlabel("薪资中位数（千元/月）"); ax.set_ylabel("岗位数")
    ax.set_title("(a) 目标变量分布（右偏）", fontsize=10)
    ax.legend(frameon=False, fontsize=8.5)

    ax = axes[0, 1]
    ax.hist(np.log(y), bins=48, color=PALETTE[2], alpha=0.85, edgecolor="none")
    ax.set_xlabel("ln(薪资中位数)"); ax.set_ylabel("岗位数")
    ax.set_title("(b) 对数变换后近似正态\n（这是 Ridge 用对数目标的原因）", fontsize=10)

    ax = axes[0, 2]
    g = df.groupby("job_family")[TARGET].median().sort_values()
    ax.barh(range(len(g)), g.values, color=PALETTE[4], alpha=0.85)
    ax.set_yticks(range(len(g))); ax.set_yticklabels(g.index, fontsize=8.6)
    ax.set_xlabel("薪资中位数（千元/月）")
    ax.set_title("(c) 岗位大类的薪资差异", fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    for i, v in enumerate(g.values):
        ax.text(v + 0.2, i, f"{v:.1f}", va="center", fontsize=8.4)

    ax = axes[1, 0]
    order = ["在校/应届", "1年以内", "1-3年", "3-5年", "5-10年", "10年以上"]
    g = df[df.jobExperience.isin(order)].groupby("jobExperience")[TARGET].median().reindex(order)
    ax.plot(range(len(g)), g.values, "o-", color=PALETTE[0], lw=2)
    ax.set_xticks(range(len(g))); ax.set_xticklabels(order, rotation=25, ha="right", fontsize=8.6)
    ax.set_ylabel("薪资中位数（千元/月）")
    ax.set_title("(d) 经验要求的薪资曲线", fontsize=10)
    ax.grid(alpha=0.3)

    ax = axes[1, 1]
    g = df.groupby("city")[TARGET].agg(["median", "count"]).sort_values("median")
    ax.barh(range(len(g)), g["median"], color=PALETTE[1], alpha=0.85)
    ax.set_yticks(range(len(g))); ax.set_yticklabels(g.index, fontsize=8.6)
    ax.set_xlabel("薪资中位数（千元/月）")
    ax.set_title("(e) 城市间的薪资差异\n（柱旁为样本量）", fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    for i, (v, n) in enumerate(zip(g["median"], g["count"])):
        ax.text(v + 0.2, i, f"{v:.1f} (n={n})", va="center", fontsize=8.2)

    ax = axes[1, 2]
    miss = df["salary_missing"].map({True: "薪资缺失/面议", False: "薪资可解析"})
    g = df.groupby(miss)[TARGET].median()
    ax.bar(range(len(g)), g.values, color=[PALETTE[3], PALETTE[2]], alpha=0.85, width=0.55)
    ax.set_xticks(range(len(g))); ax.set_xticklabels(g.index, fontsize=9)
    ax.set_ylabel("薪资中位数（千元/月）")
    ax.set_title(f"(f) 薪资缺失并非随机\n缺失率 {df['salary_missing'].mean():.1%}，"
                 "需保留缺失标志位而非直接删除", fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    for i, v in enumerate(g.values):
        ax.text(i, v + 0.3, f"{v:.1f}", ha="center", fontsize=9)

    fig.suptitle("数据探索：目标变量分布与关键分组差异", fontsize=12, y=1.005)
    fig.tight_layout()
    fig.savefig(FIG / "salary_eda.png")
    plt.close(fig)
    print("[fig] salary_eda.png")


def fig_feature_importance(df: pd.DataFrame) -> None:
    """左：线性模型系数（可解释）；右：树模型特征重要性（预测力视角）。"""
    from scipy.sparse import issparse
    # 线性：在全体数据上拟合一次 Ridge，仅用于观察系数方向（不参与任何评估）
    pre = build_preprocessor(use_title=True)
    y_all = np.log(df[TARGET].values)
    X = pre.fit_transform(df)
    names = np.array([n for n in pre.get_feature_names_out()
                      if not n.startswith("num__salary_")])   # 剔除薪资区间派生列，否则系数被其主导
    from sklearn.linear_model import Ridge
    lin = Ridge(alpha=1.0).fit(X, y_all)
    coef = pd.Series(np.asarray(lin.coef_).ravel(),
                     index=pre.get_feature_names_out()).reindex(names)
    top = pd.concat([coef.nlargest(12), coef.nsmallest(8)]) if False else None
    top = pd.concat([coef.nlargest(12), coef.nsmallest(8)]).sort_values()

    # 树：用置换重要性太慢，这里用训练好的 HGB 的 gain 近似不可得（ColumnTransformer
    # 混合稀疏），改用「单变量剔除」在测试集上估 MAE 增量 —— 更诚实但也有成本，
    # 故只对 top 线性特征对应的组做粗粒度展示：改报「特征组级」的剔除影响。
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.4))

    ax = axes[0]
    cols = [PALETTE[2] if v > 0 else PALETTE[3] for v in top.values]
    ax.barh(range(len(top)), top.values, color=cols, alpha=0.88)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels([t.replace("cat__", "").replace("skill_tfidf__", "技能:")
                        .replace("title_tfidf__", "岗位名:").replace("num__", "数值:")
                        for t in top.index], fontsize=8.4)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("Ridge 系数（对数薪资，标准化后）")
    ax.set_title("(a) 线性模型的特征系数 Top20\n"
                 "正=推高薪资，负=压低薪资", fontsize=10)
    ax.grid(axis="x", alpha=0.3)

    # 右图：各特征组在测试集上的「组内单变量置换」重要性（对 best 模型）
    ax = axes[1]
    test, y_te, preds, pipes = _fit_best(df)
    best_name = "RandomForest"
    pipe = pipes[best_name]
    base_mae = evaluate(y_te, preds[best_name])["MAE"]
    Xte = pipe.named_steps["p"].transform(test)
    if hasattr(Xte, "toarray"):
        Xte = Xte.toarray()      # 置换需要按列改写，稀疏矩阵先稠密化（测试集约 600 行，代价可忽略）
    rng = np.random.default_rng(0)
    # 按特征来源分组
    prefixes = [("技能 TF-IDF", "skill_tfidf__"), ("岗位名 ngram", "title_tfidf__"),
                ("类别 One-Hot", "cat__"), ("数值特征(含薪资区间)", "num__")]
    all_names = pipe.named_steps["p"].get_feature_names_out()
    imp = []
    for label, pref in prefixes:
        cols_idx = [i for i, n in enumerate(all_names) if n.startswith(pref)]
        if not cols_idx:
            continue
        Xp = Xte.copy()
        perm = rng.permutation(Xp.shape[0])
        for c in cols_idx:
            Xp[:, c] = Xp[perm, c]
        p = pipe.named_steps["m"].predict(Xp)
        m = evaluate(y_te, np.clip(p, 0.1, None))["MAE"]
        imp.append((label, m - base_mae, len(cols_idx)))
    imp = pd.DataFrame(imp, columns=["组", "MAE增量", "特征数"]).sort_values("MAE增量")
    ax.barh(range(len(imp)), imp["MAE增量"].values,
            color=[PALETTE[3] if v > 0 else PALETTE[4] for v in imp["MAE增量"]], alpha=0.88)
    ax.set_yticks(range(len(imp)))
    ax.set_yticklabels([f"{r.组}（{r.特征数} 维）" for r in imp.itertuples()], fontsize=9)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("该组特征被置换后测试集 MAE 的增量（千元/月）")
    ax.set_title("(b) 特征组置换重要性\n（值越大说明模型越依赖这组信息）", fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    for i, v in enumerate(imp["MAE增量"].values):
        ax.text(v + (0.004 if v >= 0 else -0.004), i, f"{v:+.3f}",
                va="center", ha="left" if v >= 0 else "right", fontsize=8.8)

    fig.suptitle("模型可解释性：系数的方向 vs 特征组的实际贡献", fontsize=12, y=1.005)
    fig.tight_layout()
    fig.savefig(FIG / "feature_importance.png")
    plt.close(fig)
    print("[fig] feature_importance.png")
    return imp


def main() -> None:
    metrics = json.loads((RESULTS / "metrics.json").read_text(encoding="utf-8"))
    df = add_derived(load_model_table())
    fig_model_comparison(metrics)
    fig_overfit(metrics)
    fig_ablation(metrics)
    fig_eda(df)
    g = fig_residuals(df)
    imp = fig_feature_importance(df)
    g.to_csv(RESULTS / "residual_by_family.csv", encoding="utf-8")
    imp.to_csv(RESULTS / "permutation_importance.csv", index=False, encoding="utf-8")
    print("\n[按岗位大类残差]")
    print(g.round(3).to_string())
    print("\n[特征组置换重要性]")
    print(imp.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
