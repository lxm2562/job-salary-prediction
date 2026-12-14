# 招聘岗位薪资预测（机器学习项目实战）

预测一条招聘公开岗位的**薪资中位数 / 月薪（千元/月）**。数据来自三个真实来源：BOSS 直聘岗位搜索接口（主数据，自行编写程序采集）、国家统计局「国家数据」分省城镇单位平均工资、教育部全国高等学校名单。项目按「采集 → 清洗 → 特征 → 建模 → 评估 → 改进」分阶段推进，本仓库汇总**实践一、二、三**的全部代码与结果。

> **阅读提示（口径必读）**
> 各阶段的实验结论**基于不同的数据与切分口径**，不可跨阶段直接比较：
>
> | 阶段 | 数据口径 | 切分方式 | 定位 |
> |---|---|---|---|
> | 实践一 | 合成样例（`make_sample_data`） | 公司分组切分 + 5 折 GroupKFold | 打通链路、6 模型初筛 |
> | 实践二 | 实践一清洗口径 | 同上 | 数据集报告、特征与残差分析 |
> | **实践三（最新）** | **模拟数据 1200 条** | **8:2 随机切分，seed=42** | **多模型比较、调参、改进与稳定性检验** |
>
> 最终以**实践三**的结论为准；实践一/二的结果保留作过程留痕，其合成数据上的高指标不代表真实市场表现。

## 目录结构

```
job-salary-prediction/
├── src/
│   ├── crawl/                      # 实践一：三源采集
│   │   ├── boss_crawler.py         #   数据源1：BOSS 直聘（需本人登录态 Cookie）
│   │   ├── stats_crawler.py        #   数据源2：国家统计局分省工资
│   │   └── moe_crawler.py          #   数据源3：教育部高校名单
│   ├── utils/
│   │   ├── make_sample_data.py     # 实践一：结构一致的合成样例（无 Cookie 时跑通流程）
│   │   └── make_data.py            # 实践三：模拟数据生成（放入真实数据后不调用）
│   ├── preprocess/clean.py         # 清洗、薪资文本解析、三源按省份整合
│   ├── model/
│   │   ├── features.py             # 特征工程（TF-IDF + One-Hot + 标准化，均在 Pipeline 内）
│   │   ├── train.py                # 实践一：分组切分、6 模型比较、5 折 GroupKFold、消融
│   │   └── visualize.py            # 报告配图
│   ├── project3_modeling.py        # 【实践三】主流程（步骤 1-9）
│   └── gen_report.py               # 【实践三】生成单文件 HTML 建模实验报告
├── data/
│   ├── raw/                        # 原始采集产物（含个人信息，不上传仓库）
│   └── processed/
│       └── job_salary_clean.csv    # 建模宽表 / 实践三输入
├── models/
│   └── final_model.pkl             # 【实践三】入选模型（含权重与特征列表）
├── results/                        # 实践一/二：指标 JSON/CSV 与图表
├── results2/                       # 实践二：数据集报告产物
├── results/
│   ├── metrics3.json               # 【实践三】全部实验指标（机器可读）
│   └── figures3/                   # 【实践三】5 张图 + 5 张对照表 CSV
├── 项目实践二_数据集报告.html
├── 招聘岗位薪资预测_实践三建模实验报告.html
├── PROJECT2.md
├── requirements.txt
└── README.md
```

## 运行

```bash
pip install -r requirements.txt

# ===== 实践一 / 二：三源采集 =====
export BOSS_COOKIE='浏览器登录后从 DevTools 复制的 Cookie'
python -m src.crawl.boss_crawler --keywords 数据分析 机器学习 算法工程师 --cities 南宁 深圳 杭州 --pages 5
python -m src.crawl.stats_crawler          # 失败时按提示填写 data/raw/stats_wage_manual.csv
python -m src.crawl.moe_crawler

# 没有 Cookie 时先跑通全流程（合成样例，结果不可当作市场结论）
python -m src.utils.make_sample_data --n 3000

python -m src.preprocess.clean
python -m src.model.train
python -m src.model.visualize

# ===== 实践三：建模、比较与改进 =====
python src/project3_modeling.py            # 全流程，约 3-8 分钟
python src/gen_report.py                   # 生成 HTML 报告
```

## 替换为真实数据

把实践二产出的清洗数据命名为 `job_salary_clean.csv` 放到 `data/processed/`，需包含以下字段：

- 数值：`经验要求_年`（及可选的 `技能数量`、`是否管理岗`）
- 类别：`职位名称`、`城市`、`学历要求`、`行业`、`公司规模`
- 目标：`月薪_元`

两个脚本都会检测该文件：存在即跳过模拟/合成数据生成，所有结论自动重算，代码无需改动。

## 实践三实验结论摘要（模拟数据口径）

| 项目 | 结果 |
|---|---|
| 训练 / 测试 | 960 / 240（8:2，seed=42） |
| 最佳模型 | 线性回归 |
| 测试集 MAE | 约 1150 元 |
| 测试集 R²（原始空间） | 约 0.773 |
| 改进是否保留 | **否**（混合方案未优于单一模型，已回退并记录） |

过程指标、参数调整记录、数据方案对照与稳定性检验结果见 `results/metrics3.json`、`results/figures3/`，以及 HTML 实验报告。

### 实践一阶段的对照实验（合成样例，仅供流程验证）

| 模型 | 测试 MAE(千元/月) | 测试 R² | 5 折 CV MAE |
|---|---|---|---|
| RandomForest | 0.23 | 0.993 | 0.24 |
| RandomForest-无薪资区间（对照） | 4.18 | 0.604 | 4.09 |
| Ridge（对数目标） | 2.80 | 0.209 | 2.74 |
| Baseline-岗位大类中位数 | 7.82 | -0.05 | 7.82 |

RandomForest 的低误差几乎全部来自输入的**薪资区间上下界**（招聘方已给出的定价）；对照模型去掉它之后 MAE 回到 4.18K。真实场景下这条信息同样可用，但报告中必须把它与「模型从岗位要求中学到的东西」分开陈述。

## 诚实说明

- 实践一/二的现有结果全部来自 `make_sample_data` 生成的合成样例，字段结构与取值分布参照公开招聘列表设定，但**不是真实岗位**，只证明链路可跑通。
- 实践三的 1200 条数据同为模拟生成（`src/utils/make_data.py`），用于完成建模、比较与改进的方法学训练，**不可作为薪资市场结论**。
- 主要原因：BOSS 直聘接口需要登录态 Cookie，本环境无法登录，也没有真实 Cookie。换真实数据时把 `data/raw/boss_jobs_raw.json` 替换为真实采集产物后重跑即可，模型指标预计会明显低于样例上的数值。

## 合规

- 只采集公开招聘字段，不采集简历、聊天记录、HR 联系方式等个人信息。
- 默认 3–6 秒随机限速；采集前请确认目标站点 robots.txt 与用户协议。
- 原始数据不上传仓库，报告中只出现统计量。

## 仓库

https://github.com/lxm2562/job-salary-prediction
