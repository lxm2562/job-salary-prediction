# 招聘岗位薪资预测（机器学习项目实战 · 实践一）

预测一条招聘公开岗位的**薪资中位数（千元/月）**。数据来自三个真实来源：
BOSS 直聘岗位搜索接口（主数据，自行编写程序采集）、国家统计局「国家数据」分省
城镇单位平均工资、教育部全国高等学校名单。模型按**公司分组**切分训练/测试集，
比较 6 个模型 + 1 个对照模型，并做消融、置换重要性与残差分析。

## 目录

```
src/crawl/boss_crawler.py     数据源1：BOSS 直聘岗位采集（需本人登录态 Cookie）
src/crawl/stats_crawler.py    数据源2：国家统计局分省工资（接口失败可手工补录）
src/crawl/moe_crawler.py      数据源3：教育部高校名单（解析公开列表页附件）
src/utils/make_sample_data.py 结构一致的合成样例数据（仅用于无 Cookie 时跑通流程）
src/preprocess/clean.py       清洗、薪资文本解析、三源按省份整合
src/model/features.py         特征工程（TF-IDF + One-Hot + 标准化，全部在 Pipeline 内）
src/model/train.py            分组切分、6 模型比较、5 折 GroupKFold、消融
src/model/visualize.py        报告配图
data/raw/                     原始采集产物（不上传含个人信息的原始数据）
data/processed/               建模宽表
results/                      指标 JSON/CSV 与图表
```

## 运行

```bash
pip install -r requirements.txt

# 方式 A：真实数据
export BOSS_COOKIE='浏览器登录后从 DevTools 复制的 Cookie'
python -m src.crawl.boss_crawler --keywords 数据分析 机器学习 算法工程师 --cities 南宁 深圳 杭州 --pages 5
python -m src.crawl.stats_crawler          # 失败时按提示填写 data/raw/stats_wage_manual.csv
python -m src.crawl.moe_crawler

# 方式 B：没有 Cookie 时先跑通全流程（合成样例，结果不可当作市场结论）
python -m src.utils.make_sample_data --n 3000

python -m src.preprocess.clean
python -m src.model.train
python -m src.model.visualize
```

## 当前结果与诚实说明

`results/` 中的现有结果**全部来自 `make_sample_data` 生成的合成样例数据**
（`src/utils/make_sample_data.py`），其字段结构与取值分布参照公开招聘列表设定，
但不是真实岗位。它只证明「采集→清洗→特征→建模→评估」链路可跑通。

主要原因：BOSS 直聘接口需要登录态 Cookie，本环境无法登录，也没有真实 Cookie。
换真实数据时，把 `data/raw/boss_jobs_raw.json` 替换为真实采集产物后重跑三步即可，
代码无需改动；模型指标预计会明显低于样例上的数值。

样例数据上的关键结论（仅供流程验证）：

| 模型 | 测试 MAE(千元/月) | 测试 R² | 5 折 CV MAE |
|---|---|---|---|
| RandomForest | 0.23 | 0.993 | 0.24 |
| RandomForest-无薪资区间（对照） | 4.18 | 0.604 | 4.09 |
| Ridge(对数目标) | 2.80 | 0.209 | 2.74 |
| Baseline-岗位大类中位数 | 7.82 | -0.05 | 7.82 |

RandomForest 的低误差几乎全部来自输入的**薪资区间上下界**（招聘方已经给出的定价），
对照模型去掉它之后 MAE 回到 4.18K。真实场景下这条信息同样可用，但报告里必须
把它与「模型从岗位要求中学到的东西」分开陈述。

## 合规

- 只采集公开招聘字段，不采集简历、聊天记录、HR 联系方式等个人信息。
- 默认 3–6 秒随机限速；采集前请确认目标站点 robots.txt 与用户协议。
- 原始数据不上传仓库，报告中只出现统计量。
