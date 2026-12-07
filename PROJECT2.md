# 实践二：质量检查、多源整合、EDA 与候选数据集

沿用实践一的题目（预测招聘岗位薪资中位数，千元/月）与已采集的三源数据。

## 新增内容

```
src/preprocess/quality_check.py   原始数据盘点 + 质量检查规则与结果
src/preprocess/integrate.py       三源按省份匹配整合 + 匹配核查 + 样本溯源
src/eda/analyze.py                探索性数据分析（7 个问题 + 配图）
src/datasets/build_candidates.py  构建 6 套候选数据集 + 比较表
src/datasets/split.py             按公司分组切分，产出划分记录与字段说明
src/datasets/make_report_data.py  汇总报告所需的全部数字
data/processed/evaluation_set.csv     留出集（公司完全未见过）
data/processed/dataset_registry.json  候选数据集比较表
data/processed/splits/D*/             各候选数据集的划分记录
data/processed/field_spec.csv          入选数据集字段说明
data/processed/split_record.csv        入选数据集划分记录
results/figures2/                      实践二配图
```

## 运行

```bash
pip install -r requirements.txt

# 已有 data/raw 三源文件时，直接从第 1 步开始
python -m src.preprocess.quality_check     # 1 盘点 + 质量检查
python -m src.preprocess.clean             # 2 清洗（同实践一）
python -m src.preprocess.integrate         # 3 多源整合与核查
python -m src.eda.analyze                  # 4 探索性分析
python -m src.datasets.build_candidates    # 5+6 候选数据集与选定
python -m src.datasets.split               # 7 划分与记录

# 或一键
python -m src.datasets.make_report_data
```

## 说明

`data/raw/boss_jobs_raw.json` 目前是 `make_sample_data` 生成的**合成样例**
（结构、取值范围参照公开招聘列表设定，非真实岗位）。替换为真实采集产物后，
上述代码无需改动即可重跑，但报告中的数值需同步更新。

## 隐私

`data/raw/` 含招聘方联系人姓名与手机号，**不上传仓库**；
仓库只保留 `data/processed/` 中的脱敏建模宽表与汇总统计。
