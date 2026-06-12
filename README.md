# 外卖骑手派单优化：动作分类与配送耗时预测系统

这个项目把外卖即时配送中的派单效率问题拆解为两个可落地的机器学习任务：

- **下一步动作预测**：判断骑手下一步更可能执行取餐还是送达。
- **配送耗时预测**：估计当前任务的 `expected_use_time`，辅助派单策略评估。

公开版仓库用于招聘展示，包含脱敏 demo、项目说明和部署配置，不包含原始轨迹数据、订单数据或私有模型文件。

## Demo 亮点

- 基于骑手位置、源点/目标点、路网距离、天气、紧急度、时段、负载等特征做派单场景评分。
- 输出下一步动作、耗时估计、SLA 风险、派单建议和影响因素解释。
- 使用合成样例数据演示业务逻辑，避免泄露真实订单或轨迹信息。

## 原项目结果

| Task | Method | Validation Result |
| --- | --- | --- |
| 动作分类 | CatBoostClassifier + 地理/距离/天气/ID 类特征 | Holdout F1: 0.9957 |
| 耗时预测 | CatBoostRegressor + log target + outlier handling | Holdout MAE: 174.9 sec |
| Baseline | Ridge / RandomForest / basic feature pipeline | 用于验证特征工程收益 |

## 业务价值

这个项目面向调度系统中的三个决策问题：

- **减少空驶**：识别距离和路径效率较优的候选订单。
- **控制超时风险**：用 SLA buffer 和预测耗时估计派单后风险。
- **辅助动态派单**：将模型输出转化为风险等级和可解释建议。

## 项目结构

```text
.
├── app.py                              # Streamlit demo
├── data/
│   └── synthetic_dispatch_samples.csv  # 脱敏/合成候选订单样例
├── docs/
│   ├── case_study.md                   # 项目案例说明
│   └── deployment.md                   # GitHub + Streamlit 部署步骤
├── src/
│   └── dispatch_model.py               # 公开 demo 的评分逻辑
├── requirements.txt
└── README.md
```

## 本地运行

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 隐私与公开策略

原始课程数据包含骑手、订单、商户、AOI 等 ID-like 字段，以及轨迹坐标和时序信息。公开仓库不上传：

- `dataframe_train.csv`
- `dataframe_test.csv`
- 原始 submission 文件
- 私有训练日志和模型 artifact
- 任何可反推真实订单/骑手/商户的数据

如果需要展示建模能力，可以在 README 中描述训练流程和指标，或者另建 notebook 使用合成数据复现同类 pipeline。
