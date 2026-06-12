# Case Study: Delivery Dispatch Optimization

## 1. Problem

外卖平台的派单系统需要在短时间内判断：

- 当前骑手是否适合新增订单；
- 下一步更可能执行取餐还是送达；
- 当前任务预计需要多久；
- 新订单是否会带来超时或空驶风险。

项目将这个业务问题拆成两个模型任务：

- **Classification**: predict whether the next action is `DELIVERY`.
- **Regression**: predict `expected_use_time` in seconds.

## 2. Data And Features

原始训练数据约 509K 行，字段包含：

- Courier context: `courier_id`, `level`, `speed`, `max_load`
- Order context: `source_type`, `tracking_id`, `shop_id`, `aoi_id`
- Geo context: source / target longitude and latitude, grid distance
- Operation context: weather grade, hour, date, urgency

核心特征工程：

- source-to-target Haversine distance
- courier-to-source / courier-to-target distance
- grid distance vs straight-line distance ratio
- weather and peak-hour context
- high-cardinality ID-like categorical features

## 3. Modeling

Baseline:

- Logistic / Ridge style pipeline for interpretable baseline
- RandomForest for initial feature importance check

Main model:

- CatBoostClassifier for next-action prediction
- CatBoostRegressor for expected-use-time prediction
- Categorical handling for rider, shop, AOI, weather, source event and date fields
- Regression target cleanup and log-scale training for long-tail time distribution

## 4. Results

| Task | Metric | Result |
| --- | --- | --- |
| Next action classification | F1 | 0.9957 |
| Expected time regression | MAE | 174.9 sec |

The strongest drivers were distance-related features, source event type, urgency buffer, and stable context IDs such as rider/shop/AOI.

## 5. Product Interpretation

The model output can be translated into dispatch operations:

- **Low risk**: assign when the order reduces empty travel and preserves SLA slack.
- **Medium risk**: assign only if rider route and target area are already aligned.
- **High risk**: avoid adding the task unless no closer rider is available.

This turns raw model predictions into an operational recommendation that product managers and dispatch operators can evaluate.

## 6. Public Demo Scope

The Streamlit demo in this repository is a recruiter-facing product case. It uses synthetic sample orders and a transparent scoring simulator calibrated to the project findings. It does not expose original data, private IDs, coordinates, or trained artifacts.
