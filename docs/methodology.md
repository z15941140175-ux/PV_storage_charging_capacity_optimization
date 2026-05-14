# 方法说明

第一阶段 baseline 目标是可运行、可解释，暂不引入数字孪生、强化学习或复杂深度学习。

## 1. 订单数据清洗

读取历史订单后，统一中文和英文表头，得到标准字段：

- `order_id`
- `station_id`
- `charger_id`
- `start_time`
- `end_time`
- `energy_kwh`

随后计算：

`duration_h = end_time - start_time`

`avg_power_kw = energy_kwh / duration_h`

异常订单会被剔除，并输出 `clean_orders.csv`。

## 2. 15 分钟负荷曲线重构

对每条订单假设充电期间平均功率恒定，将订单电量按时间重叠比例分摊到 15 分钟时间格。

输出 `load_15min.csv`，字段包括：

- `timestamp`
- `load_kw`
- `order_count`
- `energy_kwh`

## 3. 当前容量适配性诊断

基于重构负荷和现有站点配置，计算：

- 峰值负荷
- 平均负荷
- 负荷率
- 峰值负荷率
- 充电桩利用率
- 超变压器容量风险
- 容量风险指数

输出 `current_capacity_diagnosis.csv`。

## 4. 光伏与储能运行仿真

使用 `pv_forecast.csv` 的单位千瓦出力和 `existing_pv_capacity_kw` 生成站内光伏出力。

储能采用简单规则：

- 光伏优先满足充电负荷
- 富余光伏优先给储能充电
- 低谷电价时段允许电网给储能充电
- 高峰电价时段储能优先向充电负荷放电
- 剩余负荷由电网供电，并受变压器容量约束

输出 `operation_metrics.csv`。

## 5. 未来负荷增长预测

由 `load_15min.csv` 聚合得到 `daily_features.csv`：

- `date`
- `daily_order_count`
- `daily_energy_kwh`
- `daily_peak_load_kw`

第一版预测同时使用：

- 近 30 日移动平均
- 线性趋势外推

两者平均作为未来 12 个月逐日预测，输出 `demand_forecast.csv`。

## 6. 扩建触发判断

触发规则：

- 预测峰值负荷率连续 30 天超过 0.8
- 或当前容量风险指数超过 0.75

输出 `expansion_trigger_result.csv`。

## 7. 候选扩建方案评估

固定评估七个候选方案：

- A：不扩建
- B：新增 2 台充电桩
- C：新增 4 台充电桩
- D：新增 2 台充电桩 + 250 kWh 储能
- E：新增 2 台充电桩 + 500 kWh 储能
- F：新增 100 kW 光伏 + 500 kWh 储能
- G：新增 2 台充电桩 + 100 kW 光伏 + 500 kWh 储能

每个方案计算：

- 投资成本
- 年化投资成本
- 运行成本
- 缺供率
- 非站内消纳光伏比例
- 峰值购电功率
- 综合评分

输出 `expansion_scheme_comparison.csv`。
