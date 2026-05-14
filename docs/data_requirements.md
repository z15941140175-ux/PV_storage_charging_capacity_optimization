# 数据要求

本项目第一阶段面向已经建成运行的存量光储充站，核心输入是历史充电订单、单位千瓦光伏出力、站点配置、成本参数和分时电价。

## 历史充电订单

默认读取：

`data/raw/充电记录2026.2-4.xlsx`

程序会自动识别以下中文字段并标准化：

- `订单号` 或 `充电流水号`：订单编号
- `所属站点`：站点名称
- `电桩名称` 或 `运行编码`：充电桩编号
- `充电启动时间`：开始时间
- `充电结束时间`：结束时间
- `充电总电量(kWh)`：充电电量

清洗规则：

- 删除缺失开始时间或结束时间的订单
- 删除 `duration_h <= 0` 的订单
- 删除 `energy_kwh <= 0` 的订单
- 计算 `avg_power_kw = energy_kwh / duration_h`
- 删除 `avg_power_kw` 超过合理阈值的异常订单

清洗结果输出到：

`data/processed/clean_orders.csv`

## 光伏单位千瓦出力

默认读取：

`data/raw/pv_forecast.csv`

必需字段：

- `timestamp`
- `pv_unit_kw` 或 `pv_unit_power`

程序会用 `existing_pv_capacity_kw` 将单位千瓦光伏出力放大为站内现有光伏出力。

## 站点配置

默认读取：

`config/station_config.yaml`

主要字段包括：

- `existing_charger_num`
- `charger_power_kw`
- `gun_num`
- `transformer_capacity_kw`
- `existing_pv_capacity_kw`
- `existing_battery_capacity_kwh`
- `existing_battery_power_kw`
- `battery_soc_min`
- `battery_soc_max`
- `battery_eta_charge`
- `battery_eta_discharge`

## 成本参数

默认读取：

`config/cost_params.yaml`

主要字段包括：

- `charger_capex_per_unit`
- `pv_capex_per_kw`
- `battery_capex_per_kwh`
- `battery_capex_per_kw`
- `grid_expansion_cost_per_kw`
- `operation_maintenance_cost`
- `discount_rate`
- `project_lifetime_year`

## 分时电价

默认读取：

`data/external/price_table.csv`

当前采用用户提供的价格：

- 高峰：8:00-11:00、13:00-17:00，购售电价 0.83 元/kWh，用户充电价 1.8 元/kWh
- 平段：17:00-22:30，购售电价 0.62 元/kWh，用户充电价 1.4 元/kWh
- 低谷：11:00-13:00、22:30-次日 8:00，购售电价 0.25 元/kWh，用户充电价 0.9 元/kWh
