# 基于历史订单数据的存量光储充站容量适配性评估与滚动扩建决策

本项目第一阶段实现可运行、可解释的 baseline。它不是新建站一次性容量配置，而是针对已运行多年的存量光储充站，利用历史订单数据评估现有光伏、储能、充电桩和并网容量是否适配，并给出扩建触发和候选方案对比。

第一阶段暂不做数字孪生、强化学习或复杂深度学习。

## 项目结构

```text
station_capacity_rolling_expansion/
├── data/
│   ├── raw/          # 原始订单和 pv_forecast.csv
│   ├── processed/    # 清洗订单、15min负荷、日特征
│   └── external/     # 分时电价 price_table.csv
├── config/           # 站点配置和成本参数
├── src/              # 功能模块
├── experiments/      # 可单独运行的实验脚本
├── results/
│   ├── figures/      # 图表
│   ├── tables/       # 指标表和方案对比
│   └── reports/      # 中文报告
├── tests/
├── requirements.txt
└── README.md
```

## 当前默认输入

- 历史订单：`data/raw/充电记录2026.2-4.xlsx`
- 单位千瓦光伏出力：`data/raw/pv_forecast.csv`
- 站点配置：`config/station_config.yaml`
- 成本参数：`config/cost_params.yaml`
- 分时电价：`data/external/price_table.csv`

分时电价已按你的设定写入：

- 高峰：8:00-11:00、13:00-17:00，购售电价 0.83 元/kWh，用户充电价 1.8 元/kWh
- 平段：17:00-22:30，购售电价 0.62 元/kWh，用户充电价 1.4 元/kWh
- 低谷：11:00-13:00、22:30-次日 8:00，购售电价 0.25 元/kWh，用户充电价 0.9 元/kWh

## 运行顺序

1. 安装依赖：

```bash
pip install -r requirements.txt
```

2. 运行第一阶段 baseline：

```bash
python experiments/run_existing_station_baseline.py
```

3. 运行测试：

```bash
python -m pytest
```

## 输出结果

运行后会生成：

- `data/processed/clean_orders.csv`
- `data/processed/load_15min.csv`
- `data/processed/daily_features.csv`
- `results/tables/current_capacity_diagnosis.csv`
- `results/tables/operation_metrics.csv`
- `results/tables/demand_forecast.csv`
- `results/tables/expansion_trigger_result.csv`
- `results/tables/expansion_scheme_comparison.csv`
- `results/figures/load_15min_curve.png`
- `results/figures/daily_energy_trend.png`
- `results/figures/daily_peak_load_trend.png`
- `results/figures/current_capacity_diagnosis.png`
- `results/figures/scheme_investment_cost.png`
- `results/figures/scheme_unserved_rate.png`
- `results/reports/baseline_report.md`

## 第一阶段模块

- 订单清洗：`src/existing_station/order_loader.py`
- 负荷重构：`src/existing_station/load_reconstruction.py`
- 容量诊断：`src/existing_station/adequacy_metrics.py`
- 分时电价：`src/existing_station/tariffs.py`
- 光伏读取：`src/existing_station/pv_loader.py`
- 储能运行仿真：`src/existing_station/storage_dispatch.py`
- 负荷预测：`src/existing_station/forecasting.py`
- 扩建触发：`src/existing_station/triggers.py`
- 方案评估：`src/existing_station/scheme_evaluation.py`
