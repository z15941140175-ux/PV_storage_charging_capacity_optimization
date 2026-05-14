"""Run the first-stage existing-station adequacy and expansion baseline."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CSV_ENCODING = "utf-8-sig"

from src.existing_station.adequacy_metrics import evaluate_current_capacity, evaluate_dispatch_adequacy
from src.existing_station.config_loader import load_yaml_config, parse_cost_params, parse_station_config
from src.existing_station.forecasting import add_daily_order_features, daily_moving_average_and_trend_forecast
from src.existing_station.load_reconstruction import daily_load_features, reconstruct_load_curve
from src.existing_station.order_loader import clean_orders
from src.existing_station.pv_loader import align_pv_to_load, load_pv_profile
from src.existing_station.scheme_evaluation import evaluate_expansion_schemes
from src.existing_station.storage_dispatch import (
    build_battery_dispatch_diagnostics,
    calculate_dispatch_economics,
    calculate_operation_metrics,
    simulate_existing_station_dispatch,
)
from src.existing_station.tariffs import build_price_series, load_price_table
from src.existing_station.triggers import evaluate_expansion_triggers


def ensure_output_dirs(project_root: Path) -> dict[str, Path]:
    """Create and return all result directories used by this experiment."""
    dirs = {
        "processed": project_root / "data" / "processed",
        "figures": project_root / "results" / "figures",
        "tables": project_root / "results" / "tables",
        "reports": project_root / "results" / "reports",
    }
    for directory in dirs.values():
        directory.mkdir(parents=True, exist_ok=True)
    return dirs


def load_previous_key_metrics(tables_dir: Path) -> dict[str, float | str] | None:
    """Load key metrics from the previous baseline run before overwriting outputs."""
    comparison_path = tables_dir / "baseline_before_after_comparison.csv"
    if comparison_path.exists():
        comparison = pd.read_csv(comparison_path)
        if {"metric", "before", "after"}.issubset(comparison.columns) and (
            comparison["before"].astype(str) != comparison["after"].astype(str)
        ).any():
            return dict(zip(comparison["metric"], comparison["before"], strict=False))

    operation_path = tables_dir / "operation_metrics.csv"
    scheme_path = tables_dir / "expansion_scheme_comparison.csv"
    if not operation_path.exists() or not scheme_path.exists():
        return None
    operation = pd.read_csv(operation_path).iloc[0]
    scheme = pd.read_csv(scheme_path).iloc[0]
    return {
        "unmet_energy_rate": float(operation.get("unserved_energy_rate", 0.0)),
        "peak_grid_import_kw": float(operation.get("peak_grid_import_kw", 0.0)),
        "pv_consumption_rate": float(operation.get("pv_consumption_rate", 0.0)),
        "storage_peak_shaving_rate": float(
            operation.get("storage_peak_shaving_rate", operation.get("battery_peak_shaving_contribution_rate", 0.0))
        ),
        "operating_margin": float(operation.get("operating_margin", 0.0)),
        "recommended_scheme": str(scheme.get("scheme_id", "")),
    }


def save_before_after_comparison(
    previous: dict[str, float | str] | None,
    operation_metrics: dict[str, float],
    economics: dict[str, float],
    scheme_comparison: pd.DataFrame,
    output_path: Path,
) -> pd.DataFrame:
    """Save before/after comparison for the requested key metrics."""
    after = {
        "unmet_energy_rate": operation_metrics["unserved_energy_rate"],
        "peak_grid_import_kw": operation_metrics["peak_grid_import_kw"],
        "pv_consumption_rate": operation_metrics["pv_consumption_rate"],
        "storage_peak_shaving_rate": operation_metrics["storage_peak_shaving_rate"],
        "operating_margin": economics["operating_margin"],
        "recommended_scheme": str(scheme_comparison.iloc[0]["scheme_id"]),
    }
    rows = []
    for metric, after_value in after.items():
        before_value = previous.get(metric, "") if previous else ""
        rows.append({"metric": metric, "before": before_value, "after": after_value})
    comparison = pd.DataFrame(rows)
    comparison.to_csv(output_path, index=False, encoding=CSV_ENCODING)
    return comparison


def diagnose_high_unmet(
    orders: pd.DataFrame,
    load_curve: pd.DataFrame,
    station,
    operation_metrics: dict[str, float],
) -> pd.DataFrame:
    """Diagnose why unmet energy remains high after using real station capacity."""
    station_counts = orders["station_id"].value_counts()
    peak_load_kw = float(load_curve["load_kw"].max())
    rows = [
        {
            "check_item": "峰值负荷是否超过站点供电容量",
            "value": peak_load_kw,
            "threshold": station.transformer_capacity_kw,
            "is_risk": bool(peak_load_kw > station.transformer_capacity_kw),
            "diagnosis": "重构峰值负荷超过物理供电容量，可能是真实高并发、订单重叠过多或功率重构偏高。",
        },
        {
            "check_item": "峰值负荷是否超过充电设备服务能力",
            "value": peak_load_kw,
            "threshold": station.charger_capacity_kw,
            "is_risk": bool(peak_load_kw > station.charger_capacity_kw),
            "diagnosis": "重构峰值负荷超过充电设备铭牌服务能力，需要核对枪口数、终端功率和 total_charger_power_kw。",
        },
        {
            "check_item": "订单是否混入多个站点",
            "value": int(station_counts.shape[0]),
            "threshold": 1,
            "is_risk": bool(station_counts.shape[0] > 1),
            "diagnosis": f"订单包含 {station_counts.shape[0]} 个站点，最大站点订单数 {int(station_counts.iloc[0])}，请确认是否应按站点过滤。",
        },
        {
            "check_item": "缺供率是否仍然偏高",
            "value": operation_metrics["unserved_energy_rate"],
            "threshold": 0.05,
            "is_risk": bool(operation_metrics["unserved_energy_rate"] > 0.05),
            "diagnosis": "若供电容量和设备容量均未超限但缺供高，需要检查调度约束或订单时间字段。",
        },
    ]
    return pd.DataFrame(rows)


def dataframe_to_markdown(data: pd.DataFrame) -> str:
    """Render a small DataFrame as a Markdown table without optional dependencies."""
    columns = [str(column) for column in data.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in data.itertuples(index=False):
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def save_current_operation_plot(dispatch: pd.DataFrame, output_path: Path) -> None:
    """Save a compact operational plot for the current station baseline."""
    sample = dispatch.head(96 * 7)
    plt.figure(figsize=(12, 5))
    plt.plot(sample["timestamp"], sample["load_kw"], label="Charging load", color="#1f2937", linewidth=1.4)
    plt.plot(sample["timestamp"], sample["pv_available_kw"], label="PV available", color="#d97706", linewidth=1.2)
    plt.plot(sample["timestamp"], sample["grid_import_kw"], label="Grid import", color="#2563eb", linewidth=1.2)
    plt.fill_between(sample["timestamp"], sample["unmet_load_kw"], label="Unmet load", color="#dc2626", alpha=0.25)
    plt.ylabel("Power (kW)")
    plt.xlabel("Timestamp")
    plt.title("Current Station Operation, First 7 Days")
    plt.grid(True, alpha=0.25)
    plt.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def save_load_curve_plot(load_curve: pd.DataFrame, output_path: Path) -> None:
    """Save the reconstructed station-level 15-minute load curve."""
    plt.figure(figsize=(12, 4))
    plt.plot(load_curve["timestamp"], load_curve["load_kw"], color="#2563eb", linewidth=0.8)
    plt.ylabel("Load (kW)")
    plt.xlabel("Timestamp")
    plt.title("Station 15-min Load Curve")
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def save_daily_trend_plot(daily_features: pd.DataFrame, column: str, title: str, output_path: Path) -> None:
    """Save a daily trend plot for energy or peak load."""
    plt.figure(figsize=(10, 4))
    plt.plot(pd.to_datetime(daily_features["date"]), daily_features[column], color="#047857", linewidth=1.4)
    plt.ylabel(column)
    plt.xlabel("Date")
    plt.title(title)
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def save_capacity_diagnosis_plot(diagnosis: dict[str, float], output_path: Path) -> None:
    """Save a bar chart for current capacity diagnosis indicators."""
    labels = ["Peak load rate", "Load factor", "Charger utilization", "Transformer risk", "Risk index"]
    values = [
        diagnosis["peak_load_rate"],
        diagnosis["load_factor"],
        diagnosis["charger_utilization"],
        diagnosis["transformer_overload_risk"],
        diagnosis["capacity_risk_index"],
    ]
    plt.figure(figsize=(9, 4))
    plt.bar(labels, values, color=["#2563eb", "#0f766e", "#7c3aed", "#ea580c", "#dc2626"])
    plt.ylim(0, max(1.0, max(values) * 1.15))
    plt.ylabel("Index value")
    plt.title("Current Capacity Diagnosis")
    plt.xticks(rotation=20, ha="right")
    plt.grid(True, axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def save_forecast_plot(forecast: pd.DataFrame, output_path: Path) -> None:
    """Save a figure for the daily peak-load forecast."""
    plt.figure(figsize=(10, 4))
    plt.plot(forecast["date"], forecast["daily_peak_load_kw"], color="#047857")
    plt.ylabel("Forecast peak load (kW)")
    plt.xlabel("Date")
    plt.title("12-month Daily Peak Forecast")
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def save_scheme_bar_plot(table: pd.DataFrame, column: str, title: str, output_path: Path) -> None:
    """Save a scheme comparison bar chart."""
    plt.figure(figsize=(9, 4))
    plt.bar(table["scheme_id"], table[column], color="#2563eb")
    plt.ylabel(column)
    plt.xlabel("Scheme")
    plt.title(title)
    plt.grid(True, axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def save_storage_strategy_comparison_plot(table: pd.DataFrame, output_path: Path) -> None:
    """Save bar charts comparing storage dispatch strategy metrics."""
    metrics = [
        "peak_grid_import_kw",
        "storage_peak_shaving_rate",
        "energy_purchase_cost",
        "battery_throughput_kwh",
        "equivalent_cycles",
        "pv_consumption_rate",
        "operating_margin",
    ]
    fig, axes = plt.subplots(3, 3, figsize=(12, 8))
    axes = axes.flatten()
    for axis, metric in zip(axes, metrics, strict=False):
        axis.bar(table["strategy"], table[metric], color=["#2563eb", "#0f766e"])
        axis.set_title(metric)
        axis.tick_params(axis="x", rotation=20)
        axis.grid(True, axis="y", alpha=0.25)
    for axis in axes[len(metrics) :]:
        axis.axis("off")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def save_grid_import_strategy_plot(
    price_dispatch: pd.DataFrame,
    peak_dispatch: pd.DataFrame,
    output_path: Path,
) -> None:
    """Save before/after-storage grid import comparison for the highest-load day."""
    dispatch = peak_dispatch.copy()
    dispatch["date"] = pd.to_datetime(dispatch["timestamp"]).dt.date
    target_date = dispatch.groupby("date")["load_kw"].max().idxmax()
    peak_day = peak_dispatch[pd.to_datetime(peak_dispatch["timestamp"]).dt.date == target_date]
    price_day = price_dispatch[pd.to_datetime(price_dispatch["timestamp"]).dt.date == target_date]
    plt.figure(figsize=(12, 5))
    plt.plot(peak_day["timestamp"], peak_day["no_storage_grid_import_kw"], label="No storage", color="#6b7280")
    plt.plot(price_day["timestamp"], price_day["grid_import_kw"], label="price_based_rule", color="#2563eb")
    plt.plot(peak_day["timestamp"], peak_day["grid_import_kw"], label="peak_shaving_rule", color="#0f766e")
    plt.ylabel("Grid import (kW)")
    plt.xlabel("Timestamp")
    plt.title("Grid Import Before and After Storage")
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def save_battery_soc_strategy_plot(
    price_dispatch: pd.DataFrame,
    peak_dispatch: pd.DataFrame,
    output_path: Path,
) -> None:
    """Save SOC curves for both storage strategies on the highest-load day."""
    dispatch = peak_dispatch.copy()
    dispatch["date"] = pd.to_datetime(dispatch["timestamp"]).dt.date
    target_date = dispatch.groupby("date")["load_kw"].max().idxmax()
    price_day = price_dispatch[pd.to_datetime(price_dispatch["timestamp"]).dt.date == target_date]
    peak_day = peak_dispatch[pd.to_datetime(peak_dispatch["timestamp"]).dt.date == target_date]
    plt.figure(figsize=(12, 5))
    plt.plot(price_day["timestamp"], price_day["soc_kwh"], label="price_based_rule", color="#2563eb")
    plt.plot(peak_day["timestamp"], peak_day["soc_kwh"], label="peak_shaving_rule", color="#0f766e")
    plt.ylabel("SOC (kWh)")
    plt.xlabel("Timestamp")
    plt.title("Battery SOC Strategy Comparison")
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def write_markdown_report(
    report_path: Path,
    station,
    costs,
    metrics: dict[str, float],
    economics: dict[str, float],
    recommendations: pd.DataFrame,
    trigger_result: pd.DataFrame,
    comparison: pd.DataFrame,
    high_unmet_diagnosis: pd.DataFrame | None,
) -> None:
    """Write a concise Markdown report for the baseline run."""
    top = recommendations.iloc[0]
    trigger = trigger_result.iloc[0]
    comparison_markdown = dataframe_to_markdown(comparison)
    diagnosis_markdown = (
        dataframe_to_markdown(high_unmet_diagnosis) if high_unmet_diagnosis is not None else "未触发高缺供专项诊断。"
    )
    report = f"""# 存量光储充站第一阶段 Baseline 报告

## 真实输入参数

- 站点编号：{station.station_id}
- 站点供电总容量：{station.transformer_capacity_kw:.2f} kW
- 分体式超充区集中供电变压器：2500 kVA
- 枪口数：{station.gun_num}
- 充电终端数：35
- 分体式超充系统/整流柜数：3
- 充电设备铭牌服务能力估算：{station.charger_capacity_kw:.2f} kW
- 光伏装机容量：{station.existing_pv_capacity_kw:.2f} kW
- 光伏交流侧最大输出：{station.pv_ac_max_output_kw:.2f} kW
- 储能容量：{station.existing_battery_capacity_kwh:.2f} kWh
- 储能功率：{station.existing_battery_power_kw:.2f} kW
- 光伏单位投资：{costs.pv_capex_per_kw:.2f} 元/kW
- 储能容量成本：{costs.battery_capex_per_kwh:.2f} 元/kWh
- 储能功率成本：{costs.battery_capex_per_kw:.2f} 元/kW

## 配置口径说明

- 枪口数用于描述车辆可连接的物理接口数量，不等同于整流柜数量。
- 充电终端数用于描述可面向车辆独立服务的终端数量。
- 整流柜/系统数用于描述分体式超充的电力电子系统数量。
- 供电容量用于约束站点从电网侧可获得的最大功率。
- 充电设备铭牌服务能力用于评估桩侧服务能力，可能高于供电容量。

## 当前容量适配性

- peak_load_kw: {metrics['peak_load_kw']:.2f}
- peak_grid_import_kw: {metrics['peak_grid_import_kw']:.2f}
- unmet_energy_rate: {metrics['unserved_energy_rate']:.4%}
- pv_consumption_rate: {metrics['pv_consumption_rate']:.4%}
- storage_peak_shaving_rate: {metrics['storage_peak_shaving_rate']:.4%}

## 运行经济性

- energy_purchase_cost: {economics['energy_purchase_cost']:.2f}
- energy_sale_revenue: {economics['energy_sale_revenue']:.2f}
- service_revenue: {economics['service_revenue']:.2f}
- operating_margin: {economics['operating_margin']:.2f}

## 扩建触发

- trigger_expansion: {trigger['trigger_expansion']}
- trigger_reason: {trigger['trigger_reason']}

## 推荐方案

- scheme_id: {top['scheme_id']}
- scheme_name: {top['scheme_name']}
- add_charger_num: {int(top['add_charger_num'])}
- add_pv_capacity_kw: {top['add_pv_capacity_kw']:.2f}
- add_battery_capacity_kwh: {top['add_battery_capacity_kwh']:.2f}
- add_battery_power_kw: {top['add_battery_power_kw']:.2f}
- investment_cost: {top['investment_cost']:.2f}
- composite_score: {top['composite_score']:.4f}

## 修改前后关键指标对比

{comparison_markdown}

## 高缺供原因诊断

{diagnosis_markdown}
"""
    report_path.write_text(report, encoding=CSV_ENCODING)


def main() -> None:
    """Execute the complete first-stage baseline workflow."""
    dirs = ensure_output_dirs(PROJECT_ROOT)
    previous_key_metrics = load_previous_key_metrics(dirs["tables"])

    station = parse_station_config(load_yaml_config(PROJECT_ROOT / "config" / "station_config.yaml"))
    costs = parse_cost_params(load_yaml_config(PROJECT_ROOT / "config" / "cost_params.yaml"))
    order_candidates = sorted((PROJECT_ROOT / "data" / "raw").glob("充电记录*.xlsx"))
    order_path = order_candidates[0] if order_candidates else PROJECT_ROOT / "data" / "raw" / "charging_orders.csv"
    raw_orders = pd.read_excel(order_path) if order_path.suffix.lower() in {".xlsx", ".xls"} else pd.read_csv(order_path)
    orders, cleaning_summary = clean_orders(raw_orders, max_avg_power_kw=max(station.charger_power_kw * 2.5, 600.0))
    price_table = load_price_table(PROJECT_ROOT / "data" / "external" / "price_table.csv")
    pv_profile = load_pv_profile(PROJECT_ROOT / "data" / "raw" / "pv_forecast.csv")

    resolution = "15min"
    load_curve = reconstruct_load_curve(orders, resolution=resolution, station_id=None)
    daily_features = add_daily_order_features(orders, daily_load_features(load_curve, resolution=resolution))
    pv_curve = align_pv_to_load(
        load_curve,
        pv_profile,
        station.existing_pv_capacity_kw,
        station.pv_ac_max_output_kw,
    )
    price_series = build_price_series(load_curve["timestamp"], price_table)

    price_dispatch = simulate_existing_station_dispatch(
        load_curve,
        pv_curve,
        price_series,
        station,
        resolution=resolution,
        strategy="price_based_rule",
    )
    peak_dispatch = simulate_existing_station_dispatch(
        load_curve,
        pv_curve,
        price_series,
        station,
        resolution=resolution,
        strategy="peak_shaving_rule",
    )
    dispatch = price_dispatch
    diagnosis = evaluate_current_capacity(load_curve, station, resolution=resolution)
    dispatch_metrics = evaluate_dispatch_adequacy(dispatch, resolution=resolution)
    operation_metrics = calculate_operation_metrics(dispatch, resolution=resolution)
    economics = calculate_dispatch_economics(dispatch, costs.operation_maintenance_cost, resolution=resolution)
    metrics = {**diagnosis, **dispatch_metrics, **operation_metrics, **economics}
    peak_operation_metrics = calculate_operation_metrics(peak_dispatch, resolution=resolution)
    peak_economics = calculate_dispatch_economics(peak_dispatch, costs.operation_maintenance_cost, resolution=resolution)
    storage_strategy_comparison = pd.DataFrame(
        [
            {"strategy": "price_based_rule", **operation_metrics, **economics},
            {"strategy": "peak_shaving_rule", **peak_operation_metrics, **peak_economics},
        ]
    )
    battery_diagnostics, battery_check_summary = build_battery_dispatch_diagnostics(
        price_dispatch,
        station.transformer_capacity_kw,
    )
    battery_diagnostics_peak, battery_check_summary_peak = build_battery_dispatch_diagnostics(
        peak_dispatch,
        station.transformer_capacity_kw,
    )
    battery_check_summary.insert(0, "strategy", "price_based_rule")
    battery_check_summary_peak.insert(0, "strategy", "peak_shaving_rule")
    battery_check_summary_all = pd.concat(
        [battery_check_summary, battery_check_summary_peak],
        ignore_index=True,
    )

    demand_forecast = daily_moving_average_and_trend_forecast(daily_features, horizon_days=365, window_days=30)
    trigger_result = evaluate_expansion_triggers(
        demand_forecast,
        diagnosis["capacity_risk_index"],
        station.charger_capacity_kw,
        peak_rate_threshold=0.8,
        consecutive_days=30,
        risk_threshold=0.75,
    )
    scheme_comparison = evaluate_expansion_schemes(
        load_curve,
        pv_profile,
        price_series,
        station,
        costs,
        resolution=resolution,
    )
    comparison = save_before_after_comparison(
        previous_key_metrics,
        operation_metrics,
        economics,
        scheme_comparison,
        dirs["tables"] / "baseline_before_after_comparison.csv",
    )
    high_unmet_diagnosis = None
    if operation_metrics["unserved_energy_rate"] > 0.05:
        high_unmet_diagnosis = diagnose_high_unmet(orders, load_curve, station, operation_metrics)
        high_unmet_diagnosis.to_csv(
            dirs["tables"] / "high_unmet_diagnosis.csv",
            index=False,
            encoding=CSV_ENCODING,
        )

    orders.to_csv(dirs["processed"] / "clean_orders.csv", index=False, encoding=CSV_ENCODING)
    pd.DataFrame([cleaning_summary]).to_csv(
        dirs["tables"] / "order_cleaning_summary.csv", index=False, encoding=CSV_ENCODING
    )
    load_curve.to_csv(dirs["processed"] / "load_15min.csv", index=False, encoding=CSV_ENCODING)
    pd.DataFrame([diagnosis]).to_csv(
        dirs["tables"] / "current_capacity_diagnosis.csv", index=False, encoding=CSV_ENCODING
    )
    pd.DataFrame([{**operation_metrics, **economics}]).to_csv(
        dirs["tables"] / "operation_metrics.csv", index=False, encoding=CSV_ENCODING
    )
    pd.DataFrame([{**peak_operation_metrics, **peak_economics}]).to_csv(
        dirs["tables"] / "operation_metrics_peak_shaving_rule.csv", index=False, encoding=CSV_ENCODING
    )
    storage_strategy_comparison.to_csv(
        dirs["tables"] / "storage_strategy_comparison.csv", index=False, encoding=CSV_ENCODING
    )
    battery_diagnostics.to_csv(
        dirs["tables"] / "battery_dispatch_diagnostics.csv", index=False, encoding=CSV_ENCODING
    )
    battery_diagnostics_peak.to_csv(
        dirs["tables"] / "battery_dispatch_diagnostics_peak_shaving_rule.csv",
        index=False,
        encoding=CSV_ENCODING,
    )
    battery_check_summary_all.to_csv(
        dirs["tables"] / "battery_dispatch_check_summary.csv", index=False, encoding=CSV_ENCODING
    )
    daily_features.to_csv(dirs["processed"] / "daily_features.csv", index=False, encoding=CSV_ENCODING)
    demand_forecast.to_csv(dirs["tables"] / "demand_forecast.csv", index=False, encoding=CSV_ENCODING)
    trigger_result.to_csv(dirs["tables"] / "expansion_trigger_result.csv", index=False, encoding=CSV_ENCODING)
    scheme_comparison.to_csv(dirs["tables"] / "expansion_scheme_comparison.csv", index=False, encoding=CSV_ENCODING)
    dispatch.to_csv(dirs["tables"] / "operation_dispatch_15min.csv", index=False, encoding=CSV_ENCODING)

    save_load_curve_plot(load_curve, dirs["figures"] / "load_15min_curve.png")
    save_daily_trend_plot(daily_features, "daily_energy_kwh", "Daily Charging Energy Trend", dirs["figures"] / "daily_energy_trend.png")
    save_daily_trend_plot(daily_features, "daily_peak_load_kw", "Daily Peak Load Trend", dirs["figures"] / "daily_peak_load_trend.png")
    save_capacity_diagnosis_plot(diagnosis, dirs["figures"] / "current_capacity_diagnosis.png")
    save_current_operation_plot(dispatch, dirs["figures"] / "current_operation_baseline.png")
    save_forecast_plot(demand_forecast, dirs["figures"] / "demand_forecast_peak.png")
    save_scheme_bar_plot(scheme_comparison, "investment_cost", "Expansion Scheme Investment Cost", dirs["figures"] / "scheme_investment_cost.png")
    save_scheme_bar_plot(scheme_comparison, "unserved_energy_rate", "Expansion Scheme Unserved Rate", dirs["figures"] / "scheme_unserved_rate.png")
    save_storage_strategy_comparison_plot(
        storage_strategy_comparison,
        dirs["figures"] / "storage_strategy_comparison.png",
    )
    save_grid_import_strategy_plot(
        price_dispatch,
        peak_dispatch,
        dirs["figures"] / "grid_import_before_after_storage.png",
    )
    save_battery_soc_strategy_plot(
        price_dispatch,
        peak_dispatch,
        dirs["figures"] / "battery_soc_strategy_comparison.png",
    )
    write_markdown_report(
        dirs["reports"] / "baseline_report.md",
        station,
        costs,
        metrics,
        economics,
        scheme_comparison,
        trigger_result,
        comparison,
        high_unmet_diagnosis,
    )

    print("Existing-station baseline completed.")
    print(f"Order file: {order_path}")
    print(f"Clean orders: {len(orders)}")
    print(f"Peak load: {metrics['peak_load_kw']:.2f} kW")
    print(f"Capacity risk index: {diagnosis['capacity_risk_index']:.4f}")
    print(f"PV consumption rate: {operation_metrics['pv_consumption_rate']:.4%}")
    print(f"Storage peak shaving rate: {operation_metrics['storage_peak_shaving_rate']:.4%}")
    print(f"Peak shaving rule grid peak: {peak_operation_metrics['peak_grid_import_kw']:.2f} kW")
    print(f"Strategy comparison: {dirs['tables'] / 'storage_strategy_comparison.csv'}")
    print(f"Battery diagnostics: {dirs['tables'] / 'battery_dispatch_diagnostics.csv'}")
    print(f"Best scheme: {scheme_comparison.iloc[0]['scheme_id']} - {scheme_comparison.iloc[0]['scheme_name']}")
    print(f"Before/after comparison: {dirs['tables'] / 'baseline_before_after_comparison.csv'}")
    if high_unmet_diagnosis is not None:
        print(f"High unmet diagnosis: {dirs['tables'] / 'high_unmet_diagnosis.csv'}")
    print(f"Scheme comparison: {dirs['tables'] / 'expansion_scheme_comparison.csv'}")
    print(f"Report: {dirs['reports'] / 'baseline_report.md'}")


if __name__ == "__main__":
    main()
