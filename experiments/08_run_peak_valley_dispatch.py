"""Run fixed-capacity battery dispatch with the peak-valley strategy."""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CSV_ENCODING = "utf-8-sig"
RESOLUTION = "15min"

from src.existing_station.config_loader import load_yaml_config, parse_cost_params, parse_station_config
from src.existing_station.pv_loader import align_pv_to_load, load_pv_profile
from src.existing_station.storage_dispatch import simulate_existing_station_dispatch
from src.existing_station.tariffs import build_price_series, load_price_table


def load_fixed_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, object, object]:
    """Load fixed load, PV, price, station, and cost inputs."""
    load_path = PROJECT_ROOT / "data" / "processed" / "load_15min.csv"
    if not load_path.exists():
        raise FileNotFoundError("缺少 data/processed/load_15min.csv，请先运行负荷重构流程。")
    station = parse_station_config(load_yaml_config(PROJECT_ROOT / "config" / "station_config.yaml"))
    costs = parse_cost_params(load_yaml_config(PROJECT_ROOT / "config" / "cost_params.yaml"))
    load_curve = pd.read_csv(load_path)
    load_curve["timestamp"] = pd.to_datetime(load_curve["timestamp"])
    pv_profile = load_pv_profile(PROJECT_ROOT / "data" / "raw" / "pv_forecast.csv")
    pv_curve = align_pv_to_load(load_curve, pv_profile, station.existing_pv_capacity_kw, station.pv_ac_max_output_kw)
    price_table = load_price_table(PROJECT_ROOT / "data" / "external" / "price_table.csv")
    price_series = build_price_series(load_curve["timestamp"], price_table)
    return load_curve, pv_curve, price_series, station, costs


def to_required_schema(dispatch: pd.DataFrame) -> pd.DataFrame:
    """Convert internal dispatch data into the requested output schema."""
    data = dispatch.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"])
    data["date"] = data["timestamp"].dt.date
    data["time"] = data["timestamp"].dt.strftime("%H:%M")
    pv_curtailed = (data["pv_available_kw"] - data["pv_to_load_kw"] - data["battery_charge_from_pv_kw"]).clip(lower=0.0)
    grid_to_battery = data["battery_charge_from_grid_kw"].clip(lower=0.0)
    grid_to_load = (data["grid_import_kw"] - grid_to_battery).clip(lower=0.0)
    return pd.DataFrame(
        {
            "timestamp": data["timestamp"],
            "date": data["date"],
            "time": data["time"],
            "period_type": data["price_period"],
            "strategy": data["dispatch_strategy"],
            "load_kw": data["load_kw"],
            "pv_generation_kw": data["pv_available_kw"],
            "pv_used_to_load_kw": data["pv_to_load_kw"],
            "pv_used_to_battery_kw": data["battery_charge_from_pv_kw"],
            "pv_curtailed_kw": pv_curtailed,
            "battery_charge_from_grid_kw": data["battery_charge_from_grid_kw"],
            "battery_charge_from_pv_kw": data["battery_charge_from_pv_kw"],
            "battery_charge_kw": data["battery_charge_kw"],
            "battery_discharge_to_load_kw": data["battery_discharge_kw"],
            "battery_discharge_kw": data["battery_discharge_kw"],
            "soc": data["soc_kwh"],
            "soc_kwh": data["soc_kwh"],
            "grid_import_to_load_kw": grid_to_load,
            "grid_import_to_battery_kw": grid_to_battery,
            "grid_import_kw": data["grid_import_kw"],
            "unmet_load_kw": data["unmet_load_kw"],
            "supply_from_grid_kw": grid_to_load,
            "supply_from_pv_kw": data["pv_to_load_kw"],
            "supply_from_battery_kw": data["battery_discharge_kw"],
            "buy_price": data["buy_price"],
            "service_price": data["service_price"],
            "no_storage_grid_import_kw": data["no_storage_grid_import_kw"],
        }
    )


def calculate_metrics(dispatches: pd.DataFrame, battery_capacity_kwh: float, om_cost: float) -> pd.DataFrame:
    """Calculate strategy-level metrics for price-based and peak-valley strategies."""
    rows = []
    step_hours = pd.Timedelta(RESOLUTION).total_seconds() / 3600.0
    for strategy, data in dispatches.groupby("strategy"):
        load_energy = float(data["load_kw"].sum() * step_hours)
        pv_generation = float(data["pv_generation_kw"].sum() * step_hours)
        pv_supply = float(data["pv_used_to_load_kw"].sum() * step_hours)
        pv_consumed = float((data["pv_used_to_load_kw"] + data["pv_used_to_battery_kw"]).sum() * step_hours)
        throughput = float((data["battery_charge_kw"] + data["battery_discharge_kw"]).sum() * step_hours)
        energy_purchase_cost = float((data["grid_import_kw"] * data["buy_price"]).sum() * step_hours)
        served_load = data["supply_from_grid_kw"] + data["supply_from_pv_kw"] + data["supply_from_battery_kw"]
        service_revenue = float(served_load.mul(data["service_price"]).sum() * step_hours)
        peak_grid = float(data["grid_import_kw"].max())
        rows.append(
            {
                "strategy": strategy,
                "peak_load_kw": float(data["load_kw"].max()),
                "peak_grid_import_kw": peak_grid,
                "storage_peak_shaving_rate": 0.0,
                "energy_purchase_cost": energy_purchase_cost,
                "pv_consumption_rate": pv_consumed / pv_generation if pv_generation > 0 else 0.0,
                "pv_supply_ratio": pv_supply / load_energy if load_energy > 0 else 0.0,
                "battery_throughput_kwh": throughput,
                "equivalent_cycles": throughput / (2.0 * battery_capacity_kwh) if battery_capacity_kwh > 0 else 0.0,
                "operating_margin": service_revenue - energy_purchase_cost - om_cost,
            }
        )
    metrics = pd.DataFrame(rows)
    reference = metrics.loc[metrics["strategy"] == "price_based_rule", "peak_grid_import_kw"]
    if not reference.empty and float(reference.iloc[0]) > 0:
        reference_peak = float(reference.iloc[0])
        metrics["storage_peak_shaving_rate"] = (
            (reference_peak - metrics["peak_grid_import_kw"]).clip(lower=0.0) / reference_peak
        )
    return metrics


def validate_dispatch(dispatches: pd.DataFrame, station) -> pd.DataFrame:
    """Validate dispatch constraints for each strategy."""
    rows = []
    tolerance = 1e-5
    soc_min = station.existing_battery_capacity_kwh * station.battery_soc_min
    soc_max = station.existing_battery_capacity_kwh * station.battery_soc_max
    for strategy, data in dispatches.groupby("strategy"):
        daily_top10 = data.groupby("date")["load_kw"].transform(lambda values: values.quantile(0.90))
        flat_peak_high = data["period_type"].isin(["flat", "peak", "sharp", "平", "峰", "尖"]) & (data["load_kw"] >= daily_top10)
        pv_balance = data["pv_generation_kw"] - data["pv_used_to_load_kw"] - data["pv_used_to_battery_kw"] - data["pv_curtailed_kw"]
        load_balance = (
            data["load_kw"]
            - data["supply_from_grid_kw"]
            - data["supply_from_pv_kw"]
            - data["supply_from_battery_kw"]
            - data["unmet_load_kw"]
        )
        checks = [
            ("SOC是否越界", (data["soc_kwh"] < soc_min - tolerance) | (data["soc_kwh"] > soc_max + tolerance), 0.0),
            ("是否充电功率超限", data["battery_charge_kw"] > station.existing_battery_power_kw + tolerance, float((data["battery_charge_kw"] - station.existing_battery_power_kw).clip(lower=0).max())),
            ("是否放电功率超限", data["battery_discharge_kw"] > station.existing_battery_power_kw + tolerance, float((data["battery_discharge_kw"] - station.existing_battery_power_kw).clip(lower=0).max())),
            ("是否同一时刻同时充放电", (data["battery_charge_kw"] > tolerance) & (data["battery_discharge_kw"] > tolerance), 0.0),
            ("是否平峰高负荷时段仍存在储能充电", flat_peak_high & (data["battery_charge_kw"] > tolerance), 0.0),
            ("是否电网购电超过上限", data["grid_import_kw"] > station.transformer_capacity_kw + tolerance, float((data["grid_import_kw"] - station.transformer_capacity_kw).clip(lower=0).max())),
            ("是否光伏能量不平衡", pv_balance.abs() > 1e-4, float(pv_balance.abs().max())),
            ("是否负荷供能不平衡", load_balance.abs() > 1e-4, float(load_balance.abs().max())),
        ]
        for check_item, mask, max_violation in checks:
            rows.append(
                {
                    "strategy": strategy,
                    "check_item": check_item,
                    "passed": bool(not mask.any()),
                    "violation_count": int(mask.sum()),
                    "max_violation": max_violation,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    """Run peak-valley dispatch and write requested tables."""
    tables_dir = PROJECT_ROOT / "results" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    load_curve, pv_curve, price_series, station, costs = load_fixed_inputs()
    dispatch_frames = []
    peak_valley_latest = None
    for strategy in ["price_based_rule", "peak_valley_dispatch_rule"]:
        dispatch = simulate_existing_station_dispatch(load_curve, pv_curve, price_series, station, RESOLUTION, strategy)
        latest = to_required_schema(dispatch)
        dispatch_frames.append(latest)
        if strategy == "peak_valley_dispatch_rule":
            peak_valley_latest = latest

    comparison_dispatch = pd.concat(dispatch_frames, ignore_index=True)
    metrics = calculate_metrics(comparison_dispatch, station.existing_battery_capacity_kwh, costs.operation_maintenance_cost)
    validation = validate_dispatch(comparison_dispatch, station)
    assert peak_valley_latest is not None
    peak_valley_latest.to_csv(tables_dir / "operation_dispatch_peak_valley.csv", index=False, encoding=CSV_ENCODING)
    metrics.to_csv(tables_dir / "storage_strategy_metrics_updated.csv", index=False, encoding=CSV_ENCODING)
    validation.to_csv(tables_dir / "dispatch_validation_report_updated.csv", index=False, encoding=CSV_ENCODING)
    print("Peak-valley dispatch completed.")
    print(f"Dispatch: {tables_dir / 'operation_dispatch_peak_valley.csv'}")
    print(f"Metrics: {tables_dir / 'storage_strategy_metrics_updated.csv'}")
    print(f"Validation: {tables_dir / 'dispatch_validation_report_updated.csv'}")


if __name__ == "__main__":
    main()
