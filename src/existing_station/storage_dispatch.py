"""Deterministic baseline dispatch for an existing PV-storage-charging station."""

from __future__ import annotations

import pandas as pd

from src.existing_station.schemas import ExistingStationConfig


def simulate_existing_station_dispatch(
    load_curve: pd.DataFrame,
    pv_curve: pd.DataFrame,
    price_series: pd.DataFrame,
    station: ExistingStationConfig,
    resolution: str = "15min",
    strategy: str = "price_based_rule",
    peak_shaving_threshold_fraction: float = 0.80,
    low_load_charge_fraction: float = 0.50,
) -> pd.DataFrame:
    """Simulate storage dispatch with price-based or peak-shaving rules."""
    step_hours = pd.Timedelta(resolution).total_seconds() / 3600.0
    merged = (
        load_curve[["timestamp", "load_kw"]]
        .merge(pv_curve[["timestamp", "pv_available_kw"]], on="timestamp", how="left")
        .merge(price_series, on="timestamp", how="left")
        .fillna({"pv_available_kw": 0.0})
    )
    valid_strategies = {"price_based_rule", "peak_shaving_rule", "peak_valley_dispatch_rule"}
    if strategy not in valid_strategies:
        raise ValueError(f"strategy must be one of {sorted(valid_strategies)}.")

    merged["date"] = pd.to_datetime(merged["timestamp"]).dt.date
    daily_peak = merged.groupby("date")["load_kw"].transform("max")
    daily_p90 = merged.groupby("date")["load_kw"].transform(lambda values: values.quantile(0.90))
    merged["daily_peak_load_kw"] = daily_peak
    merged["daily_top10_threshold_kw"] = daily_p90
    merged["peak_load_threshold_kw"] = [
        min(station.transformer_capacity_kw * peak_shaving_threshold_fraction, daily_peak_kw * 0.85)
        for daily_peak_kw in daily_peak
    ]
    merged["low_load_threshold_kw"] = daily_peak * low_load_charge_fraction
    merged["is_peak_load_period"] = (
        (merged["load_kw"] >= merged["peak_load_threshold_kw"])
        | (merged["load_kw"] >= merged["daily_top10_threshold_kw"])
    )
    valley_price = float(merged["buy_price"].min())
    peak_price = float(merged["buy_price"].max())

    soc_min = station.existing_battery_capacity_kwh * station.battery_soc_min
    soc_max = station.existing_battery_capacity_kwh * station.battery_soc_max
    soc = station.existing_battery_capacity_kwh * (station.battery_soc_min + station.battery_soc_max) / 2.0
    rows: list[dict[str, float | str | pd.Timestamp]] = []

    for row in merged.itertuples(index=False):
        raw_load_kw = max(float(row.load_kw), 0.0)
        served_by_charger_kw = min(raw_load_kw, station.charger_capacity_kw)
        charger_unmet_kw = max(raw_load_kw - station.charger_capacity_kw, 0.0)
        pv_available_kw = max(float(row.pv_available_kw), 0.0)

        pv_to_load_kw = min(pv_available_kw, served_by_charger_kw)
        remaining_load_kw = served_by_charger_kw - pv_to_load_kw
        pv_surplus_kw = pv_available_kw - pv_to_load_kw
        no_storage_grid_import_kw = min(remaining_load_kw, station.transformer_capacity_kw)
        is_peak_load_period = bool(row.is_peak_load_period)

        room_kwh = max(soc_max - soc, 0.0)
        if strategy == "peak_valley_dispatch_rule":
            allow_pv_charge = not is_peak_load_period
        elif strategy == "peak_shaving_rule":
            allow_pv_charge = (not is_peak_load_period) and str(row.period_type) != "peak"
        else:
            allow_pv_charge = True
        pv_charge_kw = 0.0
        if allow_pv_charge:
            pv_charge_kw = min(
                pv_surplus_kw,
                station.existing_battery_power_kw,
                room_kwh / max(station.battery_eta_charge * step_hours, 1e-9),
            )
        soc += pv_charge_kw * station.battery_eta_charge * step_hours
        pv_export_kw = max(pv_surplus_kw - pv_charge_kw, 0.0)

        transformer_gap_kw = max(remaining_load_kw - station.transformer_capacity_kw, 0.0)
        if strategy == "peak_valley_dispatch_rule":
            is_discharge_period = str(row.period_type) in {"flat", "peak", "sharp", "尖", "平", "峰"}
            if is_discharge_period:
                target_discharge_kw = max(remaining_load_kw, transformer_gap_kw)
            else:
                target_discharge_kw = transformer_gap_kw
        elif strategy == "peak_shaving_rule":
            target_grid_after_discharge_kw = min(
                float(row.peak_load_threshold_kw),
                station.transformer_capacity_kw * 0.95,
            )
            near_grid_limit_discharge_kw = (
                max(remaining_load_kw - target_grid_after_discharge_kw, 0.0)
                if remaining_load_kw >= station.transformer_capacity_kw * 0.95
                else 0.0
            )
            peak_shaving_discharge_kw = max(remaining_load_kw - target_grid_after_discharge_kw, 0.0)
            target_discharge_kw = max(transformer_gap_kw, peak_shaving_discharge_kw)
            target_discharge_kw = max(target_discharge_kw, near_grid_limit_discharge_kw)
        else:
            price_discharge_kw = remaining_load_kw if float(row.buy_price) >= peak_price - 1e-9 else 0.0
            target_discharge_kw = max(transformer_gap_kw, price_discharge_kw)
        available_discharge_kw = max(soc - soc_min, 0.0) * station.battery_eta_discharge / step_hours
        discharge_kw = min(target_discharge_kw, station.existing_battery_power_kw, available_discharge_kw)
        soc -= discharge_kw / station.battery_eta_discharge * step_hours

        remaining_after_battery_kw = remaining_load_kw - discharge_kw
        grid_import_kw = min(remaining_after_battery_kw, station.transformer_capacity_kw)
        transformer_unmet_kw = max(remaining_after_battery_kw - grid_import_kw, 0.0)

        grid_charge_kw = 0.0
        if strategy == "peak_valley_dispatch_rule":
            allow_grid_charge = (
                str(row.period_type) in {"valley", "deep_valley", "谷", "深谷"}
                and not is_peak_load_period
                and discharge_kw <= 1e-9
                and station.existing_battery_capacity_kwh > 0
            )
            grid_charge_limit_kw = min(float(row.peak_load_threshold_kw), station.transformer_capacity_kw)
        elif strategy == "peak_shaving_rule":
            allow_grid_charge = (
                float(row.buy_price) <= valley_price + 1e-9
                and raw_load_kw <= float(row.low_load_threshold_kw)
                and not is_peak_load_period
                and station.existing_battery_capacity_kwh > 0
            )
            grid_charge_limit_kw = min(
                float(row.peak_load_threshold_kw),
                max(float(row.peak_load_threshold_kw) * 0.75, raw_load_kw),
            )
        else:
            allow_grid_charge = (
                float(row.buy_price) <= valley_price + 1e-9
                and station.existing_battery_capacity_kwh > 0
            )
            grid_charge_limit_kw = station.transformer_capacity_kw

        if allow_grid_charge:
            room_kwh = max(soc_max - soc, 0.0)
            spare_grid_kw = max(grid_charge_limit_kw - grid_import_kw, 0.0)
            spare_battery_kw = max(station.existing_battery_power_kw - pv_charge_kw, 0.0)
            grid_charge_kw = min(
                spare_grid_kw,
                spare_battery_kw,
                room_kwh / max(station.battery_eta_charge * step_hours, 1e-9),
            )
            soc += grid_charge_kw * station.battery_eta_charge * step_hours
            grid_import_kw += grid_charge_kw

        unmet_kw = charger_unmet_kw + transformer_unmet_kw
        served_load_kw = raw_load_kw - unmet_kw

        rows.append(
            {
                "timestamp": row.timestamp,
                "load_kw": raw_load_kw,
                "served_load_kw": served_load_kw,
                "unmet_load_kw": unmet_kw,
                "pv_available_kw": pv_available_kw,
                "no_storage_grid_import_kw": no_storage_grid_import_kw,
                "pv_to_load_kw": pv_to_load_kw,
                "battery_charge_kw": pv_charge_kw + grid_charge_kw,
                "battery_charge_from_pv_kw": pv_charge_kw,
                "battery_charge_from_grid_kw": grid_charge_kw,
                "battery_discharge_kw": discharge_kw,
                "soc_kwh": soc,
                "grid_import_kw": grid_import_kw,
                "grid_export_kw": pv_export_kw,
                "price_period": row.period_type,
                "is_peak_load_period": is_peak_load_period,
                "dispatch_strategy": strategy,
                "battery_capacity_kwh": station.existing_battery_capacity_kwh,
                "buy_price": float(row.buy_price),
                "sell_price": float(row.sell_price),
                "service_price": float(row.service_price),
            }
        )

    return pd.DataFrame(rows)


def calculate_dispatch_economics(
    dispatch: pd.DataFrame,
    operation_maintenance_cost: float,
    resolution: str = "15min",
) -> dict[str, float]:
    """Calculate simple operating cost and revenue metrics from dispatch."""
    step_hours = pd.Timedelta(resolution).total_seconds() / 3600.0
    energy_purchase_cost = float((dispatch["grid_import_kw"] * dispatch["buy_price"]).sum() * step_hours)
    energy_sale_revenue = float((dispatch["grid_export_kw"] * dispatch["sell_price"]).sum() * step_hours)
    service_revenue = float((dispatch["served_load_kw"] * dispatch["service_price"]).sum() * step_hours)
    operating_margin = service_revenue + energy_sale_revenue - energy_purchase_cost - operation_maintenance_cost
    return {
        "energy_purchase_cost": energy_purchase_cost,
        "energy_sale_revenue": energy_sale_revenue,
        "service_revenue": service_revenue,
        "operation_maintenance_cost": float(operation_maintenance_cost),
        "operating_margin": operating_margin,
    }


def calculate_operation_metrics(
    dispatch: pd.DataFrame,
    resolution: str = "15min",
) -> dict[str, float]:
    """Calculate PV-storage operation metrics requested by the baseline workflow."""
    step_hours = pd.Timedelta(resolution).total_seconds() / 3600.0
    pv_available_kwh = float(dispatch["pv_available_kw"].sum() * step_hours)
    pv_used_kwh = float((dispatch["pv_to_load_kw"] + dispatch["battery_charge_from_pv_kw"]).sum() * step_hours)
    pv_curtail_kwh = float(dispatch["grid_export_kw"].sum() * step_hours)
    raw_peak_kw = float(dispatch["no_storage_grid_import_kw"].max())
    peak_grid_kw = float(dispatch["grid_import_kw"].max())
    peak_shaving_kw = max(raw_peak_kw - peak_grid_kw, 0.0)
    demand_kwh = float(dispatch["load_kw"].sum() * step_hours)
    unmet_kwh = float(dispatch["unmet_load_kw"].sum() * step_hours)
    battery_throughput_kwh = float(
        (dispatch["battery_charge_kw"] + dispatch["battery_discharge_kw"]).sum() * step_hours
    )
    soc_range = float(dispatch["soc_kwh"].max() - dispatch["soc_kwh"].min())
    if "battery_capacity_kwh" in dispatch.columns:
        battery_capacity_kwh = max(float(dispatch["battery_capacity_kwh"].iloc[0]), 0.0)
    else:
        battery_capacity_kwh = max(float(dispatch["soc_kwh"].max()), 0.0)
    if battery_capacity_kwh > 0:
        equivalent_cycles = battery_throughput_kwh / (2.0 * battery_capacity_kwh)
    else:
        equivalent_cycles = 0.0
    return {
        "pv_available_kwh": pv_available_kwh,
        "pv_consumed_kwh": pv_used_kwh,
        "pv_curtail_kwh": pv_curtail_kwh,
        "pv_consumption_rate": pv_used_kwh / pv_available_kwh if pv_available_kwh > 0 else 0.0,
        "pv_curtailment_rate": pv_curtail_kwh / pv_available_kwh if pv_available_kwh > 0 else 0.0,
        "battery_peak_shaving_kw": peak_shaving_kw,
        "battery_peak_shaving_contribution_rate": peak_shaving_kw / raw_peak_kw if raw_peak_kw > 0 else 0.0,
        "storage_peak_shaving_rate": peak_shaving_kw / raw_peak_kw if raw_peak_kw > 0 else 0.0,
        "peak_grid_import_kw": peak_grid_kw,
        "unserved_energy_kwh": unmet_kwh,
        "unserved_energy_rate": unmet_kwh / demand_kwh if demand_kwh > 0 else 0.0,
        "battery_throughput_kwh": battery_throughput_kwh,
        "equivalent_cycles": equivalent_cycles,
        "soc_swing_kwh": soc_range,
    }


def build_battery_dispatch_diagnostics(
    dispatch: pd.DataFrame,
    grid_import_limit_kw: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build row-level storage diagnostics and issue summary checks."""
    diagnostics = dispatch[
        [
            "timestamp",
            "load_kw",
            "pv_available_kw",
            "grid_import_kw",
            "battery_charge_kw",
            "battery_discharge_kw",
            "soc_kwh",
            "price_period",
            "is_peak_load_period",
        ]
    ].rename(columns={"pv_available_kw": "pv_power_kw", "soc_kwh": "soc"})
    diagnostics = diagnostics.copy()
    diagnostics["date"] = pd.to_datetime(diagnostics["timestamp"]).dt.date
    daily_p90 = diagnostics.groupby("date")["load_kw"].transform(lambda values: values.quantile(0.90))
    diagnostics["is_daily_top10_load"] = diagnostics["load_kw"] >= daily_p90
    diagnostics["is_grid_import_near_limit"] = diagnostics["grid_import_kw"] >= grid_import_limit_kw * 0.95

    checks = [
        {
            "check_item": "高负荷前10%时储能仍充电",
            "violation_count": int(
                ((diagnostics["is_daily_top10_load"]) & (diagnostics["battery_charge_kw"] > 1e-6)).sum()
            ),
        },
        {
            "check_item": "购电功率接近上限时储能仍充电",
            "violation_count": int(
                (
                    diagnostics["is_grid_import_near_limit"]
                    & (diagnostics["battery_charge_kw"] > 1e-6)
                ).sum()
            ),
        },
        {
            "check_item": "高电价时段储能充电",
            "violation_count": int(
                ((diagnostics["price_period"] == "peak") & (diagnostics["battery_charge_kw"] > 1e-6)).sum()
            ),
        },
        {
            "check_item": "低电价时段储能放电",
            "violation_count": int(
                ((diagnostics["price_period"] == "valley") & (diagnostics["battery_discharge_kw"] > 1e-6)).sum()
            ),
        },
    ]
    return diagnostics, pd.DataFrame(checks)
