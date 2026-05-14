"""Capacity adequacy metrics for existing stations."""

from __future__ import annotations

import pandas as pd

from src.existing_station.schemas import ExistingStationConfig


def evaluate_current_capacity(
    load_curve: pd.DataFrame,
    station: ExistingStationConfig,
    resolution: str = "15min",
) -> dict[str, float]:
    """Calculate current-capacity adequacy metrics from reconstructed load."""
    step_hours = pd.Timedelta(resolution).total_seconds() / 3600.0
    load = load_curve["load_kw"].astype(float)
    total_energy = float(load.sum() * step_hours)
    charger_energy_capacity = station.charger_capacity_kw * len(load) * step_hours
    overload = (load - station.charger_capacity_kw).clip(lower=0.0)
    grid_overload = (load - station.grid_connection_capacity_kw).clip(lower=0.0)
    peak_load_kw = float(load.max())
    average_load_kw = float(load.mean())
    load_factor = average_load_kw / peak_load_kw if peak_load_kw > 0 else 0.0
    peak_load_rate = peak_load_kw / station.charger_capacity_kw if station.charger_capacity_kw > 0 else 0.0
    transformer_overload_risk = float((grid_overload > 0).mean())
    transformer_overload_energy_kwh = float(grid_overload.sum() * step_hours)
    charger_utilization = total_energy / charger_energy_capacity if charger_energy_capacity > 0 else 0.0
    capacity_risk_index = min(
        1.0,
        0.45 * min(peak_load_rate, 1.5) / 1.5
        + 0.35 * min(peak_load_kw / station.grid_connection_capacity_kw, 1.5) / 1.5
        + 0.20 * min(charger_utilization / 0.5, 1.5) / 1.5
        + min(transformer_overload_risk, 1.0) * 0.25,
    )

    return {
        "total_charging_energy_kwh": total_energy,
        "peak_load_kw": peak_load_kw,
        "average_load_kw": average_load_kw,
        "load_factor": load_factor,
        "total_charger_power_kw": station.charger_capacity_kw,
        "peak_load_rate": peak_load_rate,
        "charger_utilization": charger_utilization,
        "transformer_capacity_kw": station.grid_connection_capacity_kw,
        "transformer_overload_risk": transformer_overload_risk,
        "transformer_overload_energy_kwh": transformer_overload_energy_kwh,
        "capacity_risk_index": capacity_risk_index,
        "peak_load_rate_charger": peak_load_rate,
        "peak_load_rate_grid": float(peak_load_kw / station.grid_connection_capacity_kw)
        if station.grid_connection_capacity_kw > 0
        else 0.0,
        "unserved_energy_proxy_kwh": float(overload.sum() * step_hours),
        "unserved_load_risk": float((overload > 0).mean()),
        "grid_overload_risk": transformer_overload_risk,
    }


def evaluate_dispatch_adequacy(dispatch: pd.DataFrame, resolution: str = "15min") -> dict[str, float]:
    """Summarize adequacy and energy-flow metrics from a dispatch simulation."""
    step_hours = pd.Timedelta(resolution).total_seconds() / 3600.0
    total_demand = float(dispatch["load_kw"].sum() * step_hours)
    served_energy = float(dispatch["served_load_kw"].sum() * step_hours)
    unmet_energy = float(dispatch["unmet_load_kw"].sum() * step_hours)
    pv_available = float(dispatch["pv_available_kw"].sum() * step_hours)
    pv_used = float((dispatch["pv_to_load_kw"] + dispatch["battery_charge_kw"]).sum() * step_hours)
    grid_import = float(dispatch["grid_import_kw"].sum() * step_hours)
    grid_export = float(dispatch["grid_export_kw"].sum() * step_hours)
    battery_throughput = float(
        (dispatch["battery_charge_kw"] + dispatch["battery_discharge_kw"]).sum() * step_hours
    )

    return {
        "total_demand_kwh": total_demand,
        "served_energy_kwh": served_energy,
        "unmet_energy_kwh": unmet_energy,
        "unmet_energy_rate": unmet_energy / total_demand if total_demand > 0 else 0.0,
        "peak_load_kw": float(dispatch["load_kw"].max()),
        "peak_served_load_kw": float(dispatch["served_load_kw"].max()),
        "peak_grid_import_kw": float(dispatch["grid_import_kw"].max()),
        "grid_import_energy_kwh": grid_import,
        "grid_export_energy_kwh": grid_export,
        "pv_available_energy_kwh": pv_available,
        "pv_self_consumption_rate": pv_used / pv_available if pv_available > 0 else 0.0,
        "battery_throughput_kwh": battery_throughput,
    }
