"""Rule-based dispatch simulator for deterministic baseline operation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.component_models import CapacityConfig, charger_power_limit_kw, soc_bounds_kwh


def simulate_dispatch(
    capacity: CapacityConfig,
    profiles: pd.DataFrame,
    params: dict,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Simulate one-day microgrid operation for a fixed capacity configuration.

    Dispatch priority is:
    1. PV serves EV charging demand.
    2. Surplus PV charges the battery.
    3. Remaining surplus PV is sold to the grid when possible, otherwise curtailed.
    4. Battery discharges to cover deficits.
    5. Remaining served load is purchased from the grid.

    Charging pile shortage is represented as unmet load before energy dispatch.
    """
    dt = params["time"]["delta_t_hours"]
    battery = params["battery"]
    charger = params["charger"]

    charge_eff = battery["charge_efficiency"]
    discharge_eff = battery["discharge_efficiency"]
    soc_min, soc_max, soc = soc_bounds_kwh(capacity.battery_capacity_kwh, battery)
    charger_limit = charger_power_limit_kw(capacity.charger_num, charger["power_per_unit_kw"])

    rows: list[dict[str, float]] = []
    for _, row in profiles.iterrows():
        ev_demand_kw = max(float(row["ev_load_kw"]), 0.0)
        served_load_kw = min(ev_demand_kw, charger_limit)
        unmet_load_kw = max(ev_demand_kw - served_load_kw, 0.0)
        pv_available_kw = max(float(row["pv_unit_output_kw_per_kw"]), 0.0) * capacity.pv_capacity_kw

        pv_to_load_kw = min(pv_available_kw, served_load_kw)
        remaining_load_kw = served_load_kw - pv_to_load_kw
        pv_surplus_kw = pv_available_kw - pv_to_load_kw

        max_charge_by_power_kw = max(capacity.battery_power_kw, 0.0)
        max_charge_by_soc_kw = max((soc_max - soc) / (dt * charge_eff), 0.0) if charge_eff > 0 else 0.0
        battery_charge_kw = min(pv_surplus_kw, max_charge_by_power_kw, max_charge_by_soc_kw)
        soc += battery_charge_kw * dt * charge_eff
        pv_after_charge_kw = pv_surplus_kw - battery_charge_kw

        max_discharge_by_power_kw = max(capacity.battery_power_kw, 0.0)
        max_discharge_by_soc_kw = max((soc - soc_min) * discharge_eff / dt, 0.0)
        battery_discharge_kw = min(remaining_load_kw, max_discharge_by_power_kw, max_discharge_by_soc_kw)
        soc -= battery_discharge_kw * dt / discharge_eff if discharge_eff > 0 else 0.0
        remaining_load_kw -= battery_discharge_kw

        grid_import_kw = max(remaining_load_kw, 0.0)
        grid_export_kw = max(pv_after_charge_kw, 0.0)
        pv_curtail_kw = 0.0
        pv_used_kw = pv_to_load_kw + battery_charge_kw + grid_export_kw

        rows.append(
            {
                "time_step": float(row["time_step"]),
                "hour": float(row["hour"]),
                "ev_load_kw": ev_demand_kw,
                "served_load_kw": served_load_kw,
                "unmet_load_kw": unmet_load_kw,
                "pv_available_kw": pv_available_kw,
                "pv_to_load_kw": pv_to_load_kw,
                "pv_used_kw": pv_used_kw,
                "pv_curtail_kw": pv_curtail_kw,
                "battery_charge_kw": battery_charge_kw,
                "battery_discharge_kw": battery_discharge_kw,
                "soc_kwh": min(max(soc, soc_min), soc_max),
                "grid_import_kw": grid_import_kw,
                "grid_export_kw": grid_export_kw,
                "purchase_price_yuan_per_kwh": float(row["purchase_price_yuan_per_kwh"]),
                "sell_price_yuan_per_kwh": float(row["sell_price_yuan_per_kwh"]),
            }
        )

    result = pd.DataFrame(rows)
    energy_load = (result["ev_load_kw"] * dt).sum()
    unmet_energy = (result["unmet_load_kw"] * dt).sum()
    pv_available_energy = (result["pv_available_kw"] * dt).sum()
    curtailed_energy = (result["pv_curtail_kw"] * dt).sum()

    metrics = {
        "unmet_load_rate": unmet_energy / energy_load if energy_load > 0 else 0.0,
        "pv_curtailment_rate": curtailed_energy / pv_available_energy if pv_available_energy > 0 else 0.0,
        "daily_grid_import_kwh": float((result["grid_import_kw"] * dt).sum()),
        "daily_grid_export_kwh": float((result["grid_export_kw"] * dt).sum()),
        "daily_unmet_load_kwh": float(unmet_energy),
        "daily_pv_curtail_kwh": float(curtailed_energy),
        "soc_min_kwh": float(soc_min),
        "soc_max_kwh": float(soc_max),
    }
    return result, metrics


def check_power_balance(dispatch: pd.DataFrame, atol: float = 1e-6) -> bool:
    """Return True when supplied power equals served load at every time step."""
    supply = dispatch["pv_to_load_kw"] + dispatch["battery_discharge_kw"] + dispatch["grid_import_kw"]
    return bool(np.allclose(supply, dispatch["served_load_kw"], atol=atol))
