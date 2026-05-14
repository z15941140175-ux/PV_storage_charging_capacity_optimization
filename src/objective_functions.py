"""Objective functions for capacity optimization."""

from __future__ import annotations

import pandas as pd

from src.component_models import CapacityConfig, annualized_capacity_cost
from src.dispatch_simulator import simulate_dispatch


def annual_operating_cost(dispatch: pd.DataFrame, params: dict) -> dict[str, float]:
    """Calculate annualized operating cost components from one-day dispatch."""
    time = params["time"]
    eco = params["economics"]
    dt = time["delta_t_hours"]
    days = time["days_per_year"]

    daily_purchase_cost = (
        dispatch["grid_import_kw"] * dispatch["purchase_price_yuan_per_kwh"] * dt
    ).sum()
    daily_sale_revenue = (
        dispatch["grid_export_kw"] * dispatch["sell_price_yuan_per_kwh"] * dt
    ).sum()
    daily_unmet_penalty = (
        dispatch["unmet_load_kw"] * eco["unmet_load_penalty_per_kwh"] * dt
    ).sum()
    daily_curtailment_penalty = (
        dispatch["pv_curtail_kw"] * eco["curtailment_penalty_per_kwh"] * dt
    ).sum()

    return {
        "annual_grid_purchase_cost": float(daily_purchase_cost * days),
        "annual_grid_sale_revenue": float(daily_sale_revenue * days),
        "annual_unmet_load_penalty": float(daily_unmet_penalty * days),
        "annual_curtailment_penalty": float(daily_curtailment_penalty * days),
    }


def evaluate_capacity(
    capacity: CapacityConfig,
    profiles: pd.DataFrame,
    params: dict,
) -> tuple[float, dict[str, float], pd.DataFrame]:
    """Evaluate annual total cost and metrics for a candidate capacity."""
    dispatch, metrics = simulate_dispatch(capacity, profiles, params)
    capacity_cost = annualized_capacity_cost(capacity, params)
    operating = annual_operating_cost(dispatch, params)

    total_cost = (
        capacity_cost
        + operating["annual_grid_purchase_cost"]
        - operating["annual_grid_sale_revenue"]
        + operating["annual_unmet_load_penalty"]
        + operating["annual_curtailment_penalty"]
    )
    metrics = {
        **metrics,
        **operating,
        "annual_capacity_cost": float(capacity_cost),
        "annual_total_cost": float(total_cost),
    }
    return float(total_cost), metrics, dispatch
