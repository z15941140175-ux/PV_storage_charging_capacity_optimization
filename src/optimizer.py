"""Capacity optimizer for the deterministic baseline model."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

from src.component_models import CapacityConfig
from src.objective_functions import evaluate_capacity


def vector_to_capacity(x: np.ndarray) -> CapacityConfig:
    """Convert continuous optimizer vector into a valid capacity config."""
    return CapacityConfig(
        pv_capacity_kw=max(float(x[0]), 0.0),
        battery_capacity_kwh=max(float(x[1]), 0.0),
        battery_power_kw=max(float(x[2]), 0.0),
        charger_num=max(int(round(float(x[3]))), 1),
    )


def capacity_bounds(params: dict) -> list[tuple[float, float]]:
    """Build optimizer bounds from YAML parameters."""
    return [
        (params["pv"]["capacity_min_kw"], params["pv"]["capacity_max_kw"]),
        (params["battery"]["capacity_min_kwh"], params["battery"]["capacity_max_kwh"]),
        (params["battery"]["power_min_kw"], params["battery"]["power_max_kw"]),
        (params["charger"]["num_min"], params["charger"]["num_max"]),
    ]


def optimize_capacity(profiles: pd.DataFrame, params: dict) -> dict:
    """Search for the least-cost capacity configuration."""
    opt = params["optimizer"]

    def objective(x: np.ndarray) -> float:
        capacity = vector_to_capacity(x)
        total_cost, _, _ = evaluate_capacity(capacity, profiles, params)
        return total_cost

    result = differential_evolution(
        objective,
        bounds=capacity_bounds(params),
        seed=opt["random_seed"],
        maxiter=opt["maxiter"],
        popsize=opt["popsize"],
        polish=opt["polish"],
        updating="immediate",
        workers=1,
    )
    best_capacity = vector_to_capacity(result.x)
    best_cost, metrics, dispatch = evaluate_capacity(best_capacity, profiles, params)
    return {
        "capacity": best_capacity,
        "annual_total_cost": best_cost,
        "metrics": metrics,
        "dispatch": dispatch,
        "optimizer_result": result,
    }
