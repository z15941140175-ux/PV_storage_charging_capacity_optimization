"""Data loading utilities for baseline PV-storage-EV optimization."""

from pathlib import Path
from typing import Any

import pandas as pd
import yaml


REQUIRED_PROFILE_COLUMNS = {
    "time_step",
    "hour",
    "ev_load_kw",
    "pv_unit_output_kw_per_kw",
    "purchase_price_yuan_per_kwh",
    "sell_price_yuan_per_kwh",
}


def load_params(path: str | Path) -> dict[str, Any]:
    """Load model and economic parameters from a YAML file."""
    with Path(path).open("r", encoding="utf-8") as file:
        params = yaml.safe_load(file)
    if not isinstance(params, dict):
        raise ValueError("Parameter file must contain a YAML mapping.")
    return params


def load_time_series(path: str | Path, expected_steps: int = 96) -> pd.DataFrame:
    """Load and validate one-day time-series inputs.

    Parameters
    ----------
    path:
        CSV file containing EV load, unit PV output, and prices.
    expected_steps:
        Required number of time steps. Baseline uses 96 points at 15 minutes.
    """
    data = pd.read_csv(path)
    missing = REQUIRED_PROFILE_COLUMNS.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required profile columns: {sorted(missing)}")
    if len(data) != expected_steps:
        raise ValueError(f"Expected {expected_steps} time steps, got {len(data)}.")
    if data[list(REQUIRED_PROFILE_COLUMNS)].isna().any().any():
        raise ValueError("Time-series input contains missing values.")
    return data.sort_values("time_step").reset_index(drop=True)
