"""PV profile loading and alignment helpers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


PV_POWER_ALIASES = ["pv_unit_power", "pv_unit_kw", "pv_unit_output_kw_per_kw"]


def load_pv_profile(path: str | Path) -> pd.DataFrame:
    """Load a unit-kW PV output profile from CSV."""
    profile = pd.read_csv(Path(path))
    if "timestamp" not in profile.columns:
        raise ValueError("Missing required PV column: timestamp")
    power_column = next((column for column in PV_POWER_ALIASES if column in profile.columns), None)
    if power_column is None:
        raise ValueError(f"Missing required PV power column, expected one of: {PV_POWER_ALIASES}")
    profile = profile.copy()
    profile["timestamp"] = pd.to_datetime(profile["timestamp"])
    profile["pv_unit_power"] = pd.to_numeric(profile[power_column], errors="coerce")
    if profile["pv_unit_power"].isna().any():
        raise ValueError("pv_unit_power must be numeric.")
    return profile[["timestamp", "pv_unit_power"]].sort_values("timestamp").reset_index(drop=True)


def align_pv_to_load(
    load_curve: pd.DataFrame,
    pv_profile: pd.DataFrame,
    pv_capacity_kw: float,
    pv_ac_max_output_kw: float = 0.0,
) -> pd.DataFrame:
    """Align typical PV unit output to load timestamps and scale by PV capacity."""
    load = load_curve[["timestamp"]].copy()
    load["timestamp"] = pd.to_datetime(load["timestamp"])

    pv = pv_profile.copy()
    pv["time_key"] = pv["timestamp"].dt.strftime("%H:%M")
    typical = pv.groupby("time_key")["pv_unit_power"].mean()

    load["time_key"] = load["timestamp"].dt.strftime("%H:%M")
    load["pv_unit_power"] = load["time_key"].map(typical).fillna(0.0)
    load["pv_available_kw"] = load["pv_unit_power"].clip(lower=0.0) * max(pv_capacity_kw, 0.0)
    if pv_ac_max_output_kw > 0:
        load["pv_available_kw"] = load["pv_available_kw"].clip(upper=pv_ac_max_output_kw)
    return load[["timestamp", "pv_unit_power", "pv_available_kw"]]
