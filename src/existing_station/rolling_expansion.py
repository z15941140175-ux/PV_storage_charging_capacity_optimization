"""Explainable rolling expansion decision helpers."""

from __future__ import annotations

from itertools import product
from math import ceil

import pandas as pd

from src.existing_station.schemas import CostParams, ExistingStationConfig, ExpansionCandidate


def capital_recovery_factor(discount_rate: float, lifetime_year: int) -> float:
    """Convert upfront investment to equivalent annual cost."""
    if lifetime_year <= 0:
        raise ValueError("project lifetime must be positive.")
    if abs(discount_rate) < 1e-12:
        return 1.0 / lifetime_year
    numerator = discount_rate * (1.0 + discount_rate) ** lifetime_year
    denominator = (1.0 + discount_rate) ** lifetime_year - 1.0
    return numerator / denominator


def default_expansion_candidates(station: ExistingStationConfig) -> list[ExpansionCandidate]:
    """Generate a compact candidate grid for first-stage expansion screening."""
    charger_options = [0, 1, 2, 4]
    pv_step = max(round(station.existing_pv_capacity_kw * 0.2 / 50.0) * 50.0, 50.0)
    pv_options = [0.0, pv_step, 2.0 * pv_step]
    battery_options = [(0.0, 0.0), (200.0, 100.0), (400.0, 200.0)]
    grid_options = [0.0, 100.0, 200.0, 400.0]

    candidates: list[ExpansionCandidate] = []
    for add_charger_num, add_pv_kw, (add_battery_kwh, add_battery_kw), add_grid_kw in product(
        charger_options, pv_options, battery_options, grid_options
    ):
        candidates.append(
            ExpansionCandidate(
                scheme_name="baseline_grid",
                add_charger_num=int(add_charger_num),
                add_pv_capacity_kw=float(add_pv_kw),
                add_battery_capacity_kwh=float(add_battery_kwh),
                add_battery_power_kw=float(add_battery_kw),
                add_grid_capacity_kw=float(add_grid_kw),
            )
        )
    return candidates


def expansion_capex(candidate: ExpansionCandidate, costs: CostParams) -> float:
    """Calculate upfront investment for one expansion candidate."""
    return (
        candidate.add_charger_num * costs.charger_capex_per_unit
        + candidate.add_pv_capacity_kw * costs.pv_capex_per_kw
        + candidate.add_battery_capacity_kwh * costs.battery_capex_per_kwh
        + candidate.add_battery_power_kw * costs.battery_capex_per_kw
        + candidate.add_grid_capacity_kw * costs.grid_expansion_cost_per_kw
    )


def score_expansion_candidate(
    station: ExistingStationConfig,
    candidate: ExpansionCandidate,
    forecast_peak_kw: float,
    costs: CostParams,
    target_charger_load_rate: float = 0.85,
    target_grid_load_rate: float = 0.90,
) -> dict[str, float | str]:
    """Score one candidate against a target future peak load."""
    charger_capacity_kw = station.charger_capacity_kw + candidate.add_charger_num * station.charger_power_kw
    grid_firm_capacity_kw = (
        station.transformer_capacity_kw
        + candidate.add_grid_capacity_kw
        + station.existing_battery_power_kw
        + candidate.add_battery_power_kw
    )
    charger_rate = forecast_peak_kw / charger_capacity_kw if charger_capacity_kw > 0 else float("inf")
    grid_rate = forecast_peak_kw / grid_firm_capacity_kw if grid_firm_capacity_kw > 0 else float("inf")
    feasible = charger_rate <= target_charger_load_rate and grid_rate <= target_grid_load_rate
    capex = expansion_capex(candidate, costs)
    annualized_cost = capex * capital_recovery_factor(costs.discount_rate, costs.project_lifetime_year)
    return {
        "scheme_name": candidate.scheme_name,
        "add_charger_num": candidate.add_charger_num,
        "add_pv_capacity_kw": candidate.add_pv_capacity_kw,
        "add_battery_capacity_kwh": candidate.add_battery_capacity_kwh,
        "add_battery_power_kw": candidate.add_battery_power_kw,
        "add_grid_capacity_kw": candidate.add_grid_capacity_kw,
        "forecast_peak_kw": forecast_peak_kw,
        "charger_capacity_after_kw": charger_capacity_kw,
        "grid_firm_capacity_after_kw": grid_firm_capacity_kw,
        "charger_load_rate_after": charger_rate,
        "grid_load_rate_after": grid_rate,
        "is_feasible": float(feasible),
        "capex": capex,
        "annualized_capex": annualized_cost,
    }


def rank_expansion_candidates(
    station: ExistingStationConfig,
    forecast_peak_kw: float,
    costs: CostParams,
    candidates: list[ExpansionCandidate] | None = None,
) -> pd.DataFrame:
    """Rank candidates by feasibility first and then annualized investment."""
    candidate_list = candidates or default_expansion_candidates(station)
    rows = [score_expansion_candidate(station, candidate, forecast_peak_kw, costs) for candidate in candidate_list]
    table = pd.DataFrame(rows)
    return table.sort_values(["is_feasible", "annualized_capex"], ascending=[False, True]).reset_index(drop=True)


def annual_peak_targets(forecast: pd.DataFrame, horizon_years: int = 3) -> pd.DataFrame:
    """Convert monthly peak forecast to annual phased peak targets."""
    forecast_frame = forecast.copy()
    forecast_frame["period"] = pd.to_datetime(forecast_frame["period"])
    first_year = int(forecast_frame["period"].dt.year.min())
    targets = (
        forecast_frame.assign(year=forecast_frame["period"].dt.year)
        .groupby("year")["daily_peak_load_kw"]
        .max()
        .head(horizon_years)
        .reset_index()
        .rename(columns={"daily_peak_load_kw": "target_peak_kw"})
    )
    if targets.empty:
        raise ValueError("forecast must contain at least one target period.")
    missing_years = horizon_years - len(targets)
    if missing_years > 0:
        last_peak = float(targets["target_peak_kw"].iloc[-1])
        extra = pd.DataFrame(
            {
                "year": [first_year + len(targets) + i for i in range(missing_years)],
                "target_peak_kw": [last_peak] * missing_years,
            }
        )
        targets = pd.concat([targets, extra], ignore_index=True)
    return targets


def make_phase_recommendations(
    station: ExistingStationConfig,
    forecast: pd.DataFrame,
    costs: CostParams,
    horizon_years: int = 3,
) -> pd.DataFrame:
    """Select the least-cost feasible expansion candidate for each future phase."""
    recommendations = []
    for target in annual_peak_targets(forecast, horizon_years=horizon_years).itertuples(index=False):
        ranked = rank_expansion_candidates(station, float(target.target_peak_kw), costs)
        feasible = ranked[ranked["is_feasible"] > 0.5]
        selected = feasible.iloc[0] if not feasible.empty else ranked.iloc[0]
        required_chargers = max(
            ceil(max(float(target.target_peak_kw) / 0.85 - station.charger_capacity_kw, 0.0) / station.charger_power_kw),
            0,
        )
        record = selected.to_dict()
        record["phase_year"] = int(target.year)
        record["minimum_charger_units_by_formula"] = int(required_chargers)
        recommendations.append(record)
    columns = ["phase_year"] + [column for column in recommendations[0] if column != "phase_year"]
    return pd.DataFrame(recommendations)[columns]
