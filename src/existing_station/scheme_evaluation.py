"""Candidate expansion scheme generation and scoring."""

from __future__ import annotations

import pandas as pd

from src.existing_station.rolling_expansion import capital_recovery_factor
from src.existing_station.schemas import CostParams, ExistingStationConfig, ExpansionCandidate
from src.existing_station.storage_dispatch import (
    calculate_dispatch_economics,
    calculate_operation_metrics,
    simulate_existing_station_dispatch,
)


def fixed_candidate_schemes() -> list[ExpansionCandidate]:
    """Return the seven candidate schemes requested for the first baseline."""
    return [
        ExpansionCandidate("A_no_expansion"),
        ExpansionCandidate("B_add_2_chargers", add_charger_num=2),
        ExpansionCandidate("C_add_4_chargers", add_charger_num=4),
        ExpansionCandidate(
            "D_add_2_chargers_250kwh_storage",
            add_charger_num=2,
            add_battery_capacity_kwh=250.0,
            add_battery_power_kw=125.0,
        ),
        ExpansionCandidate(
            "E_add_2_chargers_500kwh_storage",
            add_charger_num=2,
            add_battery_capacity_kwh=500.0,
            add_battery_power_kw=250.0,
        ),
        ExpansionCandidate(
            "F_add_100kw_pv_500kwh_storage",
            add_pv_capacity_kw=100.0,
            add_battery_capacity_kwh=500.0,
            add_battery_power_kw=250.0,
        ),
        ExpansionCandidate(
            "G_add_2_chargers_100kw_pv_500kwh_storage",
            add_charger_num=2,
            add_pv_capacity_kw=100.0,
            add_battery_capacity_kwh=500.0,
            add_battery_power_kw=250.0,
        ),
    ]


def apply_candidate(station: ExistingStationConfig, candidate: ExpansionCandidate) -> ExistingStationConfig:
    """Create a station configuration after applying one expansion candidate."""
    return ExistingStationConfig(
        station_id=station.station_id,
        existing_charger_num=station.existing_charger_num + candidate.add_charger_num,
        charger_power_kw=station.charger_power_kw,
        gun_num=station.gun_num + candidate.add_charger_num * 2,
        transformer_capacity_kw=station.transformer_capacity_kw + candidate.add_grid_capacity_kw,
        total_charger_power_kw=station.charger_capacity_kw + candidate.add_charger_num * station.charger_power_kw,
        existing_pv_capacity_kw=station.existing_pv_capacity_kw + candidate.add_pv_capacity_kw,
        pv_ac_max_output_kw=station.pv_ac_max_output_kw + candidate.add_pv_capacity_kw
        if station.pv_ac_max_output_kw > 0
        else 0.0,
        existing_battery_capacity_kwh=station.existing_battery_capacity_kwh + candidate.add_battery_capacity_kwh,
        existing_battery_power_kw=station.existing_battery_power_kw + candidate.add_battery_power_kw,
        battery_soc_min=station.battery_soc_min,
        battery_soc_max=station.battery_soc_max,
        battery_eta_charge=station.battery_eta_charge,
        battery_eta_discharge=station.battery_eta_discharge,
    )


def candidate_capex(candidate: ExpansionCandidate, costs: CostParams) -> float:
    """Calculate investment cost for one fixed expansion scheme."""
    return (
        candidate.add_charger_num * costs.charger_capex_per_unit
        + candidate.add_pv_capacity_kw * costs.pv_capex_per_kw
        + candidate.add_battery_capacity_kwh * costs.battery_capex_per_kwh
        + candidate.add_battery_power_kw * costs.battery_capex_per_kw
        + candidate.add_grid_capacity_kw * costs.grid_expansion_cost_per_kw
    )


def evaluate_expansion_schemes(
    load_curve: pd.DataFrame,
    pv_profile: pd.DataFrame,
    price_series: pd.DataFrame,
    station: ExistingStationConfig,
    costs: CostParams,
    resolution: str = "15min",
) -> pd.DataFrame:
    """Evaluate fixed expansion schemes with dispatch and normalized scoring."""
    from src.existing_station.pv_loader import align_pv_to_load

    rows = []
    crf = capital_recovery_factor(costs.discount_rate, costs.project_lifetime_year)
    for candidate in fixed_candidate_schemes():
        expanded_station = apply_candidate(station, candidate)
        pv_curve = align_pv_to_load(
            load_curve,
            pv_profile,
            expanded_station.existing_pv_capacity_kw,
            expanded_station.pv_ac_max_output_kw,
        )
        dispatch = simulate_existing_station_dispatch(
            load_curve,
            pv_curve,
            price_series,
            expanded_station,
            resolution=resolution,
        )
        operation = calculate_operation_metrics(dispatch, resolution=resolution)
        economics = calculate_dispatch_economics(dispatch, costs.operation_maintenance_cost, resolution=resolution)
        capex = candidate_capex(candidate, costs)
        rows.append(
            {
                "scheme_id": candidate.scheme_name.split("_", 1)[0],
                "scheme_name": candidate.scheme_name,
                "add_charger_num": candidate.add_charger_num,
                "add_pv_capacity_kw": candidate.add_pv_capacity_kw,
                "add_battery_capacity_kwh": candidate.add_battery_capacity_kwh,
                "add_battery_power_kw": candidate.add_battery_power_kw,
                "investment_cost": capex,
                "annualized_investment_cost": capex * crf,
                "operation_cost": economics["energy_purchase_cost"]
                + economics["operation_maintenance_cost"]
                - economics["energy_sale_revenue"],
                "unserved_energy_rate": operation["unserved_energy_rate"],
                "pv_curtailment_rate": operation["pv_curtailment_rate"],
                "peak_grid_import_kw": operation["peak_grid_import_kw"],
            }
        )

    table = pd.DataFrame(rows)
    score_columns = [
        "annualized_investment_cost",
        "operation_cost",
        "unserved_energy_rate",
        "pv_curtailment_rate",
        "peak_grid_import_kw",
    ]
    weights = {
        "annualized_investment_cost": 0.25,
        "operation_cost": 0.20,
        "unserved_energy_rate": 0.25,
        "pv_curtailment_rate": 0.10,
        "peak_grid_import_kw": 0.20,
    }
    table["composite_score"] = 0.0
    for column in score_columns:
        min_value = float(table[column].min())
        max_value = float(table[column].max())
        if abs(max_value - min_value) < 1e-12:
            normalized = 0.0
        else:
            normalized = (table[column] - min_value) / (max_value - min_value)
        table["composite_score"] += weights[column] * normalized
    return table.sort_values("composite_score").reset_index(drop=True)
