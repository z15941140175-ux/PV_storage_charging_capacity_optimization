"""Tests for the first-stage existing-station baseline modules."""

from __future__ import annotations

import pandas as pd

from src.existing_station.config_loader import parse_cost_params, parse_station_config
from src.existing_station.pv_loader import align_pv_to_load
from src.existing_station.rolling_expansion import rank_expansion_candidates
from src.existing_station.storage_dispatch import simulate_existing_station_dispatch
from src.existing_station.tariffs import build_price_series


def test_new_station_config_fields_are_parsed() -> None:
    """New station_config.yaml-style fields should map to capacity properties."""
    station = parse_station_config(
        {
            "existing_charger_num": 8,
            "charger_power_kw": 60,
            "gun_num": 16,
            "transformer_capacity_kw": 600,
            "existing_pv_capacity_kw": 500,
            "existing_battery_capacity_kwh": 800,
            "existing_battery_power_kw": 250,
            "battery_soc_min": 0.1,
            "battery_soc_max": 0.9,
            "battery_eta_charge": 0.95,
            "battery_eta_discharge": 0.95,
        }
    )
    assert station.charger_capacity_kw == 480
    assert station.grid_connection_capacity_kw == 600
    assert station.battery_capacity_kwh == 800


def test_dispatch_respects_transformer_limit() -> None:
    """Rule-based dispatch should not import more than transformer capacity."""
    station = parse_station_config(
        {
            "existing_charger_num": 2,
            "charger_power_kw": 60,
            "gun_num": 4,
            "transformer_capacity_kw": 80,
            "existing_pv_capacity_kw": 0,
            "existing_battery_capacity_kwh": 100,
            "existing_battery_power_kw": 50,
            "battery_soc_min": 0.1,
            "battery_soc_max": 0.9,
            "battery_eta_charge": 0.95,
            "battery_eta_discharge": 0.95,
        }
    )
    timestamps = pd.date_range("2025-01-01", periods=4, freq="15min")
    load_curve = pd.DataFrame({"timestamp": timestamps, "load_kw": [120.0, 120.0, 120.0, 120.0]})
    pv_curve = pd.DataFrame({"timestamp": timestamps, "pv_available_kw": [0.0, 0.0, 0.0, 0.0]})
    price_series = pd.DataFrame(
        {
            "timestamp": timestamps,
            "period_type": ["peak"] * 4,
            "buy_price": [1.0] * 4,
            "sell_price": [0.3] * 4,
            "service_price": [0.45] * 4,
        }
    )
    dispatch = simulate_existing_station_dispatch(load_curve, pv_curve, price_series, station)
    assert (dispatch["grid_import_kw"] <= 80.0 + 1e-9).all()
    assert (dispatch["unmet_load_kw"] >= 0.0).all()


def test_pv_alignment_uses_time_of_day() -> None:
    """Typical PV profile should be reusable across historical load dates."""
    load_curve = pd.DataFrame({"timestamp": pd.to_datetime(["2025-02-01 12:00", "2025-02-02 00:00"])})
    pv_profile = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2025-01-01 00:00", "2025-01-01 12:00"]),
            "pv_unit_power": [0.0, 0.8],
        }
    )
    aligned = align_pv_to_load(load_curve, pv_profile, pv_capacity_kw=500)
    assert aligned.loc[0, "pv_available_kw"] == 400
    assert aligned.loc[1, "pv_available_kw"] == 0


def test_price_series_uses_default_period_mapping() -> None:
    """Price expansion should map timestamps to valley, flat, and peak rows."""
    timestamps = pd.to_datetime(["2025-01-01 01:00", "2025-01-01 08:00", "2025-01-01 19:00"])
    price_table = pd.DataFrame(
        {
            "period_type": ["valley", "flat", "peak"],
            "buy_price": [0.3, 0.6, 1.0],
            "sell_price": [0.2, 0.25, 0.3],
            "service_price": [0.45, 0.45, 0.45],
        }
    )
    series = build_price_series(pd.Series(timestamps), price_table)
    assert series["buy_price"].tolist() == [0.3, 1.0, 0.6]


def test_candidate_ranking_returns_feasible_first() -> None:
    """Expansion screening should rank feasible candidates ahead of infeasible ones."""
    station = parse_station_config(
        {
            "existing_charger_num": 2,
            "charger_power_kw": 60,
            "gun_num": 4,
            "transformer_capacity_kw": 100,
            "existing_pv_capacity_kw": 100,
            "existing_battery_capacity_kwh": 0,
            "existing_battery_power_kw": 0,
            "battery_soc_min": 0.1,
            "battery_soc_max": 0.9,
            "battery_eta_charge": 0.95,
            "battery_eta_discharge": 0.95,
        }
    )
    costs = parse_cost_params(
        {
            "charger_capex_per_unit": 1,
            "pv_capex_per_kw": 1,
            "battery_capex_per_kwh": 1,
            "battery_capex_per_kw": 1,
            "grid_expansion_cost_per_kw": 1,
            "operation_maintenance_cost": 0,
            "discount_rate": 0.08,
            "project_lifetime_year": 15,
        }
    )
    ranked = rank_expansion_candidates(station, forecast_peak_kw=180, costs=costs)
    assert ranked.iloc[0]["is_feasible"] == 1.0
