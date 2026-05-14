"""Basic dispatch feasibility tests for the deterministic baseline."""

from pathlib import Path
import sys

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.generate_sample_data import build_sample_profiles
from src.component_models import CapacityConfig
from src.dispatch_simulator import check_power_balance, simulate_dispatch


@pytest.fixture()
def params() -> dict:
    """Return compact test parameters consistent with config/params.yaml."""
    return {
        "time": {
            "steps_per_day": 96,
            "delta_t_hours": 0.25,
            "days_per_year": 365,
        },
        "battery": {
            "charge_efficiency": 0.95,
            "discharge_efficiency": 0.95,
            "soc_min_fraction": 0.1,
            "soc_max_fraction": 0.9,
            "initial_soc_fraction": 0.5,
        },
        "charger": {
            "power_per_unit_kw": 60.0,
        },
    }


@pytest.fixture()
def dispatch_case(params: dict):
    """Simulate a representative 96-step capacity case for all tests."""
    profiles = build_sample_profiles(steps_per_day=96)
    capacity = CapacityConfig(
        pv_capacity_kw=350.0,
        battery_capacity_kwh=600.0,
        battery_power_kw=180.0,
        charger_num=6,
    )
    dispatch, metrics = simulate_dispatch(capacity, profiles, params)
    return capacity, dispatch, metrics


def test_soc_stays_within_bounds(dispatch_case):
    """SOC must stay inside configured lower and upper limits."""
    _, dispatch, metrics = dispatch_case
    assert (dispatch["soc_kwh"] >= metrics["soc_min_kwh"] - 1e-6).all()
    assert (dispatch["soc_kwh"] <= metrics["soc_max_kwh"] + 1e-6).all()


def test_battery_charge_and_discharge_do_not_exceed_power_limit(dispatch_case):
    """Battery charge/discharge power must not exceed installed battery power."""
    capacity, dispatch, _ = dispatch_case
    assert (dispatch["battery_charge_kw"] <= capacity.battery_power_kw + 1e-6).all()
    assert (dispatch["battery_discharge_kw"] <= capacity.battery_power_kw + 1e-6).all()
    assert (dispatch["battery_charge_kw"] >= -1e-6).all()
    assert (dispatch["battery_discharge_kw"] >= -1e-6).all()


def test_grid_battery_and_pv_supply_served_load(dispatch_case):
    """Grid import, battery discharge, and PV-to-load must satisfy served load."""
    _, dispatch, _ = dispatch_case
    supply_kw = (
        dispatch["grid_import_kw"]
        + dispatch["battery_discharge_kw"]
        + dispatch["pv_to_load_kw"]
    )
    assert np.allclose(supply_kw, dispatch["served_load_kw"], atol=1e-6)
    assert check_power_balance(dispatch)


def test_pv_curtailment_is_non_negative(dispatch_case):
    """PV curtailment should never be negative."""
    _, dispatch, _ = dispatch_case
    assert (dispatch["pv_curtail_kw"] >= -1e-6).all()


def test_unmet_load_is_non_negative(dispatch_case):
    """Unmet charging load should never be negative."""
    _, dispatch, _ = dispatch_case
    assert (dispatch["unmet_load_kw"] >= -1e-6).all()


def test_all_dispatch_variables_have_96_steps(dispatch_case):
    """When input has 96 time steps, every dispatch variable must have length 96."""
    _, dispatch, _ = dispatch_case
    expected_length = 96
    running_variables = [
        "ev_load_kw",
        "served_load_kw",
        "unmet_load_kw",
        "pv_available_kw",
        "pv_to_load_kw",
        "pv_used_kw",
        "pv_curtail_kw",
        "battery_charge_kw",
        "battery_discharge_kw",
        "soc_kwh",
        "grid_import_kw",
        "grid_export_kw",
    ]
    assert len(dispatch) == expected_length
    for column in running_variables:
        assert column in dispatch.columns
        assert len(dispatch[column]) == expected_length
