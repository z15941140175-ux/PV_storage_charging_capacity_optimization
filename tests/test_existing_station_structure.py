"""Smoke tests for existing-station assessment structure."""

from src.existing_station.config_loader import parse_station_config
from src.existing_station.expansion_scenarios import generate_expansion_candidates


def test_parse_station_config() -> None:
    """Station capacity config should expose aggregate charger capacity."""
    config = {
        "station": {
            "station_id": "station_a",
            "pv_capacity_kw": 100,
            "battery_capacity_kwh": 200,
            "battery_power_kw": 50,
            "charger_num": 4,
            "charger_power_per_unit_kw": 60,
            "grid_connection_capacity_kw": 300,
        }
    }
    station = parse_station_config(config)
    assert station.charger_capacity_kw == 240


def test_generate_expansion_candidates() -> None:
    """Expansion grids should become explicit candidate objects."""
    config = {
        "expansion": {
            "schemes": {
                "charger_only": {
                    "add_charger_num": [2, 4],
                }
            }
        }
    }
    candidates = generate_expansion_candidates(config)
    assert len(candidates) == 2
    assert candidates[0].scheme_name == "charger_only"
