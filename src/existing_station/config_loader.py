"""Configuration loading for existing-station assessment."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from src.existing_station.schemas import CostParams, ExistingStationConfig


def load_assessment_config(path: str | Path) -> dict[str, Any]:
    """Load the YAML configuration for an existing-station workflow."""
    with Path(path).open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError("Assessment configuration must be a YAML mapping.")
    return config


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """Load a generic YAML mapping from a project configuration file."""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(f"{config_path} must contain a YAML mapping.")
    return config


def parse_station_config(config: dict[str, Any]) -> ExistingStationConfig:
    """Build station capacity settings from new or legacy YAML fields."""
    station = config.get("station", config)
    return ExistingStationConfig(
        station_id=str(station.get("station_id", "existing_station")),
        existing_charger_num=int(station.get("existing_charger_num", station.get("charger_num", 0))),
        charger_power_kw=float(station.get("charger_power_kw", station.get("charger_power_per_unit_kw", 0.0))),
        gun_num=int(station.get("gun_num", station.get("charger_num", 0))),
        transformer_capacity_kw=float(
            station.get("transformer_capacity_kw", station.get("grid_connection_capacity_kw", 0.0))
        ),
        total_charger_power_kw=float(station.get("total_charger_power_kw", 0.0)),
        existing_pv_capacity_kw=float(station.get("existing_pv_capacity_kw", station.get("pv_capacity_kw", 0.0))),
        pv_ac_max_output_kw=float(station.get("pv_ac_max_output_kw", 0.0)),
        existing_battery_capacity_kwh=float(
            station.get("existing_battery_capacity_kwh", station.get("battery_capacity_kwh", 0.0))
        ),
        existing_battery_power_kw=float(
            station.get("existing_battery_power_kw", station.get("battery_power_kw", 0.0))
        ),
        battery_soc_min=float(station.get("battery_soc_min", 0.1)),
        battery_soc_max=float(station.get("battery_soc_max", 0.9)),
        battery_eta_charge=float(station.get("battery_eta_charge", 0.95)),
        battery_eta_discharge=float(station.get("battery_eta_discharge", 0.95)),
    )


def parse_cost_params(config: dict[str, Any]) -> CostParams:
    """Build cost parameters from the standalone cost YAML file."""
    costs = config.get("costs", config)
    return CostParams(
        charger_capex_per_unit=float(costs["charger_capex_per_unit"]),
        pv_capex_per_kw=float(costs["pv_capex_per_kw"]),
        battery_capex_per_kwh=float(costs["battery_capex_per_kwh"]),
        battery_capex_per_kw=float(costs["battery_capex_per_kw"]),
        grid_expansion_cost_per_kw=float(costs["grid_expansion_cost_per_kw"]),
        operation_maintenance_cost=float(costs["operation_maintenance_cost"]),
        discount_rate=float(costs["discount_rate"]),
        project_lifetime_year=int(costs["project_lifetime_year"]),
    )
