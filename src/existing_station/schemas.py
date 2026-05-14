"""Shared data structures for existing-station assessment."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ExistingStationConfig:
    """Installed capacity of an existing PV-storage-EV station."""

    station_id: str = "existing_station"
    existing_charger_num: int = 0
    charger_power_kw: float = 0.0
    gun_num: int = 0
    transformer_capacity_kw: float = 0.0
    total_charger_power_kw: float = 0.0
    existing_pv_capacity_kw: float = 0.0
    pv_ac_max_output_kw: float = 0.0
    existing_battery_capacity_kwh: float = 0.0
    existing_battery_power_kw: float = 0.0
    battery_soc_min: float = 0.1
    battery_soc_max: float = 0.9
    battery_eta_charge: float = 0.95
    battery_eta_discharge: float = 0.95

    @property
    def charger_capacity_kw(self) -> float:
        """Return aggregate rated charging power."""
        if self.total_charger_power_kw > 0:
            return self.total_charger_power_kw
        return max(self.existing_charger_num, 0) * max(self.charger_power_kw, 0.0)

    @property
    def pv_capacity_kw(self) -> float:
        """Return installed PV capacity using the legacy attribute name."""
        return self.existing_pv_capacity_kw

    @property
    def battery_capacity_kwh(self) -> float:
        """Return installed battery energy capacity using the legacy attribute name."""
        return self.existing_battery_capacity_kwh

    @property
    def battery_power_kw(self) -> float:
        """Return installed battery power using the legacy attribute name."""
        return self.existing_battery_power_kw

    @property
    def charger_num(self) -> int:
        """Return installed charger count using the legacy attribute name."""
        return self.existing_charger_num

    @property
    def charger_power_per_unit_kw(self) -> float:
        """Return charger rated power using the legacy attribute name."""
        return self.charger_power_kw

    @property
    def grid_connection_capacity_kw(self) -> float:
        """Return transformer capacity using the legacy attribute name."""
        return self.transformer_capacity_kw


@dataclass(frozen=True)
class CostParams:
    """Economic parameters used by the explainable baseline."""

    charger_capex_per_unit: float
    pv_capex_per_kw: float
    battery_capex_per_kwh: float
    battery_capex_per_kw: float
    grid_expansion_cost_per_kw: float
    operation_maintenance_cost: float
    discount_rate: float
    project_lifetime_year: int


@dataclass(frozen=True)
class ExpansionCandidate:
    """Incremental capacity option for a phased expansion decision."""

    scheme_name: str
    add_pv_capacity_kw: float = 0.0
    add_battery_capacity_kwh: float = 0.0
    add_battery_power_kw: float = 0.0
    add_charger_num: int = 0
    add_grid_capacity_kw: float = 0.0
