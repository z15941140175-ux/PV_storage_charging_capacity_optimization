"""Component-level helper models and cost calculations."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CapacityConfig:
    """Installed capacities used by dispatch simulation and objective evaluation."""

    pv_capacity_kw: float
    battery_capacity_kwh: float
    battery_power_kw: float
    charger_num: int


def capital_recovery_factor(discount_rate: float, lifetime_years: int) -> float:
    """Return the annuity factor used to annualize investment cost."""
    if lifetime_years <= 0:
        raise ValueError("lifetime_years must be positive.")
    if discount_rate == 0:
        return 1.0 / lifetime_years
    rate = discount_rate
    return rate * (1.0 + rate) ** lifetime_years / ((1.0 + rate) ** lifetime_years - 1.0)


def annualized_capital_cost(capex: float, discount_rate: float, lifetime_years: int) -> float:
    """Convert upfront capital expenditure into equivalent annual cost."""
    return capex * capital_recovery_factor(discount_rate, lifetime_years)


def charger_power_limit_kw(charger_num: int, charger_power_kw: float) -> float:
    """Compute aggregate charging pile service power limit."""
    return max(int(round(charger_num)), 0) * charger_power_kw


def soc_bounds_kwh(battery_capacity_kwh: float, battery_params: dict) -> tuple[float, float, float]:
    """Return minimum, maximum, and initial SOC in kWh."""
    soc_min = battery_capacity_kwh * battery_params["soc_min_fraction"]
    soc_max = battery_capacity_kwh * battery_params["soc_max_fraction"]
    initial_soc = battery_capacity_kwh * battery_params["initial_soc_fraction"]
    return soc_min, soc_max, min(max(initial_soc, soc_min), soc_max)


def annualized_capacity_cost(capacity: CapacityConfig, params: dict) -> float:
    """Calculate annualized investment and fixed O&M cost for all components."""
    eco = params["economics"]
    pv = params["pv"]
    battery = params["battery"]
    charger = params["charger"]
    discount_rate = eco["discount_rate"]

    pv_capex = capacity.pv_capacity_kw * eco["pv_cost_per_kw"]
    battery_capex = (
        capacity.battery_capacity_kwh * eco["battery_energy_cost_per_kwh"]
        + capacity.battery_power_kw * eco["battery_power_cost_per_kw"]
    )
    charger_capex = capacity.charger_num * eco["charger_cost_per_unit"]

    annualized = (
        annualized_capital_cost(pv_capex, discount_rate, eco.get("pv_lifetime_years", pv.get("lifetime_years", 20)))
        + annualized_capital_cost(
            battery_capex,
            discount_rate,
            eco.get("battery_lifetime_years", battery.get("lifetime_years", 10)),
        )
        + annualized_capital_cost(
            charger_capex,
            discount_rate,
            eco.get("charger_lifetime_years", charger.get("lifetime_years", 10)),
        )
    )
    fixed_om = eco["fixed_om_fraction"] * (pv_capex + battery_capex + charger_capex)
    return annualized + fixed_om
