"""Generate and score phased expansion candidates."""

from __future__ import annotations

from itertools import product
from typing import Any

from src.existing_station.schemas import ExpansionCandidate


def generate_expansion_candidates(config: dict[str, Any]) -> list[ExpansionCandidate]:
    """Create expansion candidates from the configured scheme grid."""
    schemes = config["expansion"]["schemes"]
    candidates: list[ExpansionCandidate] = []
    for scheme_name, options in schemes.items():
        keys = list(options)
        values = [options[key] for key in keys]
        for combination in product(*values):
            payload = dict(zip(keys, combination, strict=True))
            candidates.append(
                ExpansionCandidate(
                    scheme_name=scheme_name,
                    add_pv_capacity_kw=float(payload.get("add_pv_capacity_kw", 0.0)),
                    add_battery_capacity_kwh=float(payload.get("add_battery_capacity_kwh", 0.0)),
                    add_battery_power_kw=float(payload.get("add_battery_power_kw", 0.0)),
                    add_charger_num=int(payload.get("add_charger_num", 0)),
                    add_grid_capacity_kw=float(payload.get("add_grid_capacity_kw", 0.0)),
                )
            )
    return candidates


def estimate_incremental_capex(candidate: ExpansionCandidate, economics: dict[str, float]) -> float:
    """Estimate upfront investment cost for a candidate expansion."""
    return (
        candidate.add_pv_capacity_kw * economics["pv_cost_per_kw"]
        + candidate.add_battery_capacity_kwh * economics["battery_energy_cost_per_kwh"]
        + candidate.add_battery_power_kw * economics["battery_power_cost_per_kw"]
        + candidate.add_charger_num * economics["charger_cost_per_unit"]
        + candidate.add_grid_capacity_kw * economics.get("grid_expansion_cost_per_kw", 0.0)
    )
