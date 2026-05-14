"""Skeleton entry point for existing-station assessment.

This script intentionally wires only the early workflow. Detailed expansion
simulation and economic ranking should live in src/existing_station modules.
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.existing_station.config_loader import load_assessment_config, parse_station_config
from src.existing_station.expansion_scenarios import generate_expansion_candidates


def main() -> None:
    """Load the new workflow configuration and report available schemes."""
    config = load_assessment_config(PROJECT_ROOT / "config" / "existing_station_assessment.yaml")
    station = parse_station_config(config)
    candidates = generate_expansion_candidates(config)
    print(f"Loaded existing station: {station.station_id}")
    print(f"Current charger capacity: {station.charger_capacity_kw:.1f} kW")
    print(f"Expansion candidates configured: {len(candidates)}")


if __name__ == "__main__":
    main()
