"""Run deterministic baseline capacity optimization and save outputs."""

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.generate_sample_data import build_sample_profiles
from src.data_loader import load_params, load_time_series
from src.optimizer import optimize_capacity


def ensure_sample_data(data_path: Path) -> None:
    """Create sample data if the expected CSV does not exist."""
    if not data_path.exists():
        data_path.parent.mkdir(parents=True, exist_ok=True)
        build_sample_profiles().to_csv(data_path, index=False)


def save_soc_plot(dispatch: pd.DataFrame, output_path: Path) -> None:
    """Save SOC curve figure."""
    plt.figure(figsize=(10, 4))
    plt.plot(dispatch["hour"], dispatch["soc_kwh"], label="SOC", color="#2b6cb0", linewidth=2)
    plt.xlabel("Hour")
    plt.ylabel("SOC (kWh)")
    plt.title("Battery SOC Curve")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def save_power_balance_plot(dispatch: pd.DataFrame, output_path: Path) -> None:
    """Save stacked power balance figure."""
    hour = dispatch["hour"]
    plt.figure(figsize=(12, 5))
    plt.stackplot(
        hour,
        dispatch["pv_to_load_kw"],
        dispatch["battery_discharge_kw"],
        dispatch["grid_import_kw"],
        labels=["PV to load", "Battery discharge", "Grid import"],
        colors=["#f6ad55", "#48bb78", "#4299e1"],
        alpha=0.85,
    )
    plt.plot(hour, dispatch["served_load_kw"], label="Served EV load", color="#1a202c", linewidth=1.6)
    plt.plot(hour, dispatch["ev_load_kw"], label="Original EV demand", color="#e53e3e", linestyle="--", linewidth=1.2)
    plt.xlabel("Hour")
    plt.ylabel("Power (kW)")
    plt.title("Power Balance")
    plt.grid(True, alpha=0.25)
    plt.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def main() -> None:
    """Execute the baseline experiment."""
    config_path = PROJECT_ROOT / "config" / "params.yaml"
    data_path = PROJECT_ROOT / "data" / "raw" / "sample_day_profiles.csv"
    output_dir = PROJECT_ROOT / "results" / "outputs"
    figure_dir = PROJECT_ROOT / "results" / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    params = load_params(config_path)
    ensure_sample_data(data_path)
    profiles = load_time_series(data_path, expected_steps=params["time"]["steps_per_day"])

    result = optimize_capacity(profiles, params)
    capacity = result["capacity"]
    metrics = result["metrics"]
    dispatch = result["dispatch"]

    dispatch.to_csv(output_dir / "baseline_dispatch.csv", index=False)
    pd.DataFrame(
        [
            {
                "pv_capacity_kw": capacity.pv_capacity_kw,
                "battery_capacity_kwh": capacity.battery_capacity_kwh,
                "battery_power_kw": capacity.battery_power_kw,
                "charger_num": capacity.charger_num,
                **metrics,
            }
        ]
    ).to_csv(output_dir / "baseline_summary.csv", index=False)

    save_soc_plot(dispatch, figure_dir / "baseline_soc_curve.png")
    save_power_balance_plot(dispatch, figure_dir / "baseline_power_balance.png")

    print("Best capacity configuration")
    print(f"  PV capacity: {capacity.pv_capacity_kw:.2f} kW")
    print(f"  Battery capacity: {capacity.battery_capacity_kwh:.2f} kWh")
    print(f"  Battery power: {capacity.battery_power_kw:.2f} kW")
    print(f"  Charger number: {capacity.charger_num}")
    print(f"Annual total cost: {metrics['annual_total_cost']:.2f} yuan/year")
    print(f"PV curtailment rate: {metrics['pv_curtailment_rate']:.4%}")
    print(f"Unmet load rate: {metrics['unmet_load_rate']:.4%}")
    print(f"Dispatch saved to {output_dir / 'baseline_dispatch.csv'}")
    print(f"Figures saved to {figure_dir}")


if __name__ == "__main__":
    main()
