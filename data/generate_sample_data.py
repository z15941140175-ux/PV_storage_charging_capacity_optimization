"""Generate one-day 96-step sample data for the baseline experiment."""

from pathlib import Path

import numpy as np
import pandas as pd


def build_sample_profiles(steps_per_day: int = 96) -> pd.DataFrame:
    """Create EV load, unit PV output, and time-of-use price profiles.

    The generated curves are deterministic and intentionally simple so that
    baseline optimization results are easy to inspect and reproduce.
    """
    if steps_per_day != 96:
        raise ValueError("The sample generator currently expects 96 steps per day.")

    step = np.arange(steps_per_day)
    hour = step / 4.0

    morning_peak = 90.0 * np.exp(-0.5 * ((hour - 8.5) / 1.8) ** 2)
    evening_peak = 220.0 * np.exp(-0.5 * ((hour - 18.5) / 2.4) ** 2)
    base_load = 25.0 + 10.0 * np.sin((hour - 6.0) / 24.0 * 2.0 * np.pi)
    ev_load_kw = np.maximum(base_load + morning_peak + evening_peak, 0.0)

    solar_shape = np.sin(np.pi * (hour - 6.0) / 12.0)
    pv_unit_output_kw_per_kw = np.clip(solar_shape, 0.0, None) ** 1.6

    purchase_price = np.full(steps_per_day, 0.55)
    purchase_price[(hour >= 10.0) & (hour < 15.0)] = 0.75
    purchase_price[(hour >= 17.0) & (hour < 22.0)] = 1.05
    purchase_price[(hour < 7.0)] = 0.35
    purchase_price[(hour >= 23.0)] = 0.35
    sell_price = purchase_price * 0.35

    return pd.DataFrame(
        {
            "time_step": step,
            "hour": hour,
            "ev_load_kw": ev_load_kw,
            "pv_unit_output_kw_per_kw": pv_unit_output_kw_per_kw,
            "purchase_price_yuan_per_kwh": purchase_price,
            "sell_price_yuan_per_kwh": sell_price,
        }
    )


def main() -> None:
    """Write the sample profile CSV under data/raw."""
    project_root = Path(__file__).resolve().parents[1]
    output_path = project_root / "data" / "raw" / "sample_day_profiles.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    build_sample_profiles().to_csv(output_path, index=False)
    print(f"Sample data written to {output_path}")


if __name__ == "__main__":
    main()
