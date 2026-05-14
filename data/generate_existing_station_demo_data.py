"""Generate small demo inputs for the existing-station baseline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def build_demo_orders(days: int = 120, station_id: str = "demo_existing_station") -> pd.DataFrame:
    """Create synthetic historical charging orders with a mild growth trend."""
    rng = np.random.default_rng(42)
    start_date = pd.Timestamp("2026-01-01")
    rows: list[dict[str, object]] = []
    order_seq = 1
    for day in range(days):
        current_date = start_date + pd.Timedelta(days=day)
        daily_orders = int(24 + day * 0.08 + rng.integers(-3, 4))
        for _ in range(max(daily_orders, 8)):
            if rng.random() < 0.62:
                hour = int(np.clip(rng.normal(18, 3), 7, 23))
            else:
                hour = int(np.clip(rng.normal(11, 2), 6, 21))
            minute = int(rng.choice([0, 15, 30, 45]))
            duration_minutes = int(rng.integers(25, 90))
            start_time = current_date + pd.Timedelta(hours=hour, minutes=minute)
            end_time = start_time + pd.Timedelta(minutes=duration_minutes)
            energy_kwh = round(float(rng.uniform(18, 55)), 2)
            charger_id = f"C{int(rng.integers(1, 9)):02d}"
            rows.append(
                {
                    "order_id": f"O{order_seq:06d}",
                    "station_id": station_id,
                    "charger_id": charger_id,
                    "start_time": start_time,
                    "end_time": end_time,
                    "energy_kwh": energy_kwh,
                }
            )
            order_seq += 1
    return pd.DataFrame(rows)


def build_demo_pv_profile(resolution: str = "15min") -> pd.DataFrame:
    """Create a typical clear-day unit PV profile for one representative day."""
    timestamps = pd.date_range("2026-01-01", periods=96, freq=resolution)
    hours = timestamps.hour + timestamps.minute / 60.0
    solar_shape = np.sin(np.pi * (hours - 6.0) / 12.0)
    pv_unit_power = np.where((hours >= 6.0) & (hours <= 18.0), np.maximum(solar_shape, 0.0) * 0.82, 0.0)
    return pd.DataFrame({"timestamp": timestamps, "pv_unit_power": pv_unit_power.round(4)})


def ensure_demo_inputs(project_root: str | Path) -> None:
    """Create demo order and PV inputs only when user data is not present."""
    root = Path(project_root)
    order_path = root / "data" / "raw" / "charging_orders.csv"
    pv_path = root / "data" / "external" / "pv_profile.csv"
    order_path.parent.mkdir(parents=True, exist_ok=True)
    pv_path.parent.mkdir(parents=True, exist_ok=True)
    if not order_path.exists():
        build_demo_orders().to_csv(order_path, index=False)
    if not pv_path.exists():
        build_demo_pv_profile().to_csv(pv_path, index=False)
