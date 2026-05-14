"""Reconstruct station-level charging load curves from order records."""

from __future__ import annotations

import pandas as pd


def reconstruct_load_curve(
    orders: pd.DataFrame,
    resolution: str = "15min",
    station_id: str | None = None,
) -> pd.DataFrame:
    """Allocate order energy to fixed time bins using each order's average power."""
    if station_id is not None:
        orders = orders[orders["station_id"] == station_id].copy()
    if orders.empty:
        raise ValueError("No orders available for load reconstruction.")

    start = orders["start_time"].min().floor(resolution)
    end = orders["end_time"].max().ceil(resolution)
    index = pd.date_range(start=start, end=end, freq=resolution, inclusive="left")
    step_hours = pd.Timedelta(resolution).total_seconds() / 3600.0
    step = pd.Timedelta(resolution)
    origin = index[0]
    load_values = [0.0] * len(index)
    order_count_values = [0] * len(index)
    energy_values = [0.0] * len(index)

    for order in orders.itertuples(index=False):
        duration_hours = getattr(order, "duration_h", None)
        if duration_hours is None:
            duration_hours = (order.end_time - order.start_time).total_seconds() / 3600.0
        power_kw = getattr(order, "avg_power_kw", float(order.energy_kwh) / duration_hours)
        first_bin = max(int((order.start_time.floor(resolution) - origin) / step), 0)
        last_bin = min(int((order.end_time.ceil(resolution) - origin) / step), len(index))
        for position in range(first_bin, last_bin):
            bin_start = index[position]
            bin_end = bin_start + pd.Timedelta(resolution)
            overlap_start = max(bin_start, order.start_time)
            overlap_end = min(bin_end, order.end_time)
            overlap_hours = (overlap_end - overlap_start).total_seconds() / 3600.0
            if overlap_hours <= 0:
                continue
            load_values[position] += power_kw * overlap_hours / step_hours
            energy_values[position] += power_kw * overlap_hours
            order_count_values[position] += 1

    return pd.DataFrame(
        {
            "timestamp": index,
            "load_kw": load_values,
            "order_count": order_count_values,
            "energy_kwh": energy_values,
        }
    )


def daily_load_features(load_curve: pd.DataFrame, resolution: str = "15min") -> pd.DataFrame:
    """Aggregate reconstructed load into daily energy and peak features."""
    data = load_curve.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"])
    data["date"] = data["timestamp"].dt.date
    step_hours = pd.Timedelta(resolution).total_seconds() / 3600.0
    return (
        data.groupby("date")
        .agg(
            daily_order_count=("order_count", "sum"),
            daily_energy_kwh=("load_kw", lambda values: float(values.sum() * step_hours)),
            daily_peak_load_kw=("load_kw", "max"),
        )
        .reset_index()
    )
