"""Transparent load-growth forecasting helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_daily_order_features(orders: pd.DataFrame, daily_load: pd.DataFrame) -> pd.DataFrame:
    """Merge daily order count with daily energy and peak-load features."""
    order_daily = orders.copy()
    order_daily["date"] = pd.to_datetime(order_daily["start_time"]).dt.date
    order_features = (
        order_daily.groupby("date")
        .agg(daily_order_count=("order_id", "nunique"), order_energy_kwh=("energy_kwh", "sum"))
        .reset_index()
    )
    load_features = daily_load.drop(columns=["daily_order_count"], errors="ignore")
    merged = load_features.merge(order_features, on="date", how="left").fillna(0.0)
    if "order_energy_kwh" in merged.columns:
        merged["daily_energy_kwh"] = merged["order_energy_kwh"]
        merged = merged.drop(columns=["order_energy_kwh"])
    return merged


def _month_end_freq(freq: str) -> str:
    """Return a pandas-compatible month-end frequency alias."""
    if freq in {"M", "ME"}:
        try:
            pd.tseries.frequencies.to_offset(freq)
            return freq
        except ValueError:
            fallback = "ME" if freq == "M" else "M"
            pd.tseries.frequencies.to_offset(fallback)
            return fallback
    return freq


def linear_trend_forecast(
    daily_features: pd.DataFrame,
    target_column: str,
    horizon_periods: int,
    freq: str = "M",
) -> pd.DataFrame:
    """Forecast a daily feature with a simple linear trend aggregated to periods."""
    data = daily_features.copy()
    data["date"] = pd.to_datetime(data["date"])
    compatible_freq = _month_end_freq(freq)
    period = data.set_index("date")[target_column].resample(compatible_freq).mean().dropna()
    if len(period) < 2:
        raise ValueError("At least two periods are required for linear trend forecasting.")

    x = np.arange(len(period), dtype=float)
    slope, intercept = np.polyfit(x, period.to_numpy(dtype=float), deg=1)
    future_index = pd.date_range(period.index[-1], periods=horizon_periods + 1, freq=compatible_freq)[1:]
    future_x = np.arange(len(period), len(period) + horizon_periods, dtype=float)
    forecast = np.maximum(intercept + slope * future_x, 0.0)
    return pd.DataFrame({"period": future_index, target_column: forecast, "method": "linear_trend"})


def daily_moving_average_and_trend_forecast(
    daily_features: pd.DataFrame,
    horizon_days: int = 365,
    window_days: int = 30,
) -> pd.DataFrame:
    """Forecast daily energy and peak load with moving average plus linear trend."""
    data = daily_features.copy()
    data["date"] = pd.to_datetime(data["date"])
    data = data.sort_values("date").reset_index(drop=True)
    if len(data) < 2:
        raise ValueError("At least two daily observations are required for demand forecasting.")

    future_dates = pd.date_range(data["date"].max() + pd.Timedelta(days=1), periods=horizon_days, freq="D")
    future_x = pd.Series(range(len(data), len(data) + horizon_days), dtype=float)
    x = pd.Series(range(len(data)), dtype=float)
    output = pd.DataFrame({"date": future_dates})

    for column in ["daily_energy_kwh", "daily_peak_load_kw"]:
        recent_ma = float(data[column].tail(window_days).mean())
        slope, intercept = np.polyfit(x.to_numpy(), data[column].to_numpy(dtype=float), deg=1)
        trend = np.maximum(intercept + slope * future_x.to_numpy(), 0.0)
        output[f"{column}_ma"] = recent_ma
        output[f"{column}_linear"] = trend
        output[column] = (output[f"{column}_ma"] + output[f"{column}_linear"]) / 2.0

    return output
