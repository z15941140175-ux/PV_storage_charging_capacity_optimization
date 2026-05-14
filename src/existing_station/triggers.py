"""Expansion trigger rules based on forecast capacity adequacy."""

from __future__ import annotations

import pandas as pd


def find_first_trigger_period(
    forecast_metrics: pd.DataFrame,
    threshold_column: str,
    threshold: float,
    consecutive_periods: int = 2,
) -> pd.Timestamp | None:
    """Return the first period where a threshold is exceeded consecutively."""
    exceeded = forecast_metrics[threshold_column].astype(float) >= threshold
    run_length = 0
    for period, flag in zip(forecast_metrics["period"], exceeded, strict=False):
        run_length = run_length + 1 if flag else 0
        if run_length >= consecutive_periods:
            return pd.Timestamp(period)
    return None


def evaluate_expansion_triggers(
    demand_forecast: pd.DataFrame,
    current_capacity_risk_index: float,
    total_charger_power_kw: float,
    peak_rate_threshold: float = 0.8,
    consecutive_days: int = 30,
    risk_threshold: float = 0.75,
) -> pd.DataFrame:
    """Evaluate peak-load and current-risk expansion trigger rules."""
    forecast = demand_forecast.copy()
    forecast["date"] = pd.to_datetime(forecast["date"])
    forecast["forecast_peak_load_rate"] = forecast["daily_peak_load_kw"] / total_charger_power_kw
    exceeded = forecast["forecast_peak_load_rate"] > peak_rate_threshold
    run_length = 0
    first_peak_trigger_date = pd.NaT
    for date, flag in zip(forecast["date"], exceeded, strict=False):
        run_length = run_length + 1 if flag else 0
        if run_length >= consecutive_days:
            first_peak_trigger_date = date
            break

    risk_trigger = current_capacity_risk_index > risk_threshold
    trigger = pd.notna(first_peak_trigger_date) or risk_trigger
    reasons = []
    if pd.notna(first_peak_trigger_date):
        reasons.append(f"预测峰值负荷率连续{consecutive_days}天超过{peak_rate_threshold:.2f}")
    if risk_trigger:
        reasons.append(f"当前容量风险指数超过{risk_threshold:.2f}")

    return pd.DataFrame(
        [
            {
                "trigger_expansion": bool(trigger),
                "first_peak_load_rate_trigger_date": first_peak_trigger_date,
                "risk_index_trigger": bool(risk_trigger),
                "current_capacity_risk_index": current_capacity_risk_index,
                "max_forecast_peak_load_rate": float(forecast["forecast_peak_load_rate"].max()),
                "trigger_reason": "；".join(reasons) if reasons else "未触发",
            }
        ]
    )
