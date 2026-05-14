"""Price-table loading and timestamp-level tariff expansion."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


REQUIRED_PRICE_COLUMNS = {"period_type", "buy_price", "sell_price", "service_price"}


def load_price_table(path: str | Path) -> pd.DataFrame:
    """Load and validate the time-of-use price table."""
    price_table = pd.read_csv(Path(path))
    missing = REQUIRED_PRICE_COLUMNS.difference(price_table.columns)
    if missing:
        raise ValueError(f"Missing required price columns: {sorted(missing)}")
    price_table = price_table.copy()
    for column in ["buy_price", "sell_price", "service_price"]:
        price_table[column] = pd.to_numeric(price_table[column], errors="coerce")
    if price_table[["buy_price", "sell_price", "service_price"]].isna().any().any():
        raise ValueError("Price columns must be numeric.")
    return price_table


def period_type_for_hour(hour: int) -> str:
    """Map an hour to a transparent default TOU period."""
    minute_of_day = hour * 60
    if 8 * 60 <= minute_of_day < 11 * 60 or 13 * 60 <= minute_of_day < 17 * 60:
        return "peak"
    if 17 * 60 <= minute_of_day < 22 * 60 + 30:
        return "flat"
    return "valley"


def period_type_for_timestamp(timestamp: pd.Timestamp) -> str:
    """Map a timestamp to the configured peak, flat, or valley period."""
    minute_of_day = timestamp.hour * 60 + timestamp.minute
    if 8 * 60 <= minute_of_day < 11 * 60 or 13 * 60 <= minute_of_day < 17 * 60:
        return "peak"
    if 17 * 60 <= minute_of_day < 22 * 60 + 30:
        return "flat"
    return "valley"


def build_price_series(timestamps: pd.Series, price_table: pd.DataFrame) -> pd.DataFrame:
    """Expand the price table to one row per timestamp."""
    frame = pd.DataFrame({"timestamp": pd.to_datetime(timestamps)})
    frame["period_type"] = frame["timestamp"].map(period_type_for_timestamp)

    lookup = price_table.set_index("period_type")[["buy_price", "sell_price", "service_price"]]
    if not set(frame["period_type"]).issubset(set(lookup.index)):
        fallback = price_table[["buy_price", "sell_price", "service_price"]].mean()
        for column, value in fallback.items():
            frame[column] = float(value)
        return frame

    frame = frame.join(lookup, on="period_type")
    return frame


def average_prices(price_table: pd.DataFrame) -> dict[str, float]:
    """Return mean buy, sell, and service prices for reporting heuristics."""
    return {
        "avg_buy_price": float(price_table["buy_price"].mean()),
        "avg_sell_price": float(price_table["sell_price"].mean()),
        "avg_service_price": float(price_table["service_price"].mean()),
    }
