"""Load, standardize, and clean historical charging order data."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


STANDARD_ORDER_COLUMNS = {
    "order_id",
    "station_id",
    "charger_id",
    "start_time",
    "end_time",
    "energy_kwh",
}

ORDER_COLUMN_ALIASES = {
    "order_id": ["order_id", "订单号", "充电流水号"],
    "station_id": ["station_id", "所属站点", "站点名称"],
    "charger_id": ["charger_id", "电桩名称", "运行编码", "桩编号"],
    "start_time": ["start_time", "充电启动时间", "开始时间", "启动时间"],
    "end_time": ["end_time", "充电结束时间", "结束时间", "停止时间"],
    "energy_kwh": ["energy_kwh", "充电总电量(kWh)", "充电电量", "电量(kWh)"],
}


def _read_order_file(path: Path) -> pd.DataFrame:
    """Read CSV or Excel order records from a project data file."""
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    return pd.read_csv(path)


def _pick_column(columns: list[str], aliases: list[str]) -> str | None:
    """Return the first matching column name from a list of aliases."""
    normalized = {str(column).strip(): column for column in columns}
    for alias in aliases:
        if alias in normalized:
            return normalized[alias]
    return None


def standardize_order_columns(raw_orders: pd.DataFrame) -> pd.DataFrame:
    """Rename common Chinese or English order columns to the baseline schema."""
    columns = list(raw_orders.columns)
    rename_map: dict[str, str] = {}
    for target, aliases in ORDER_COLUMN_ALIASES.items():
        source = _pick_column(columns, aliases)
        if source is not None:
            rename_map[source] = target
    orders = raw_orders.rename(columns=rename_map).copy()
    missing = STANDARD_ORDER_COLUMNS.difference(orders.columns)
    if missing:
        raise ValueError(f"Missing required order columns after standardization: {sorted(missing)}")
    return orders[list(ORDER_COLUMN_ALIASES)].copy()


def clean_orders(
    orders: pd.DataFrame,
    max_avg_power_kw: float = 600.0,
) -> tuple[pd.DataFrame, dict[str, int | float]]:
    """Clean order records and calculate duration and average charging power."""
    standardized = standardize_order_columns(orders)
    total_rows = len(standardized)
    cleaned = standardized.copy()
    cleaned["start_time"] = pd.to_datetime(
        cleaned["start_time"].astype(str).str.replace("-", " ", n=1, regex=False),
        errors="coerce",
    )
    cleaned["end_time"] = pd.to_datetime(
        cleaned["end_time"].astype(str).str.replace("-", " ", n=1, regex=False),
        errors="coerce",
    )
    cleaned["energy_kwh"] = pd.to_numeric(cleaned["energy_kwh"], errors="coerce")

    missing_time = cleaned["start_time"].isna() | cleaned["end_time"].isna()
    cleaned = cleaned[~missing_time].copy()
    cleaned["duration_h"] = (cleaned["end_time"] - cleaned["start_time"]).dt.total_seconds() / 3600.0

    invalid_duration = cleaned["duration_h"] <= 0
    cleaned = cleaned[~invalid_duration].copy()
    invalid_energy = cleaned["energy_kwh"].isna() | (cleaned["energy_kwh"] <= 0)
    cleaned = cleaned[~invalid_energy].copy()
    cleaned["avg_power_kw"] = cleaned["energy_kwh"] / cleaned["duration_h"]
    abnormal_power = cleaned["avg_power_kw"] > max_avg_power_kw
    cleaned = cleaned[~abnormal_power].copy()

    cleaned["order_id"] = cleaned["order_id"].astype(str)
    cleaned["station_id"] = cleaned["station_id"].astype(str)
    cleaned["charger_id"] = cleaned["charger_id"].astype(str)
    cleaned = cleaned.sort_values("start_time").reset_index(drop=True)
    summary = {
        "raw_rows": int(total_rows),
        "missing_time_rows": int(missing_time.sum()),
        "invalid_duration_rows": int(invalid_duration.sum()),
        "invalid_energy_rows": int(invalid_energy.sum()),
        "abnormal_power_rows": int(abnormal_power.sum()),
        "clean_rows": int(len(cleaned)),
        "max_avg_power_kw": float(max_avg_power_kw),
    }
    return cleaned, summary


def load_orders(path: str | Path) -> pd.DataFrame:
    """Load charging orders and perform baseline cleaning."""
    raw_orders = _read_order_file(Path(path))
    cleaned, _ = clean_orders(raw_orders)
    return cleaned
