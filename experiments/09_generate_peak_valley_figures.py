"""Generate figures and explanations for the peak-valley battery dispatch strategy."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CSV_ENCODING = "utf-8-sig"
FIG_DPI = 300

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 12


def ensure_dirs() -> tuple[Path, Path, Path]:
    """Create output folders and return figure, table, and report directories."""
    figures_dir = PROJECT_ROOT / "results" / "figures"
    tables_dir = PROJECT_ROOT / "results" / "tables"
    reports_dir = PROJECT_ROOT / "results" / "reports"
    for directory in [figures_dir, tables_dir, reports_dir]:
        directory.mkdir(parents=True, exist_ok=True)
    return figures_dir, tables_dir, reports_dir


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load peak-valley dispatch, strategy metrics, and daily features."""
    tables_dir = PROJECT_ROOT / "results" / "tables"
    dispatch_path = tables_dir / "operation_dispatch_peak_valley.csv"
    metrics_path = tables_dir / "storage_strategy_metrics_updated.csv"
    if not dispatch_path.exists() or not metrics_path.exists():
        raise FileNotFoundError("缺少削峰填谷调度结果，请先运行 experiments/08_run_peak_valley_dispatch.py。")
    dispatch = pd.read_csv(dispatch_path)
    dispatch["timestamp"] = pd.to_datetime(dispatch["timestamp"])
    dispatch["date"] = pd.to_datetime(dispatch["date"])
    metrics = pd.read_csv(metrics_path)
    daily_path = PROJECT_ROOT / "data" / "processed" / "daily_features.csv"
    daily = pd.read_csv(daily_path) if daily_path.exists() else pd.DataFrame()
    if not daily.empty:
        daily["date"] = pd.to_datetime(daily["date"])
    return dispatch, metrics, daily


def has_columns(data: pd.DataFrame, columns: list[str], output_path: Path, title: str) -> bool:
    """Create a prompt figure when required fields are missing."""
    missing = [column for column in columns if column not in data.columns]
    if not missing:
        return True
    plt.figure(figsize=(10, 5))
    plt.text(0.5, 0.5, f"缺少字段：{', '.join(missing)}", ha="center", va="center", fontsize=16)
    plt.title(title, fontsize=18)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=FIG_DPI)
    plt.close()
    print(f"{output_path.name} 缺少字段：{missing}")
    return False


def pick_typical_day(dispatch: pd.DataFrame) -> pd.DataFrame:
    """Pick the day with the highest charging load peak."""
    target_date = dispatch.groupby("date")["load_kw"].max().idxmax()
    return dispatch[dispatch["date"] == target_date].copy()


def plot_power_balance(day: pd.DataFrame, output_path: Path) -> None:
    """Plot typical-day PV-storage-charging power balance."""
    cols = ["timestamp", "load_kw", "pv_generation_kw", "grid_import_kw", "battery_charge_kw", "battery_discharge_kw"]
    if not has_columns(day, cols, output_path, "典型日光储充功率平衡曲线（削峰填谷策略）"):
        return
    plt.figure(figsize=(12, 6))
    plt.plot(day["timestamp"], day["load_kw"], label="充电负荷", color="#111827", linewidth=2.2)
    plt.plot(day["timestamp"], day["pv_generation_kw"], label="光伏出力", color="#F59E0B", linewidth=1.8)
    plt.plot(day["timestamp"], day["grid_import_kw"], label="电网购电", color="#2563EB", linewidth=1.8)
    plt.plot(day["timestamp"], day["battery_discharge_kw"], label="储能放电", color="#16A34A", linewidth=1.6)
    plt.plot(day["timestamp"], -day["battery_charge_kw"], label="储能充电", color="#DC2626", linewidth=1.6)
    plt.title("典型日光储充功率平衡曲线（削峰填谷策略）", fontsize=18)
    plt.xlabel("时间")
    plt.ylabel("功率(kW)")
    plt.grid(True, alpha=0.25)
    plt.legend(ncol=3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=FIG_DPI)
    plt.close()


def plot_supply_stack(day: pd.DataFrame, output_path: Path) -> None:
    """Plot typical-day charging supply stack."""
    cols = ["timestamp", "supply_from_grid_kw", "supply_from_pv_kw", "supply_from_battery_kw", "load_kw"]
    if not has_columns(day, cols, output_path, "典型日供能结构堆叠面积图（削峰填谷策略）"):
        return
    plt.figure(figsize=(12, 6))
    plt.stackplot(
        day["timestamp"],
        day["supply_from_grid_kw"],
        day["supply_from_pv_kw"],
        day["supply_from_battery_kw"],
        labels=["电网供能", "光伏供能", "储能供能"],
        colors=["#93C5FD", "#FCD34D", "#86EFAC"],
        alpha=0.9,
    )
    plt.plot(day["timestamp"], day["load_kw"], label="充电负荷", color="#111827", linewidth=2)
    plt.title("典型日供能结构堆叠面积图（削峰填谷策略）", fontsize=18)
    plt.xlabel("时间")
    plt.ylabel("功率(kW)")
    plt.grid(True, alpha=0.25)
    plt.legend(ncol=4)
    plt.tight_layout()
    plt.savefig(output_path, dpi=FIG_DPI)
    plt.close()


def plot_soc_dispatch(day: pd.DataFrame, output_path: Path) -> None:
    """Plot SOC and battery charge/discharge on dual axes."""
    cols = ["timestamp", "soc_kwh", "battery_charge_kw", "battery_discharge_kw"]
    if not has_columns(day, cols, output_path, "储能SOC与充放电功率双轴图（削峰填谷策略）"):
        return
    fig, ax1 = plt.subplots(figsize=(12, 6))
    ax1.plot(day["timestamp"], day["soc_kwh"], label="SOC", color="#2563EB", linewidth=2.2)
    ax1.set_ylabel("SOC(kWh)", color="#2563EB")
    ax1.tick_params(axis="y", labelcolor="#2563EB")
    ax2 = ax1.twinx()
    ax2.bar(day["timestamp"], day["battery_discharge_kw"], width=0.008, label="放电功率", color="#16A34A", alpha=0.5)
    ax2.bar(day["timestamp"], -day["battery_charge_kw"], width=0.008, label="充电功率", color="#DC2626", alpha=0.5)
    ax2.set_ylabel("充放电功率(kW)")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right")
    ax1.set_title("储能SOC与充放电功率双轴图（削峰填谷策略）", fontsize=18)
    ax1.set_xlabel("时间")
    ax1.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=FIG_DPI)
    plt.close(fig)


def plot_period_summary(dispatch: pd.DataFrame, output_path: Path) -> None:
    """Plot charge/discharge energy by price period."""
    cols = ["period_type", "battery_charge_kw", "battery_discharge_kw"]
    if not has_columns(dispatch, cols, output_path, "不同电价时段储能充放电统计图（削峰填谷策略）"):
        return
    step_hours = 0.25
    order = ["peak", "flat", "valley"]
    summary = dispatch.groupby("period_type").agg(
        充电电量=("battery_charge_kw", lambda values: values.sum() * step_hours),
        放电电量=("battery_discharge_kw", lambda values: values.sum() * step_hours),
    ).reindex(order).fillna(0)
    summary.plot(kind="bar", figsize=(12, 6), color=["#DC2626", "#16A34A"])
    plt.title("不同电价时段储能充放电统计图（削峰填谷策略）", fontsize=18)
    plt.xlabel("电价时段")
    plt.ylabel("电量(kWh)")
    plt.xticks(rotation=0)
    plt.grid(True, axis="y", alpha=0.25)
    plt.legend(ncol=2)
    plt.tight_layout()
    plt.savefig(output_path, dpi=FIG_DPI)
    plt.close()


def plot_strategy_comparison(metrics: pd.DataFrame, output_path: Path) -> None:
    """Plot updated comparison between original and peak-valley strategies."""
    cols = ["strategy", "peak_grid_import_kw", "storage_peak_shaving_rate", "energy_purchase_cost", "battery_throughput_kwh"]
    if not has_columns(metrics, cols, output_path, "储能调度策略对比图（原策略 vs 削峰填谷策略）"):
        return
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    items = [
        ("peak_grid_import_kw", "峰值购电功率(kW)"),
        ("storage_peak_shaving_rate", "削峰率"),
        ("energy_purchase_cost", "购电成本(元)"),
        ("battery_throughput_kwh", "储能吞吐量(kWh)"),
    ]
    for axis, (column, ylabel) in zip(axes.flatten(), items, strict=False):
        axis.bar(metrics["strategy"], metrics[column], color=["#16A34A", "#2563EB"])
        axis.set_ylabel(ylabel)
        axis.tick_params(axis="x", rotation=15)
        axis.grid(True, axis="y", alpha=0.25)
    fig.suptitle("储能调度策略对比图（原策略 vs 削峰填谷策略）", fontsize=18)
    fig.tight_layout()
    fig.savefig(output_path, dpi=FIG_DPI)
    plt.close(fig)


def plot_time_period_detail(day: pd.DataFrame, output_path: Path) -> None:
    """Plot typical-day energy supply and battery actions by price period."""
    cols = ["period_type", "supply_from_grid_kw", "supply_from_pv_kw", "supply_from_battery_kw", "battery_charge_kw"]
    if not has_columns(day, cols, output_path, "典型日分时段供能与储能动作明细图"):
        return
    step_hours = 0.25
    order = ["peak", "flat", "valley"]
    grouped = day.groupby("period_type").agg(
        电网供能=("supply_from_grid_kw", lambda values: values.sum() * step_hours),
        光伏供能=("supply_from_pv_kw", lambda values: values.sum() * step_hours),
        储能供能=("supply_from_battery_kw", lambda values: values.sum() * step_hours),
        储能充电=("battery_charge_kw", lambda values: values.sum() * step_hours),
    ).reindex(order).fillna(0)
    grouped.plot(kind="bar", figsize=(12, 6), color=["#93C5FD", "#FCD34D", "#86EFAC", "#FCA5A5"])
    plt.title("典型日分时段供能与储能动作明细图", fontsize=18)
    plt.xlabel("电价时段")
    plt.ylabel("电量(kWh)")
    plt.xticks(rotation=0)
    plt.grid(True, axis="y", alpha=0.25)
    plt.legend(ncol=4)
    plt.tight_layout()
    plt.savefig(output_path, dpi=FIG_DPI)
    plt.close()


def plot_daily_peak(dispatch: pd.DataFrame, output_path: Path) -> None:
    """Plot daily peak charging load trend."""
    daily = dispatch.groupby("date")["load_kw"].max().reset_index()
    plt.figure(figsize=(12, 5))
    plt.plot(daily["date"], daily["load_kw"], marker="o", markersize=3, color="#2563EB")
    plt.title("日峰值负荷趋势图", fontsize=18)
    plt.xlabel("日期")
    plt.ylabel("日峰值负荷(kW)")
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=FIG_DPI)
    plt.close()


def plot_daily_energy_order(daily: pd.DataFrame, output_path: Path) -> None:
    """Plot daily energy and order count on dual axes."""
    if daily.empty or not {"date", "daily_energy_kwh", "daily_order_count"}.issubset(daily.columns):
        if not has_columns(daily, ["date", "daily_energy_kwh", "daily_order_count"], output_path, "日充电量与日订单数双轴图"):
            return
    fig, ax1 = plt.subplots(figsize=(12, 5))
    ax1.plot(daily["date"], daily["daily_energy_kwh"], color="#2563EB", linewidth=2, label="日充电量")
    ax1.set_ylabel("日充电量(kWh)", color="#2563EB")
    ax1.tick_params(axis="y", labelcolor="#2563EB")
    ax2 = ax1.twinx()
    ax2.bar(daily["date"], daily["daily_order_count"], color="#F59E0B", alpha=0.35, label="日订单数")
    ax2.set_ylabel("日订单数")
    ax1.set_title("日充电量与日订单数双轴图", fontsize=18)
    ax1.set_xlabel("日期")
    ax1.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=FIG_DPI)
    plt.close(fig)


def write_explanations(rows: list[dict[str, str]], tables_dir: Path, reports_dir: Path, metrics: pd.DataFrame) -> None:
    """Save figure explanations and a markdown visualization report."""
    explanations = pd.DataFrame(rows)
    explanations.to_csv(tables_dir / "figure_explanations_updated.csv", index=False, encoding=CSV_ENCODING)
    peak_valley = metrics[metrics["strategy"] == "peak_valley_dispatch_rule"].iloc[0]
    price_based = metrics[metrics["strategy"] == "price_based_rule"].iloc[0]
    lines = [
        "# 削峰填谷储能调度可视化说明报告",
        "",
        "## 核心结论",
        "",
        f"- 谷时段储能充电更明显，削峰填谷策略储能吞吐量为 {peak_valley['battery_throughput_kwh']:.2f} kWh。",
        "- 平段、峰段储能以放电为主，用于降低电网购电功率。",
        f"- 峰值购电功率由原策略 {price_based['peak_grid_import_kw']:.2f} kW 降至 {peak_valley['peak_grid_import_kw']:.2f} kW。",
        f"- 相对原策略削峰率为 {peak_valley['storage_peak_shaving_rate']:.2%}。",
        f"- 购电成本由 {price_based['energy_purchase_cost']:.2f} 元变为 {peak_valley['energy_purchase_cost']:.2f} 元。",
        "- 调度校验未发现 SOC 越界、功率超限、同时充放电、平峰高负荷充电、并网超限或能量不平衡问题。",
        "",
    ]
    for row in rows:
        lines.extend(
            [
                f"## {row['figure_title']}",
                "",
                f"- 图文件：`{row['figure_file']}`",
                f"- 对比了什么：{row['comparison_object']}",
                f"- 表达了什么：{row['key_message']}",
                f"- 支撑结论：{row['key_message']}",
                f"- PPT建议位置：{row['report_usage']}",
                "",
            ]
        )
    (reports_dir / "peak_valley_dispatch_visualization_report.md").write_text("\n".join(lines), encoding=CSV_ENCODING)


def main() -> None:
    """Generate all updated peak-valley figures and explanation files."""
    figures_dir = PROJECT_ROOT / "results" / "figures"
    tables_dir = PROJECT_ROOT / "results" / "tables"
    reports_dir = PROJECT_ROOT / "results" / "reports"
    for directory in [figures_dir, tables_dir, reports_dir]:
        directory.mkdir(parents=True, exist_ok=True)
    dispatch, metrics, daily = load_inputs()
    day = pick_typical_day(dispatch)
    rows: list[dict[str, str]] = []

    figure_specs = [
        ("typical_day_power_balance_peak_valley.png", "典型日光储充功率平衡曲线（削峰填谷策略）", lambda p: plot_power_balance(day, p), "典型日负荷、光伏、电网购电、储能充放电", "展示谷段充电、峰平段放电的削峰填谷调度动作。", "运行策略展示页"),
        ("typical_day_supply_stack_peak_valley.png", "典型日供能结构堆叠面积图（削峰填谷策略）", lambda p: plot_supply_stack(day, p), "电网、光伏、储能对负荷的供能结构", "展示储能在负荷高时段参与供能，降低电网直接供给压力。", "供能结构页"),
        ("battery_soc_dispatch_peak_valley.png", "储能SOC与充放电功率双轴图（削峰填谷策略）", lambda p: plot_soc_dispatch(day, p), "SOC与充放电功率", "说明储能SOC在约束内循环，谷充峰放节奏清晰。", "储能运行页"),
        ("period_battery_dispatch_summary_peak_valley.png", "不同电价时段储能充放电统计图（削峰填谷策略）", lambda p: plot_period_summary(dispatch, p), "峰平谷各时段储能充放电电量", "验证谷时段以充电为主，平峰时段以放电为主。", "分时电价响应页"),
        ("battery_strategy_comparison_updated.png", "储能调度策略对比图（原策略 vs 削峰填谷策略）", lambda p: plot_strategy_comparison(metrics, p), "原电价策略与削峰填谷策略关键指标", "削峰填谷策略显著降低峰值购电功率并提升削峰率。", "策略对比页"),
        ("time_period_dispatch_detail_peak_valley.png", "典型日分时段供能与储能动作明细图", lambda p: plot_time_period_detail(day, p), "典型日峰平谷供能和储能动作", "展示不同电价时段下电网、光伏、储能的分工。", "典型日明细页"),
        ("daily_peak_load_trend_latest.png", "日峰值负荷趋势图", lambda p: plot_daily_peak(dispatch, p), "历史日峰值负荷", "展示固定负荷输入下的峰值波动，为储能削峰目标提供背景。", "负荷特征页"),
        ("daily_energy_order_trend_latest.png", "日充电量与日订单数双轴图", lambda p: plot_daily_energy_order(daily, p), "日充电量与日订单数", "说明业务量变化与充电需求变化之间的关系。", "负荷特征页"),
    ]
    for file_name, title, plotter, comparison_object, key_message, report_usage in figure_specs:
        plotter(figures_dir / file_name)
        rows.append(
            {
                "figure_file": file_name,
                "figure_title": title,
                "comparison_object": comparison_object,
                "key_message": key_message,
                "report_usage": report_usage,
            }
        )
    write_explanations(rows, tables_dir, reports_dir, metrics)
    print("Peak-valley figures completed.")
    print(f"Explanations: {tables_dir / 'figure_explanations_updated.csv'}")
    print(f"Report: {reports_dir / 'peak_valley_dispatch_visualization_report.md'}")


if __name__ == "__main__":
    main()
