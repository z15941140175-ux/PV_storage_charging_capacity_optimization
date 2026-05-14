"""Generate PPT-ready figures and explanations for latest battery dispatch."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CSV_ENCODING = "utf-8-sig"
FIG_DPI = 300

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 12


def load_latest_results() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load latest dispatch, metrics, and daily features for plotting."""
    tables_dir = PROJECT_ROOT / "results" / "tables"
    dispatch_path = tables_dir / "operation_dispatch_latest.csv"
    metrics_path = tables_dir / "storage_strategy_metrics.csv"
    if not dispatch_path.exists() or not metrics_path.exists():
        raise FileNotFoundError("缺少最新调度结果，请先运行 experiments/08_run_latest_battery_dispatch.py。")
    dispatch = pd.read_csv(dispatch_path)
    dispatch["timestamp"] = pd.to_datetime(dispatch["timestamp"])
    dispatch["date"] = pd.to_datetime(dispatch["date"]).dt.date
    metrics = pd.read_csv(metrics_path)
    daily_path = PROJECT_ROOT / "data" / "processed" / "daily_features.csv"
    daily = pd.read_csv(daily_path) if daily_path.exists() else pd.DataFrame()
    if not daily.empty:
        daily["date"] = pd.to_datetime(daily["date"])
    return dispatch, metrics, daily


def ensure_dirs() -> tuple[Path, Path, Path]:
    """Create output folders for figures, tables, and reports."""
    figures_dir = PROJECT_ROOT / "results" / "figures"
    tables_dir = PROJECT_ROOT / "results" / "tables"
    reports_dir = PROJECT_ROOT / "results" / "reports"
    for directory in [figures_dir, tables_dir, reports_dir]:
        directory.mkdir(parents=True, exist_ok=True)
    return figures_dir, tables_dir, reports_dir


def has_columns(data: pd.DataFrame, columns: list[str], figure_path: Path, title: str) -> bool:
    """Check required columns and create a placeholder plot when fields are missing."""
    missing = [column for column in columns if column not in data.columns]
    if not missing:
        return True
    plt.figure(figsize=(10, 5))
    plt.text(0.5, 0.5, f"缺少字段：{', '.join(missing)}", ha="center", va="center", fontsize=16)
    plt.title(title)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(figure_path, dpi=FIG_DPI)
    plt.close()
    print(f"{figure_path.name} 缺少字段：{missing}")
    return False


def pick_typical_day(dispatch: pd.DataFrame, strategy: str = "peak_shaving_rule") -> pd.DataFrame:
    """Select the day with the highest reconstructed charging peak."""
    data = dispatch[dispatch["strategy"] == strategy].copy()
    if data.empty:
        data = dispatch.copy()
    target_date = data.groupby("date")["load_kw"].max().idxmax()
    return data[data["date"] == target_date].copy()


def add_explanation(rows: list[dict[str, str]], file_name: str, title: str, obj: str, message: str, usage: str) -> None:
    """Append one figure explanation record."""
    rows.append(
        {
            "figure_file": file_name,
            "figure_title": title,
            "comparison_object": obj,
            "key_message": message,
            "report_usage": usage,
        }
    )


def plot_energy_flow_sankey(data: pd.DataFrame, output_path: Path) -> None:
    """Draw a simple energy-flow diagram for PV, grid, battery, and charging load."""
    required = [
        "grid_import_to_load_kw",
        "grid_import_to_battery_kw",
        "pv_used_to_load_kw",
        "pv_used_to_battery_kw",
        "battery_discharge_to_load_kw",
        "pv_curtailed_kw",
    ]
    if not has_columns(data, required, output_path, "光储充系统能量流动图"):
        return
    step_hours = 0.25
    flows = {
        "电网→负荷": data["grid_import_to_load_kw"].sum() * step_hours,
        "电网→储能": data["grid_import_to_battery_kw"].sum() * step_hours,
        "光伏→负荷": data["pv_used_to_load_kw"].sum() * step_hours,
        "光伏→储能": data["pv_used_to_battery_kw"].sum() * step_hours,
        "储能→负荷": data["battery_discharge_to_load_kw"].sum() * step_hours,
        "弃光": data["pv_curtailed_kw"].sum() * step_hours,
    }
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_title("光储充系统能量流动图", fontsize=18, pad=16)
    boxes = {
        "电网": (0.05, 0.68),
        "光伏": (0.05, 0.28),
        "储能": (0.44, 0.48),
        "充电负荷": (0.78, 0.62),
        "弃光": (0.78, 0.22),
    }
    for label, (x, y) in boxes.items():
        ax.add_patch(Rectangle((x, y), 0.16, 0.12, facecolor="#E0F2FE", edgecolor="#0369A1", linewidth=1.5))
        ax.text(x + 0.08, y + 0.06, label, ha="center", va="center", fontsize=14, weight="bold")

    def arrow(start: str, end: str, text: str, offset: float = 0.0) -> None:
        sx, sy = boxes[start]
        ex, ey = boxes[end]
        start_xy = (sx + 0.16, sy + 0.06 + offset)
        end_xy = (ex, ey + 0.06 + offset)
        ax.add_patch(FancyArrowPatch(start_xy, end_xy, arrowstyle="->", mutation_scale=18, linewidth=2, color="#334155"))
        ax.text((start_xy[0] + end_xy[0]) / 2, (start_xy[1] + end_xy[1]) / 2 + 0.03, text, ha="center", fontsize=11)

    arrow("电网", "充电负荷", f"{flows['电网→负荷']:.0f} kWh", 0.03)
    arrow("电网", "储能", f"{flows['电网→储能']:.0f} kWh", -0.03)
    arrow("光伏", "充电负荷", f"{flows['光伏→负荷']:.0f} kWh", 0.02)
    arrow("光伏", "储能", f"{flows['光伏→储能']:.0f} kWh", -0.02)
    arrow("储能", "充电负荷", f"{flows['储能→负荷']:.0f} kWh", 0.00)
    arrow("光伏", "弃光", f"{flows['弃光']:.0f} kWh", -0.05)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_path, dpi=FIG_DPI)
    plt.close(fig)


def plot_typical_day_power_balance(day: pd.DataFrame, output_path: Path) -> None:
    """Plot typical-day load, PV, grid import, and battery charge/discharge."""
    required = ["timestamp", "load_kw", "pv_generation_kw", "grid_import_kw", "battery_charge_kw", "battery_discharge_kw"]
    if not has_columns(day, required, output_path, "典型日光储充功率平衡曲线"):
        return
    plt.figure(figsize=(12, 6))
    plt.plot(day["timestamp"], day["load_kw"], label="充电负荷", color="#111827", linewidth=2)
    plt.plot(day["timestamp"], day["pv_generation_kw"], label="光伏出力", color="#F59E0B", linewidth=1.8)
    plt.plot(day["timestamp"], day["grid_import_kw"], label="电网购电功率", color="#2563EB", linewidth=1.8)
    plt.plot(day["timestamp"], day["battery_discharge_kw"], label="储能放电", color="#16A34A", linewidth=1.5)
    plt.plot(day["timestamp"], -day["battery_charge_kw"], label="储能充电", color="#DC2626", linewidth=1.5)
    plt.title("典型日光储充功率平衡曲线", fontsize=18)
    plt.xlabel("时间")
    plt.ylabel("功率(kW)")
    plt.grid(True, alpha=0.25)
    plt.legend(ncol=3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=FIG_DPI)
    plt.close()


def plot_supply_stack(day: pd.DataFrame, output_path: Path) -> None:
    """Plot typical-day stacked supply structure."""
    required = ["timestamp", "supply_from_grid_kw", "supply_from_pv_kw", "supply_from_battery_kw", "load_kw"]
    if not has_columns(day, required, output_path, "典型日供能结构堆叠面积图"):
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
    plt.title("典型日供能结构堆叠面积图", fontsize=18)
    plt.xlabel("时间")
    plt.ylabel("功率(kW)")
    plt.grid(True, alpha=0.25)
    plt.legend(ncol=4)
    plt.tight_layout()
    plt.savefig(output_path, dpi=FIG_DPI)
    plt.close()


def plot_soc_dispatch(day: pd.DataFrame, output_path: Path) -> None:
    """Plot SOC and battery charge/discharge power on dual axes."""
    required = ["timestamp", "soc_kwh", "battery_charge_kw", "battery_discharge_kw"]
    if not has_columns(day, required, output_path, "储能SOC与充放电功率双轴图"):
        return
    fig, ax1 = plt.subplots(figsize=(12, 6))
    ax1.plot(day["timestamp"], day["soc_kwh"], color="#2563EB", linewidth=2, label="SOC")
    ax1.set_ylabel("SOC(kWh)", color="#2563EB")
    ax1.tick_params(axis="y", labelcolor="#2563EB")
    ax2 = ax1.twinx()
    ax2.bar(day["timestamp"], day["battery_discharge_kw"], width=0.008, color="#16A34A", alpha=0.5, label="放电功率")
    ax2.bar(day["timestamp"], -day["battery_charge_kw"], width=0.008, color="#DC2626", alpha=0.5, label="充电功率")
    ax2.set_ylabel("充放电功率(kW)")
    lines, labels = ax1.get_legend_handles_labels()
    bars, bar_labels = ax2.get_legend_handles_labels()
    ax1.legend(lines + bars, labels + bar_labels, loc="upper right")
    ax1.set_title("储能SOC与充放电功率双轴图", fontsize=18)
    ax1.set_xlabel("时间")
    ax1.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=FIG_DPI)
    plt.close(fig)


def plot_strategy_comparison(metrics: pd.DataFrame, output_path: Path) -> None:
    """Plot key metrics comparing price-based and peak-shaving strategies."""
    required = ["strategy", "peak_grid_import_kw", "storage_peak_shaving_rate", "operating_margin", "equivalent_cycles"]
    if not has_columns(metrics, required, output_path, "储能调度策略对比图"):
        return
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    items = [
        ("peak_grid_import_kw", "峰值购电功率(kW)"),
        ("storage_peak_shaving_rate", "削峰率"),
        ("operating_margin", "运行收益(元)"),
        ("equivalent_cycles", "等效循环次数"),
    ]
    for axis, (column, ylabel) in zip(axes.flatten(), items, strict=False):
        axis.bar(metrics["strategy"], metrics[column], color=["#2563EB", "#16A34A"])
        axis.set_ylabel(ylabel)
        axis.tick_params(axis="x", rotation=15)
        axis.grid(True, axis="y", alpha=0.25)
    fig.suptitle("储能调度策略对比图", fontsize=18)
    fig.tight_layout()
    fig.savefig(output_path, dpi=FIG_DPI)
    plt.close(fig)


def plot_daily_peak_trend(dispatch: pd.DataFrame, output_path: Path) -> None:
    """Plot daily peak charging load trend."""
    required = ["date", "load_kw"]
    if not has_columns(dispatch, required, output_path, "日峰值负荷趋势图"):
        return
    daily = dispatch[dispatch["strategy"] == "peak_shaving_rule"].groupby("date")["load_kw"].max().reset_index()
    daily["date"] = pd.to_datetime(daily["date"])
    plt.figure(figsize=(12, 5))
    plt.plot(daily["date"], daily["load_kw"], marker="o", markersize=3, color="#2563EB")
    plt.title("日峰值负荷趋势图", fontsize=18)
    plt.xlabel("日期")
    plt.ylabel("日峰值负荷(kW)")
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=FIG_DPI)
    plt.close()


def plot_daily_energy_order_trend(daily: pd.DataFrame, dispatch: pd.DataFrame, output_path: Path) -> None:
    """Plot daily charging energy and order count."""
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


def plot_time_period_detail(day: pd.DataFrame, output_path: Path) -> None:
    """Plot typical-day period supply and battery actions."""
    required = ["period_type", "supply_from_grid_kw", "supply_from_pv_kw", "supply_from_battery_kw", "battery_charge_kw"]
    if not has_columns(day, required, output_path, "典型日分时段能量供给与储能动作明细图"):
        return
    step_hours = 0.25
    order = ["peak", "flat", "valley"]
    grouped = day.groupby("period_type").agg(
        电网供能=("supply_from_grid_kw", lambda x: x.sum() * step_hours),
        光伏供能=("supply_from_pv_kw", lambda x: x.sum() * step_hours),
        储能供能=("supply_from_battery_kw", lambda x: x.sum() * step_hours),
        储能充电=("battery_charge_kw", lambda x: x.sum() * step_hours),
    ).reindex(order).fillna(0)
    grouped.plot(kind="bar", figsize=(12, 6), color=["#93C5FD", "#FCD34D", "#86EFAC", "#FCA5A5"])
    plt.title("典型日分时段能量供给与储能动作明细图", fontsize=18)
    plt.xlabel("电价时段")
    plt.ylabel("电量(kWh)")
    plt.xticks(rotation=0)
    plt.grid(True, axis="y", alpha=0.25)
    plt.legend(ncol=4)
    plt.tight_layout()
    plt.savefig(output_path, dpi=FIG_DPI)
    plt.close()


def plot_period_battery_summary(dispatch: pd.DataFrame, output_path: Path) -> None:
    """Plot charge/discharge energy by price period and strategy."""
    required = ["strategy", "period_type", "battery_charge_kw", "battery_discharge_kw"]
    if not has_columns(dispatch, required, output_path, "不同电价时段储能充放电统计图"):
        return
    step_hours = 0.25
    summary = dispatch.groupby(["strategy", "period_type"]).agg(
        充电电量=("battery_charge_kw", lambda x: x.sum() * step_hours),
        放电电量=("battery_discharge_kw", lambda x: x.sum() * step_hours),
    ).reset_index()
    label = summary["strategy"] + "\n" + summary["period_type"]
    x = range(len(summary))
    plt.figure(figsize=(12, 6))
    plt.bar(x, summary["充电电量"], label="充电电量", color="#DC2626", alpha=0.65)
    plt.bar(x, -summary["放电电量"], label="放电电量", color="#16A34A", alpha=0.65)
    plt.xticks(list(x), label, rotation=0)
    plt.title("不同电价时段储能充放电统计图", fontsize=18)
    plt.xlabel("策略与电价时段")
    plt.ylabel("电量(kWh，放电为负向显示)")
    plt.grid(True, axis="y", alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=FIG_DPI)
    plt.close()


def write_explanation_outputs(rows: list[dict[str, str]], tables_dir: Path, reports_dir: Path) -> None:
    """Save figure explanations as CSV and Markdown report."""
    explanations = pd.DataFrame(rows)
    explanations.to_csv(tables_dir / "figure_explanations.csv", index=False, encoding=CSV_ENCODING)
    lines = ["# 最新储能调度可视化说明报告", ""]
    for row in rows:
        lines.extend(
            [
                f"## {row['figure_title']}",
                "",
                f"- 图文件：`{row['figure_file']}`",
                f"- 对比对象：{row['comparison_object']}",
                f"- 主要表达：{row['key_message']}",
                f"- 支撑结论：{row['key_message']}",
                f"- PPT建议位置：{row['report_usage']}",
                "",
            ]
        )
    (reports_dir / "latest_dispatch_visualization_report.md").write_text("\n".join(lines), encoding=CSV_ENCODING)


def main() -> None:
    """Generate all latest dispatch figures and explanation files."""
    figures_dir, tables_dir, reports_dir = ensure_dirs()
    dispatch, metrics, daily = load_latest_results()
    peak_data = dispatch[dispatch["strategy"] == "peak_shaving_rule"].copy()
    typical_day = pick_typical_day(dispatch, "peak_shaving_rule")
    explanations: list[dict[str, str]] = []

    figures = [
        ("energy_flow_sankey.png", "光储充系统能量流动图", lambda p: plot_energy_flow_sankey(peak_data, p),
         "光伏、电网、储能、充电负荷之间的累计能量流", "展示固定容量下光储充能量去向，说明光伏优先消纳和储能参与供能。", "系统运行逻辑页"),
        ("typical_day_power_balance_latest.png", "典型日光储充功率平衡曲线", lambda p: plot_typical_day_power_balance(typical_day, p),
         "典型日负荷、光伏、电网购电和储能动作", "展示削峰策略如何在高负荷时放电、低负荷时充电。", "典型日运行页"),
        ("typical_day_supply_stack_latest.png", "典型日供能结构堆叠面积图", lambda p: plot_supply_stack(typical_day, p),
         "电网、光伏、储能对充电负荷的分时供给", "展示充电负荷主要由电网承担，光伏和储能在局部时段补充。", "供能结构页"),
        ("battery_soc_dispatch_latest.png", "储能SOC与充放电功率双轴图", lambda p: plot_soc_dispatch(typical_day, p),
         "SOC轨迹与充放电功率", "验证SOC在约束范围内，并解释储能调度节奏。", "储能运行页"),
        ("battery_strategy_comparison_latest.png", "储能调度策略对比图", lambda p: plot_strategy_comparison(metrics, p),
         "电价策略与削峰策略的核心指标", "削峰策略降低峰值购电功率，但牺牲部分购电成本和运行收益。", "策略对比页"),
        ("daily_peak_load_trend_latest.png", "日峰值负荷趋势图", lambda p: plot_daily_peak_trend(dispatch, p),
         "历史日峰值负荷变化", "反映站点负荷峰值波动和容量压力时段。", "负荷特征页"),
        ("daily_energy_order_trend_latest.png", "日充电量与日订单数双轴图", lambda p: plot_daily_energy_order_trend(daily, dispatch, p),
         "日充电量与订单数", "展示业务量变化与充电需求增长关系。", "负荷特征页"),
        ("time_period_dispatch_detail_latest.png", "典型日分时段能量供给与储能动作明细图", lambda p: plot_time_period_detail(typical_day, p),
         "典型日各电价时段供能与储能动作", "说明削峰策略在不同电价时段下的供能结构。", "分时运行页"),
        ("period_battery_dispatch_summary_latest.png", "不同电价时段储能充放电统计图", lambda p: plot_period_battery_summary(dispatch, p),
         "两种策略在峰平谷时段的充放电统计", "揭示价格套利策略和削峰优先策略的运行差异。", "策略机制页"),
    ]

    for file_name, title, plotter, comparison_object, key_message, report_usage in figures:
        plotter(figures_dir / file_name)
        add_explanation(explanations, file_name, title, comparison_object, key_message, report_usage)

    write_explanation_outputs(explanations, tables_dir, reports_dir)
    print("Latest dispatch figures completed.")
    print(f"Figures: {figures_dir}")
    print(f"Explanations: {tables_dir / 'figure_explanations.csv'}")
    print(f"Report: {reports_dir / 'latest_dispatch_visualization_report.md'}")


if __name__ == "__main__":
    main()
