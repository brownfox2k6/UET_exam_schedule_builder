"""Headless matplotlib exporters for CETP anytime convergence, distributions, and Stage-2 charts."""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal, Protocol, cast

import matplotlib

matplotlib.use("Agg")

from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from benchmarks.high_load_penalty_table import (
    HighLoadPenaltySensitivityRow,
    HighLoadPenaltySensitivityTable,
    SweepDimension,
    build_high_load_penalty_sensitivity_table,
)
from benchmarks.plot_data import (
    ConvergenceCurve,
    InstancePlotData,
    build_plot_data,
)
from benchmarks.store import BenchmarkRecord
from benchmarks.tables import BaselineReference, SummaryRow, load_labeled_records

PlotFormat = Literal["png", "pdf"]
FigureKind = Literal["convergence", "boxplot", "stage2"]


@dataclass(frozen=True, slots=True)
class _AlgorithmStyle:
    color: str
    linestyle: str
    marker: str


# Colorblind-friendly palette giving every standard algorithm a distinct style so
# DSATUR+X and ACO+X stay distinguishable even within the same labeled comparison series.
_STANDARD_ALGORITHM_STYLES: dict[str, _AlgorithmStyle] = {
    "DSATUR": _AlgorithmStyle("#0F172A", "-", "o"),
    "DSATUR+LS": _AlgorithmStyle("#0072B2", "-", "o"),
    "DSATUR+TS": _AlgorithmStyle("#D55E00", "-", "o"),
    "DSATUR+SA": _AlgorithmStyle("#009E73", "-", "o"),
    "DSATUR+LAHC": _AlgorithmStyle("#AA3377", "-", "o"),
    "DSATUR+GD": _AlgorithmStyle("#B8860B", "-", "o"),
    "ACO": _AlgorithmStyle("#475569", "--", "^"),
    "ACO+LS": _AlgorithmStyle("#56B4E9", "--", "^"),
    "ACO+TS": _AlgorithmStyle("#F97316", "--", "^"),
    "ACO+SA": _AlgorithmStyle("#66C2A5", "--", "^"),
    "ACO+LAHC": _AlgorithmStyle("#CC79A7", "--", "^"),
    "ACO+GD": _AlgorithmStyle("#E69F00", "--", "^"),
}
_FALLBACK_COLORS: tuple[str, ...] = (
    "#8C564B",
    "#7F7F7F",
    "#BCBD22",
    "#17BECF",
)
_SERIES_LINESTYLES: tuple[str, ...] = ("-", "--", ":", "-.")
_BASELINE_COLOR = "#475569"


@dataclass(frozen=True, slots=True)
class PlotOptions:
    """Configuration controlling output directory, formats, figure kinds, and styling."""

    output_directory: Path = Path("figures")
    formats: tuple[PlotFormat, ...] = ("png", "pdf")
    figures: tuple[FigureKind, ...] = ("convergence", "boxplot", "stage2")
    log_x: bool = False
    show_baseline: bool = False
    dpi: int = 300
    prefix: str | None = None


@dataclass(frozen=True, slots=True)
class _Stage2PanelSpecification:
    y_label: str
    precision: int
    row_value: Callable[[SummaryRow], float | None]
    baseline_value: Callable[[BaselineReference], int | None]


class _NamedSeriesGroup(Protocol):
    @property
    def series_label(self) -> str | None: ...

    @property
    def algorithm_name(self) -> str: ...


def _resolve_algorithm_style(algorithm_name: str, extra_index: dict[str, int]) -> _AlgorithmStyle:
    standard_style = _STANDARD_ALGORITHM_STYLES.get(algorithm_name)
    if standard_style is not None:
        return standard_style
    index = extra_index.setdefault(algorithm_name, len(extra_index))
    return _AlgorithmStyle(
        color=_FALLBACK_COLORS[index % len(_FALLBACK_COLORS)],
        linestyle="-",
        marker="s",
    )


def _series_index_map(instance_data: InstancePlotData) -> dict[str, int]:
    mapping: dict[str, int] = {}
    for curve in instance_data.convergence_curves:
        if curve.series_label is not None and curve.series_label not in mapping:
            mapping[curve.series_label] = len(mapping)
    return mapping


def _group_display_label(group: _NamedSeriesGroup, *, has_series_labels: bool) -> str:
    if has_series_labels and group.series_label is not None:
        return f"{group.series_label} · {group.algorithm_name}"
    return group.algorithm_name


def _baseline_display_label(
    baseline: BaselineReference,
    *,
    has_series_labels: bool,
    include_total: bool = False,
) -> str:
    base_name = (
        f"Official UET ({baseline.series_label})"
        if has_series_labels and baseline.series_label is not None
        else "Official UET"
    )
    if not include_total:
        return base_name
    if has_series_labels and baseline.series_label is not None:
        return f"Official UET ({baseline.series_label}: {baseline.total_penalty:.1f})"
    return f"Official UET ({baseline.total_penalty:.1f})"


def _create_figure(
    *, width: float, height: float, row_count: int = 1, sharex: bool = False
) -> tuple[Figure, list[Axes]]:
    figure = Figure(figsize=(width, height))
    FigureCanvasAgg(figure)
    axes_raw = figure.subplots(nrows=row_count, ncols=1, sharex=sharex)
    axes = (
        list(axes_raw)
        if isinstance(axes_raw, Sequence) or hasattr(axes_raw, "__iter__")
        else [axes_raw]
    )
    for axis in axes:
        axis.grid(True, linestyle=":", linewidth=0.7, alpha=0.55)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    return figure, axes


def _apply_outside_legend(axis: Axes) -> None:
    handles, labels = axis.get_legend_handles_labels()
    if handles:
        axis.legend(
            handles,
            labels,
            loc="upper left",
            bbox_to_anchor=(1.02, 1.0),
            frameon=False,
            fontsize=8.5,
        )


def _plot_baseline_horizontal_lines(
    axis: Axes,
    baselines: Sequence[BaselineReference],
    *,
    has_series_labels: bool,
) -> None:
    for index, baseline in enumerate(baselines):
        linestyle = _SERIES_LINESTYLES[index % len(_SERIES_LINESTYLES)]
        axis.axhline(
            baseline.total_penalty,
            color=_BASELINE_COLOR,
            linestyle=linestyle if index > 0 else "-.",
            linewidth=1.6,
            label=_baseline_display_label(
                baseline,
                has_series_labels=has_series_labels,
                include_total=True,
            ),
            zorder=2,
        )


def _annotate_infeasible_positions(
    axis: Axes,
    entries: Sequence[tuple[int, str]],
    *,
    y_position: float,
    fontsize: float,
) -> None:
    for position, message in entries:
        axis.text(
            position,
            y_position,
            message,
            ha="center",
            va="bottom",
            color="#B91C1C",
            fontsize=fontsize,
            fontweight="semibold",
        )


def _draw_labeled_bar(
    axis: Axes,
    *,
    position: int,
    value: float,
    annotation: str,
    color: str,
    edgecolor: str,
    linewidth: float,
    hatch: str | None = None,
) -> None:
    bar_container = axis.bar(
        position,
        value,
        width=0.62,
        color=color,
        alpha=0.85,
        edgecolor=edgecolor,
        hatch=hatch,
        linewidth=linewidth,
    )
    bar_height = float(bar_container.patches[0].get_height())
    axis.annotate(
        annotation,
        xy=(position, bar_height),
        xytext=(0, 3),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=7.5,
    )


def _deduplicate_stage_2_baselines(
    baselines: Sequence[BaselineReference],
) -> tuple[BaselineReference, ...]:
    filtered = [
        baseline
        for baseline in baselines
        if (
            baseline.room_count is not None
            or baseline.extra_campuses is not None
            or baseline.unused_capacity is not None
        )
    ]
    if not filtered:
        return ()
    unique_signatures = {
        (baseline.room_count, baseline.extra_campuses, baseline.unused_capacity)
        for baseline in filtered
    }
    if len(unique_signatures) == 1:
        return (replace(filtered[0], series_label=None),)
    deduplicated: list[BaselineReference] = []
    seen: set[tuple[str | None, int | None, int | None, int | None]] = set()
    for baseline in filtered:
        key = (
            baseline.series_label,
            baseline.room_count,
            baseline.extra_campuses,
            baseline.unused_capacity,
        )
        if key not in seen:
            seen.add(key)
            deduplicated.append(baseline)
    return tuple(deduplicated)


def render_convergence_figure(
    instance_data: InstancePlotData,
    *,
    log_x: bool = False,
    show_baseline: bool = False,
) -> Figure:
    """Render mean ± std anytime Stage-1 Penalty curves across seeds onto an Agg Figure."""
    figure, axes = _create_figure(width=8.6, height=5.0)
    axis = axes[0]

    series_indices = _series_index_map(instance_data)
    extra_style_indices: dict[str, int] = {}
    plotted_any_curve = False

    def resolve_linestyle(curve: ConvergenceCurve, base_linestyle: str) -> str:
        if instance_data.has_series_labels and curve.series_label is not None:
            return _SERIES_LINESTYLES[series_indices[curve.series_label] % len(_SERIES_LINESTYLES)]
        return base_linestyle

    for curve in instance_data.convergence_curves:
        style = _resolve_algorithm_style(curve.algorithm_name, extra_style_indices)
        label = _group_display_label(
            curve,
            has_series_labels=instance_data.has_series_labels,
        )
        linestyle = resolve_linestyle(curve, style.linestyle)
        if not curve.times:
            axis.plot(
                [],
                [],
                color=style.color,
                linestyle=linestyle,
                marker=style.marker,
                markersize=4.5,
                label=f"{label} (0/{curve.total_runs} feasible)",
            )
            continue

        plotted_any_curve = True
        times = list(curve.times)
        means = list(curve.means)
        lower_bounds = [
            max(0.0, mean_value - standard_deviation)
            for mean_value, standard_deviation in zip(
                curve.means, curve.standard_deviations, strict=True
            )
        ]
        upper_bounds = [
            mean_value + standard_deviation
            for mean_value, standard_deviation in zip(
                curve.means, curve.standard_deviations, strict=True
            )
        ]
        marker_interval = max(len(times) // 8, 1)
        axis.step(
            times,
            means,
            where="post",
            color=style.color,
            linestyle=linestyle,
            linewidth=2.0,
            marker=style.marker,
            markersize=4.0,
            markevery=marker_interval,
            label=label,
            zorder=3,
        )
        axis.fill_between(
            times,
            lower_bounds,
            upper_bounds,
            step="post",
            color=style.color,
            alpha=0.16,
            zorder=1,
        )

    if show_baseline and instance_data.baselines:
        _plot_baseline_horizontal_lines(
            axis,
            instance_data.baselines,
            has_series_labels=instance_data.has_series_labels,
        )

    if log_x and plotted_any_curve:
        axis.set_xscale("log")
        axis.set_xlabel("Wall-Clock Time (s, log scale)")
    else:
        axis.set_xlabel("Wall-Clock Time (s)")
    axis.set_ylabel("Stage-1 Penalty")
    axis.set_title(f"{instance_data.instance_name} — Anytime Stage-1 Penalty Convergence")

    if not plotted_any_curve:
        axis.text(
            0.5,
            0.5,
            "No Stage-1 feasible trajectories recorded",
            transform=axis.transAxes,
            ha="center",
            va="center",
            color="#991B1B",
            fontsize=11,
        )

    _apply_outside_legend(axis)
    figure.tight_layout()
    return figure


def render_boxplot_figure(
    instance_data: InstancePlotData,
    *,
    show_baseline: bool = False,
) -> Figure:
    """Render final feasible Stage-1 Penalty distribution boxplots across seeds."""
    group_count = max(len(instance_data.distributions), 1)
    width = max(7.5, min(14.0, 2.2 + 0.85 * group_count))
    figure, axes = _create_figure(width=width, height=5.0)
    axis = axes[0]

    extra_style_indices: dict[str, int] = {}
    tick_positions = list(range(1, len(instance_data.distributions) + 1))
    tick_labels = [
        _group_display_label(group, has_series_labels=instance_data.has_series_labels)
        for group in instance_data.distributions
    ]

    non_empty_values: list[list[float]] = []
    non_empty_positions: list[int] = []
    non_empty_colors: list[str] = []
    infeasible_entries: list[tuple[int, str]] = []

    for index, group in enumerate(instance_data.distributions, start=1):
        color = _resolve_algorithm_style(group.algorithm_name, extra_style_indices).color
        if not group.feasible_penalties:
            infeasible_entries.append((index, f"0/{group.total_runs}\nInfeasible"))
            continue
        values = list(group.feasible_penalties)
        non_empty_values.append(values)
        non_empty_positions.append(index)
        non_empty_colors.append(color)

        seed_count = len(values)
        if seed_count == 1:
            offsets = [0.0]
        else:
            offsets = [
                -0.12 + 0.24 * point_index / float(seed_count - 1)
                for point_index in range(seed_count)
            ]
        axis.scatter(
            [float(index) + offset for offset in offsets],
            values,
            color=color,
            alpha=0.75,
            s=22,
            zorder=4,
        )

    if non_empty_values:
        boxplot_artists = axis.boxplot(
            non_empty_values,
            positions=non_empty_positions,
            widths=0.52,
            patch_artist=True,
            showfliers=False,
        )
        for patch, color in zip(boxplot_artists["boxes"], non_empty_colors, strict=True):
            patch.set_facecolor(color)
            patch.set_alpha(0.28)
            patch.set_edgecolor(color)
            patch.set_linewidth(1.4)
        for median_line in boxplot_artists["medians"]:
            median_line.set_color("#111827")
            median_line.set_linewidth(1.8)

    if show_baseline and instance_data.baselines:
        _plot_baseline_horizontal_lines(
            axis,
            instance_data.baselines,
            has_series_labels=instance_data.has_series_labels,
        )
        _apply_outside_legend(axis)

    axis.set_xticks(tick_positions)
    axis.set_xticklabels(tick_labels, rotation=30, ha="right")
    axis.set_xlim(0.4, len(instance_data.distributions) + 0.6)

    y_minimum, y_maximum = axis.get_ylim()
    if not non_empty_values and not (show_baseline and instance_data.baselines):
        axis.set_ylim(0.0, 1.0)
        y_minimum, y_maximum = 0.0, 1.0

    infeasible_y_position = y_minimum + 0.06 * (y_maximum - y_minimum)
    _annotate_infeasible_positions(
        axis,
        infeasible_entries,
        y_position=infeasible_y_position,
        fontsize=8.0,
    )

    axis.set_ylabel("Stage-1 Penalty")
    axis.set_title(f"{instance_data.instance_name} — Final Stage-1 Penalty Distribution")
    figure.tight_layout()
    return figure


def render_stage_2_figure(instance_data: InstancePlotData) -> Figure | None:
    """Render Stage-2 Room Assignment bar charts, or None if Stage-2 was disabled."""
    enabled_rows = [row for row in instance_data.summary_rows if row.stage_2_enabled]
    if not enabled_rows:
        return None

    stage_2_baselines = _deduplicate_stage_2_baselines(instance_data.baselines)
    bar_count = len(enabled_rows) + len(stage_2_baselines)
    width = max(8.0, min(15.0, 2.5 + 0.9 * bar_count))
    figure, axes = _create_figure(width=width, height=7.8, row_count=3, sharex=True)

    extra_style_indices: dict[str, int] = {}
    x_positions = list(range(bar_count))
    x_labels = [
        _group_display_label(row, has_series_labels=instance_data.has_series_labels)
        for row in enabled_rows
    ] + [
        _baseline_display_label(baseline, has_series_labels=instance_data.has_series_labels)
        for baseline in stage_2_baselines
    ]

    panel_specifications: tuple[_Stage2PanelSpecification, ...] = (
        _Stage2PanelSpecification(
            y_label="Opened Rooms",
            precision=1,
            row_value=lambda row: row.room_count_mean,
            baseline_value=lambda baseline: baseline.room_count,
        ),
        _Stage2PanelSpecification(
            y_label="Extra Campuses",
            precision=2,
            row_value=lambda row: row.extra_campuses_mean,
            baseline_value=lambda baseline: baseline.extra_campuses,
        ),
        _Stage2PanelSpecification(
            y_label="Unused Seats",
            precision=1,
            row_value=lambda row: row.unused_capacity_mean,
            baseline_value=lambda baseline: baseline.unused_capacity,
        ),
    )

    for panel_index, specification in enumerate(panel_specifications):
        axis = axes[panel_index]
        positive_heights: list[float] = []
        infeasible_entries: list[tuple[int, str]] = []

        for position, row in enumerate(enabled_rows):
            color = _resolve_algorithm_style(row.algorithm_name, extra_style_indices).color
            value = specification.row_value(row) if row.stage_2_feasible_runs > 0 else None
            if value is not None:
                positive_heights.append(value)
                annotation = f"{value:.{specification.precision}f}"
                if row.stage_2_feasible_runs < row.total_runs:
                    annotation += f"\n({row.stage_2_feasible_runs}/{row.total_runs})"
                _draw_labeled_bar(
                    axis,
                    position=position,
                    value=value,
                    annotation=annotation,
                    color=color,
                    edgecolor="#1F2937",
                    linewidth=0.7,
                )
            else:
                infeasible_entries.append((position, "0%\nInfeasible"))

        for offset_index, baseline in enumerate(stage_2_baselines):
            position = len(enabled_rows) + offset_index
            raw_baseline_value = specification.baseline_value(baseline)
            if raw_baseline_value is None:
                continue
            baseline_value = float(raw_baseline_value)
            positive_heights.append(baseline_value)
            _draw_labeled_bar(
                axis,
                position=position,
                value=baseline_value,
                annotation=f"{int(raw_baseline_value)}",
                color="#94A3B8",
                edgecolor="#1E293B",
                hatch="//",
                linewidth=0.8,
            )

        upper_limit = max(1.0, max(positive_heights, default=0.0) * 1.22)
        axis.set_ylim(0.0, upper_limit)
        annotation_y_position = 0.04 * upper_limit
        _annotate_infeasible_positions(
            axis,
            infeasible_entries,
            y_position=annotation_y_position,
            fontsize=7.5,
        )
        axis.set_ylabel(specification.y_label)

    axes[0].set_title(f"{instance_data.instance_name} — Stage-2 Room Assignment Comparison")
    axes[-1].set_xticks(x_positions)
    axes[-1].set_xticklabels(x_labels, rotation=30, ha="right")
    axes[-1].set_xlim(-0.6, bar_count - 0.4)
    figure.tight_layout()
    return figure


def _sanitize_filename_token(text: str) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_")
    return sanitized or "instance"


def _save_figure(figure: Figure, target_path: Path, *, plot_format: PlotFormat, dpi: int) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if plot_format == "png":
        figure.savefig(target_path, format="png", dpi=dpi, bbox_inches="tight")
    else:
        figure.savefig(target_path, format="pdf", bbox_inches="tight")


def generate_plots(
    records: Sequence[BenchmarkRecord] | Sequence[tuple[str | None, BenchmarkRecord]],
    *,
    options: PlotOptions | None = None,
    algorithms: Sequence[str] | None = None,
) -> tuple[Path, ...]:
    """Generate and save requested thesis figures to ``options.output_directory``."""
    active_options = options if options is not None else PlotOptions()
    if active_options.dpi <= 0:
        raise ValueError(f"dpi must be positive, got {active_options.dpi}")
    if not active_options.formats:
        raise ValueError("formats must specify at least one output format ('png' or 'pdf')")
    if not active_options.figures:
        raise ValueError("figures must specify at least one figure kind")

    instance_bundles = build_plot_data(
        records,
        algorithms=algorithms,
        log_x=active_options.log_x,
    )
    prefix_token = (
        f"{_sanitize_filename_token(active_options.prefix)}_"
        if active_options.prefix is not None and active_options.prefix.strip()
        else ""
    )

    written_paths: list[Path] = []
    for instance_data in instance_bundles:
        instance_token = _sanitize_filename_token(instance_data.instance_name)
        for figure_kind in active_options.figures:
            figure: Figure | None
            if figure_kind == "convergence":
                figure = render_convergence_figure(
                    instance_data,
                    log_x=active_options.log_x,
                    show_baseline=active_options.show_baseline,
                )
            elif figure_kind == "boxplot":
                figure = render_boxplot_figure(
                    instance_data,
                    show_baseline=active_options.show_baseline,
                )
            else:
                figure = render_stage_2_figure(instance_data)

            if figure is None:
                continue

            for plot_format in active_options.formats:
                output_path = (
                    active_options.output_directory
                    / f"{prefix_token}{instance_token}_{figure_kind}.{plot_format}"
                )
                _save_figure(figure, output_path, plot_format=plot_format, dpi=active_options.dpi)
                written_paths.append(output_path)

    return tuple(written_paths)


def _plot_high_load_panel(
    axis: Axes,
    panel_rows: Sequence[HighLoadPenaltySensitivityRow],
    *,
    sweep_dimension: SweepDimension,
    extra_style_index: dict[str, int],
) -> None:
    feasibility_axis = axis.twinx()
    feasibility_axis.spines["top"].set_visible(False)

    algorithm_names: list[str] = []
    for row in panel_rows:
        if row.algorithm_name not in algorithm_names:
            algorithm_names.append(row.algorithm_name)

    for algorithm_name in algorithm_names:
        algorithm_rows = [row for row in panel_rows if row.algorithm_name == algorithm_name]
        style = _resolve_algorithm_style(algorithm_name, extra_style_index)
        x_values = [
            (
                row.high_load_threshold
                if sweep_dimension == "threshold"
                else row.high_load_penalty_weight
            )
            for row in algorithm_rows
        ]
        proximity_points = [
            (x_value, row.proximity_penalty_mean)
            for x_value, row in zip(x_values, algorithm_rows, strict=True)
            if row.proximity_penalty_mean is not None
        ]
        feasibility_points = [
            (x_value, row.stage_2_feasibility_percent)
            for x_value, row in zip(x_values, algorithm_rows, strict=True)
            if row.stage_2_feasibility_percent is not None
        ]
        if proximity_points:
            axis.plot(
                [point[0] for point in proximity_points],
                [point[1] for point in proximity_points],
                color=style.color,
                linestyle="-",
                marker=style.marker,
                linewidth=2.0,
                markersize=6.0,
                label=f"{algorithm_name} ($F_{{\\text{{prox}}}}$)",
            )
        if feasibility_points:
            feasibility_axis.plot(
                [point[0] for point in feasibility_points],
                [point[1] for point in feasibility_points],
                color=style.color,
                linestyle="--",
                marker=style.marker,
                markerfacecolor="white",
                linewidth=1.6,
                markersize=6.0,
                label=f"{algorithm_name} (S2 Feas. %)",
            )

    if sweep_dimension == "threshold":
        fixed_weight = panel_rows[0].high_load_penalty_weight
        axis.set_xlabel(r"High-Load Threshold ($\theta_{\mathrm{hlp}}$)")
        axis.set_title(rf"Threshold Sweep ($w_{{\mathrm{{hlp}}}} = {fixed_weight:g}$)")
    elif sweep_dimension == "weight":
        fixed_threshold = panel_rows[0].high_load_threshold
        axis.set_xlabel(r"High-Load Penalty Weight ($w_{\mathrm{hlp}}$)")
        axis.set_title(rf"Weight Sweep ($\theta_{{\mathrm{{hlp}}}} = {fixed_threshold:g}$)")
    else:
        unique_thresholds = {round(row.high_load_threshold, 9) for row in panel_rows}
        axis.set_xlabel(r"High-Load Penalty Weight ($w_{\mathrm{hlp}}$)")
        if len(unique_thresholds) == 1:
            fixed_threshold = panel_rows[0].high_load_threshold
            axis.set_title(rf"HLP Comparison ($\theta_{{\mathrm{{hlp}}}} = {fixed_threshold:g}$)")
        else:
            axis.set_title("HLP Comparison")

    axis.set_ylabel(r"Proximity Penalty ($F_{\mathrm{prox}}$)")
    feasibility_axis.set_ylabel("Stage-2 Feasibility (%)")
    feasibility_axis.set_ylim(-5.0, 108.0)

    left_handles, left_labels = axis.get_legend_handles_labels()
    right_handles, right_labels = feasibility_axis.get_legend_handles_labels()
    if left_handles or right_handles:
        axis.legend(
            left_handles + right_handles,
            left_labels + right_labels,
            loc="upper left",
            bbox_to_anchor=(1.12, 1.0),
            frameon=False,
            fontsize=8.0,
        )


def render_high_load_penalty_sensitivity_figure(
    table: HighLoadPenaltySensitivityTable,
    *,
    instance_name: str,
) -> Figure | None:
    """Render a high-load penalty trade-off figure (Proximity Penalty vs. Stage-2 Feasibility %)."""
    instance_rows = [row for row in table.rows if row.instance_name == instance_name]
    if not instance_rows:
        return None

    dimensions: list[SweepDimension] = []
    for row in instance_rows:
        if row.sweep_dimension not in dimensions:
            dimensions.append(row.sweep_dimension)

    figure, axes = _create_figure(
        width=9.2,
        height=4.2 * len(dimensions),
        row_count=len(dimensions),
    )
    extra_style_index: dict[str, int] = {}
    for axis, dimension in zip(axes, dimensions, strict=True):
        panel_rows = [row for row in instance_rows if row.sweep_dimension == dimension]
        _plot_high_load_panel(
            axis,
            panel_rows,
            sweep_dimension=dimension,
            extra_style_index=extra_style_index,
        )

    figure.suptitle(
        f"{instance_name} — HLP Sensitivity Trade-off "
        r"($F_{\mathrm{prox}}$ vs. Stage-2 Feasibility)"
    )
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    return figure


def generate_high_load_penalty_sensitivity_plots(
    records: Sequence[BenchmarkRecord] | Sequence[tuple[str | None, BenchmarkRecord]],
    *,
    options: PlotOptions | None = None,
    algorithms: Sequence[str] | None = None,
) -> tuple[Path, ...]:
    """Generate and save high-load penalty trade-off figures to ``options.output_directory``."""
    active_options = options if options is not None else PlotOptions()
    if active_options.dpi <= 0:
        raise ValueError(f"dpi must be positive, got {active_options.dpi}")
    if not active_options.formats:
        raise ValueError("formats must specify at least one output format ('png' or 'pdf')")

    flat_records = [entry[1] if isinstance(entry, tuple) else entry for entry in records]
    table = build_high_load_penalty_sensitivity_table(flat_records, algorithms=algorithms)

    instance_names: list[str] = []
    for row in table.rows:
        if row.instance_name not in instance_names:
            instance_names.append(row.instance_name)

    prefix_token = (
        f"{_sanitize_filename_token(active_options.prefix)}_"
        if active_options.prefix is not None and active_options.prefix.strip()
        else ""
    )

    written_paths: list[Path] = []
    for instance_name in instance_names:
        figure = render_high_load_penalty_sensitivity_figure(table, instance_name=instance_name)
        if figure is None:
            continue
        instance_token = _sanitize_filename_token(instance_name)
        for plot_format in active_options.formats:
            output_path = (
                active_options.output_directory
                / f"{prefix_token}{instance_token}_high_load_penalty_sensitivity.{plot_format}"
            )
            _save_figure(figure, output_path, plot_format=plot_format, dpi=active_options.dpi)
            written_paths.append(output_path)

    return tuple(written_paths)


def _parse_choice_tokens(
    raw_values: Sequence[str],
    allowed_choices: Sequence[str],
    option_name: str,
) -> tuple[str, ...]:
    tokens: list[str] = []
    seen: set[str] = set()
    allowed_set = set(allowed_choices)
    for raw_value in raw_values:
        for piece in raw_value.split(","):
            stripped = piece.strip().lower()
            if not stripped:
                continue
            if stripped not in allowed_set:
                raise ValueError(
                    f"Unknown {option_name} value {stripped!r}; "
                    f"expected subset of {list(allowed_choices)}"
                )
            if stripped not in seen:
                seen.add(stripped)
                tokens.append(stripped)
    if not tokens:
        raise ValueError(f"{option_name} must specify at least one value")
    return tuple(tokens)


def build_plots_argument_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the headless CETP benchmark visualization CLI."""
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks.plots",
        description=(
            "Generate headless PNG/PDF anytime convergence curves, boxplots, and Stage-2 charts "
            "from saved benchmark JSONL files."
        ),
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help=(
            "One or more JSONL paths or label=path.jsonl specifications "
            "(e.g. HLP=500=results/main.jsonl)."
        ),
    )
    parser.add_argument(
        "--output-dir",
        dest="output_directory",
        type=Path,
        default=Path("figures"),
        help="Directory to write generated PNG/PDF figures (default: figures).",
    )
    parser.add_argument(
        "--formats",
        nargs="+",
        default=["png", "pdf"],
        help="Output image formats: subset of png, pdf (space- or comma-separated).",
    )
    parser.add_argument(
        "--figures",
        nargs="+",
        default=["convergence", "boxplot", "stage2"],
        help="Figure kinds to generate: subset of convergence, boxplot, stage2.",
    )
    parser.add_argument(
        "--algorithms",
        nargs="+",
        default=None,
        help="Optional subset of algorithm names to include (space- or comma-separated).",
    )
    parser.add_argument(
        "--log-x",
        action="store_true",
        help="Plot wall-clock time on a logarithmic x-axis for convergence curves.",
    )
    parser.add_argument(
        "--show-baseline",
        action="store_true",
        help="Overlay baseline.total_penalty reference lines on convergence curves and boxplots.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Output resolution in DPI for PNG exports (default: 300).",
    )
    parser.add_argument(
        "--prefix",
        default=None,
        help="Optional filename prefix prepended to saved figure filenames.",
    )
    parser.add_argument(
        "--high-load-penalty-sensitivity",
        action="store_true",
        help=(
            "Generate high-load penalty sensitivity trade-off curves (Proximity Penalty vs. "
            "Stage-2 feasibility %%) from sensitivity JSONL output instead of standard plots."
        ),
    )
    return parser


def run_plots_cli(argv: Sequence[str] | None = None) -> tuple[Path, ...]:
    """Parse plotting CLI arguments, generate figures headlessly, and return saved paths."""
    parser = build_plots_argument_parser()
    parsed = parser.parse_args(list(argv) if argv is not None else None)

    formats = cast(
        tuple[PlotFormat, ...],
        _parse_choice_tokens(parsed.formats, ("png", "pdf"), "--formats"),
    )
    figures = cast(
        tuple[FigureKind, ...],
        _parse_choice_tokens(parsed.figures, ("convergence", "boxplot", "stage2"), "--figures"),
    )
    records = load_labeled_records(parsed.inputs)
    options = PlotOptions(
        output_directory=parsed.output_directory,
        formats=formats,
        figures=figures,
        log_x=parsed.log_x,
        show_baseline=parsed.show_baseline,
        dpi=parsed.dpi,
        prefix=parsed.prefix,
    )
    written_paths = (
        generate_high_load_penalty_sensitivity_plots(
            records, options=options, algorithms=parsed.algorithms
        )
        if parsed.high_load_penalty_sensitivity
        else generate_plots(records, options=options, algorithms=parsed.algorithms)
    )
    for path in written_paths:
        print(path)
    return written_paths


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning POSIX exit code 0 on success or 2 on validation errors."""
    try:
        run_plots_cli(argv)
    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    return 0


__all__ = [
    "FigureKind",
    "PlotFormat",
    "PlotOptions",
    "build_plots_argument_parser",
    "generate_high_load_penalty_sensitivity_plots",
    "generate_plots",
    "main",
    "render_boxplot_figure",
    "render_convergence_figure",
    "render_high_load_penalty_sensitivity_figure",
    "render_stage_2_figure",
    "run_plots_cli",
]

if __name__ == "__main__":
    raise SystemExit(main())
