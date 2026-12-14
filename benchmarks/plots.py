"""Headless matplotlib exporters for CETP anytime convergence, distributions, and Stage-2 charts."""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

import matplotlib

matplotlib.use("Agg")

from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from benchmarks.plot_data import (
    ConvergenceCurve,
    InstancePlotData,
    build_plot_data,
)
from benchmarks.store import BenchmarkRecord
from benchmarks.tables import BaselineReference, SummaryRow, load_labeled_records

PlotFormat = Literal["png", "pdf"]
FigureKind = Literal["convergence", "boxplot", "stage2"]

# Colorblind-friendly palette giving every standard algorithm a distinct tone so
# DSATUR+X and ACO+X stay distinguishable even within the same labeled comparison series.
_STANDARD_ALGORITHM_COLORS: dict[str, str] = {
    "DSATUR": "#0F172A",
    "DSATUR+LS": "#0072B2",
    "DSATUR+TS": "#D55E00",
    "DSATUR+SA": "#009E73",
    "DSATUR+LAHC": "#AA3377",
    "DSATUR+GD": "#B8860B",
    "ACO": "#475569",
    "ACO+LS": "#56B4E9",
    "ACO+TS": "#F97316",
    "ACO+SA": "#66C2A5",
    "ACO+LAHC": "#CC79A7",
    "ACO+GD": "#E69F00",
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
class _Stage2PanelSpec:
    y_label: str
    precision: int
    row_value: Callable[[SummaryRow], float | None]
    baseline_value: Callable[[BaselineReference], int | None]


def _algorithm_color(algorithm_name: str, extra_index: dict[str, int]) -> str:
    standard_color = _STANDARD_ALGORITHM_COLORS.get(algorithm_name)
    if standard_color is not None:
        return standard_color
    index = extra_index.setdefault(algorithm_name, len(extra_index))
    return _FALLBACK_COLORS[index % len(_FALLBACK_COLORS)]


def _series_index_map(instance_data: InstancePlotData) -> dict[str, int]:
    mapping: dict[str, int] = {}
    for curve in instance_data.convergence_curves:
        if curve.series_label is not None and curve.series_label not in mapping:
            mapping[curve.series_label] = len(mapping)
    return mapping


def _group_display_label(
    algorithm_name: str,
    series_label: str | None,
    *,
    has_series_labels: bool,
) -> str:
    if has_series_labels and series_label is not None:
        return f"{series_label} · {algorithm_name}"
    return algorithm_name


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
    extra_color_indices: dict[str, int] = {}
    plotted_any_curve = False

    def resolve_linestyle(curve: ConvergenceCurve) -> str:
        if instance_data.has_series_labels and curve.series_label is not None:
            return _SERIES_LINESTYLES[series_indices[curve.series_label] % len(_SERIES_LINESTYLES)]
        return "--" if curve.algorithm_name.startswith("ACO") else "-"

    for curve in instance_data.convergence_curves:
        color = _algorithm_color(curve.algorithm_name, extra_color_indices)
        label = _group_display_label(
            curve.algorithm_name,
            curve.series_label,
            has_series_labels=instance_data.has_series_labels,
        )
        marker = "^" if curve.algorithm_name.startswith("ACO") else "o"
        if not curve.times:
            axis.plot(
                [],
                [],
                color=color,
                linestyle=resolve_linestyle(curve),
                marker=marker,
                markersize=4.5,
                label=f"{label} (0/{curve.total_runs} feas)",
            )
            continue

        plotted_any_curve = True
        linestyle = resolve_linestyle(curve)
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
            color=color,
            linestyle=linestyle,
            linewidth=2.0,
            marker=marker,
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
            color=color,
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

    extra_color_indices: dict[str, int] = {}
    tick_positions = list(range(1, len(instance_data.distributions) + 1))
    tick_labels = [
        _group_display_label(
            group.algorithm_name,
            group.series_label,
            has_series_labels=instance_data.has_series_labels,
        )
        for group in instance_data.distributions
    ]

    non_empty_values: list[list[float]] = []
    non_empty_positions: list[int] = []
    non_empty_colors: list[str] = []
    infeasible_indices: list[int] = []

    for index, group in enumerate(instance_data.distributions, start=1):
        color = _algorithm_color(group.algorithm_name, extra_color_indices)
        if not group.feasible_penalties:
            infeasible_indices.append(index)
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

    y_min, y_max = axis.get_ylim()
    if not non_empty_values and not (show_baseline and instance_data.baselines):
        axis.set_ylim(0.0, 1.0)
        y_min, y_max = 0.0, 1.0

    infeasible_y = y_min + 0.06 * (y_max - y_min)
    for position in infeasible_indices:
        axis.text(
            position,
            infeasible_y,
            "0/N\nInfeasible",
            ha="center",
            va="bottom",
            color="#B91C1C",
            fontsize=8.0,
            fontweight="semibold",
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

    stage_2_baselines = [
        baseline for baseline in instance_data.baselines if baseline.room_count is not None
    ]
    total_slots = len(enabled_rows) + len(stage_2_baselines)
    width = max(8.0, min(15.0, 2.5 + 0.9 * total_slots))
    figure, axes = _create_figure(width=width, height=7.8, row_count=3, sharex=True)

    extra_color_indices: dict[str, int] = {}
    x_positions = list(range(total_slots))
    x_labels = [
        _group_display_label(
            row.algorithm_name,
            row.series_label,
            has_series_labels=instance_data.has_series_labels,
        )
        for row in enabled_rows
    ] + [
        _baseline_display_label(baseline, has_series_labels=instance_data.has_series_labels)
        for baseline in stage_2_baselines
    ]

    panel_specs: tuple[_Stage2PanelSpec, ...] = (
        _Stage2PanelSpec(
            y_label="Opened Rooms",
            precision=1,
            row_value=lambda row: row.room_count_mean,
            baseline_value=lambda baseline: baseline.room_count,
        ),
        _Stage2PanelSpec(
            y_label="Extra Campuses",
            precision=2,
            row_value=lambda row: row.extra_campuses_mean,
            baseline_value=lambda baseline: baseline.extra_campuses,
        ),
        _Stage2PanelSpec(
            y_label="Unused Seats",
            precision=1,
            row_value=lambda row: row.unused_capacity_mean,
            baseline_value=lambda baseline: baseline.unused_capacity,
        ),
    )

    for panel_index, spec in enumerate(panel_specs):
        axis = axes[panel_index]
        positive_heights: list[float] = []
        infeasible_positions: list[int] = []

        for position, row in enumerate(enabled_rows):
            color = _algorithm_color(row.algorithm_name, extra_color_indices)
            value = spec.row_value(row) if row.stage_2_feasible_runs > 0 else None
            if value is not None:
                positive_heights.append(value)
                bar_container = axis.bar(
                    position,
                    value,
                    width=0.62,
                    color=color,
                    alpha=0.85,
                    edgecolor="#1F2937",
                    linewidth=0.7,
                )
                bar_height = float(bar_container.patches[0].get_height())
                annotation = f"{value:.{spec.precision}f}"
                if row.stage_2_feasible_runs < row.total_runs:
                    annotation += f"\n({row.stage_2_feasible_runs}/{row.total_runs})"
                axis.annotate(
                    annotation,
                    xy=(position, bar_height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )
            else:
                infeasible_positions.append(position)

        for offset_index, baseline in enumerate(stage_2_baselines):
            position = len(enabled_rows) + offset_index
            raw_baseline_value = spec.baseline_value(baseline)
            if raw_baseline_value is None:
                continue
            baseline_value = float(raw_baseline_value)
            positive_heights.append(baseline_value)
            axis.bar(
                position,
                baseline_value,
                width=0.62,
                color="#94A3B8",
                alpha=0.85,
                edgecolor="#1E293B",
                hatch="//",
                linewidth=0.8,
            )
            axis.annotate(
                f"{int(raw_baseline_value)}",
                xy=(position, baseline_value),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

        upper_limit = max(1.0, max(positive_heights, default=0.0) * 1.22)
        axis.set_ylim(0.0, upper_limit)
        annotation_y = 0.04 * upper_limit
        for position in infeasible_positions:
            axis.text(
                position,
                annotation_y,
                "0%\nInfeasible",
                ha="center",
                va="bottom",
                color="#B91C1C",
                fontsize=7.5,
                fontweight="semibold",
            )
        axis.set_ylabel(spec.y_label)

    axes[0].set_title(f"{instance_data.instance_name} — Stage-2 Room Assignment Comparison")
    axes[-1].set_xticks(x_positions)
    axes[-1].set_xticklabels(x_labels, rotation=30, ha="right")
    axes[-1].set_xlim(-0.6, total_slots - 0.4)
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
            "One or more JSONL paths or label=path.jsonl specs (e.g. HLP=500=results/main.jsonl)."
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
    written_paths = generate_plots(records, options=options, algorithms=parsed.algorithms)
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
    "generate_plots",
    "main",
    "render_boxplot_figure",
    "render_convergence_figure",
    "render_stage_2_figure",
    "run_plots_cli",
]

if __name__ == "__main__":
    raise SystemExit(main())
