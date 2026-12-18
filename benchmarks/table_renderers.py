"""Markdown, CSV, and LaTeX booktabs renderers for aggregated CETP benchmark tables."""

from __future__ import annotations

import csv
import io
import math
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from benchmarks.tables import BaselineReference, BenchmarkSummaryTable, SummaryRow

ExportFormat = Literal["markdown", "csv", "latex"]

_LATEX_REPLACEMENTS: dict[str, str] = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
    "+": "{+}",
}


@dataclass(frozen=True, slots=True)
class LatexTableOptions:
    """Optional caption and label metadata for rendered LaTeX ``booktabs`` tables."""

    caption: str | None = None
    label: str | None = None


@dataclass(frozen=True, slots=True)
class _ColumnDefinition:
    header: str
    latex_header: str
    alignment: Literal["left", "right"]


@dataclass(frozen=True, slots=True)
class _DisplayGroup:
    rows: tuple[tuple[str, ...], ...]


def escape_latex(text: str) -> str:
    """Escape LaTeX special characters cleanly without double-escaping."""
    return "".join(_LATEX_REPLACEMENTS.get(character, character) for character in text)


def _display_columns(has_series_labels: bool) -> tuple[_ColumnDefinition, ...]:
    columns: list[_ColumnDefinition] = [
        _ColumnDefinition(header="Instance", latex_header="Instance", alignment="left")
    ]
    if has_series_labels:
        columns.append(_ColumnDefinition(header="Series", latex_header="Series", alignment="left"))
    columns.extend(
        [
            _ColumnDefinition(header="Algorithm", latex_header="Algorithm", alignment="left"),
            _ColumnDefinition(header="S1 Feas", latex_header="S1 Feas", alignment="right"),
            _ColumnDefinition(header="Best", latex_header="Best", alignment="right"),
            _ColumnDefinition(
                header="Mean ± Std", latex_header=r"Mean $\pm$ Std", alignment="right"
            ),
            _ColumnDefinition(
                header="Prox Mean ± Std",
                latex_header=r"$F_{\text{prox}}$ Mean $\pm$ Std",
                alignment="right",
            ),
            _ColumnDefinition(
                header="HLP Mean",
                latex_header=r"$F_{\text{hlp}}$ Mean",
                alignment="right",
            ),
            _ColumnDefinition(header="Median", latex_header="Median", alignment="right"),
            _ColumnDefinition(
                header="Gap vs. DSATUR (%)",
                latex_header=r"Gap vs. DSATUR (\%)",
                alignment="right",
            ),
            _ColumnDefinition(header="S2 Feas", latex_header="S2 Feas", alignment="right"),
            _ColumnDefinition(header="S2 Opt", latex_header="S2 Opt", alignment="right"),
            _ColumnDefinition(
                header="S2 Slot Opt (%)",
                latex_header=r"S2 Slot Opt (\%)",
                alignment="right",
            ),
            _ColumnDefinition(header="S2 Gap", latex_header="S2 Gap", alignment="right"),
            _ColumnDefinition(header="Rooms", latex_header="Rooms", alignment="right"),
            _ColumnDefinition(
                header="Extra Campuses", latex_header="Extra Campuses", alignment="right"
            ),
            _ColumnDefinition(
                header="Unused Seats", latex_header="Unused Seats", alignment="right"
            ),
            _ColumnDefinition(header="S1 Time (s)", latex_header="S1 Time (s)", alignment="right"),
            _ColumnDefinition(header="S2 Time (s)", latex_header="S2 Time (s)", alignment="right"),
        ]
    )
    return tuple(columns)


def format_optional_float(value: float | None, precision: int, missing: str) -> str:
    if value is None:
        return missing
    return f"{value:.{precision}f}"


def format_mean_and_standard_deviation(
    mean_value: float | None,
    standard_deviation: float | None,
    *,
    plus_minus: str,
    missing: str,
) -> str:
    if mean_value is None:
        return missing
    standard_deviation_text = (
        f"{standard_deviation:.2f}" if standard_deviation is not None else "0.00"
    )
    return f"{mean_value:.2f} {plus_minus} {standard_deviation_text}"


def format_signed_percent(value: float | None, *, latex: bool, missing: str) -> str:
    if value is None:
        return missing
    raw_gap = "0.00%" if abs(value) < 1e-12 else f"{value:+.2f}%"
    return escape_latex(raw_gap) if latex else raw_gap


def _format_metric_with_gap(
    value: float | None,
    precision: int,
    gap_percent: float | None,
    *,
    latex: bool,
    missing: str,
) -> str:
    if value is None:
        return missing
    base_text = f"{value:.{precision}f}"
    if gap_percent is None:
        return base_text
    return f"{base_text} ({format_signed_percent(gap_percent, latex=latex, missing=missing)})"


def _format_baseline_stage_2_feasibility(baseline: BaselineReference, missing: str) -> str:
    feasible = baseline.stage_2_feasible
    if feasible is None:
        return missing
    if feasible:
        return "Yes"
    return f"No ({baseline.shared_room_conflicts} shared)"


def _rows_grouped_by_instance(
    table: BenchmarkSummaryTable,
    *,
    include_baseline: bool,
) -> list[tuple[list[BaselineReference], list[SummaryRow]]]:
    instance_names: list[str] = []
    seen_instances: set[str] = set()
    for row in table.rows:
        if row.instance_name not in seen_instances:
            seen_instances.add(row.instance_name)
            instance_names.append(row.instance_name)

    groups: list[tuple[list[BaselineReference], list[SummaryRow]]] = []
    for instance_name in instance_names:
        instance_baselines = (
            [baseline for baseline in table.baselines if baseline.instance_name == instance_name]
            if include_baseline
            else []
        )
        instance_rows = [row for row in table.rows if row.instance_name == instance_name]
        groups.append((instance_baselines, instance_rows))
    return groups


def _format_display_groups(
    table: BenchmarkSummaryTable,
    *,
    include_baseline: bool,
    latex: bool,
) -> tuple[_DisplayGroup, ...]:
    missing = "---" if latex else "—"
    plus_minus = r"$\pm$" if latex else "±"

    def wrap_text(value: str) -> str:
        return escape_latex(value) if latex else value

    def wrap_bold(value: str, highlight: bool) -> str:
        if not highlight or value == missing:
            return value
        return f"\\textbf{{{value}}}" if latex else f"**{value}**"

    rendered_groups: list[_DisplayGroup] = []
    for baselines, rows in _rows_grouped_by_instance(table, include_baseline=include_baseline):
        group_rows: list[tuple[str, ...]] = []
        for baseline in baselines:
            series_cell = (
                (
                    wrap_text(baseline.series_label)
                    if baseline.series_label is not None
                    else missing,
                )
                if table.has_series_labels
                else ()
            )
            group_rows.append(
                (
                    wrap_text(baseline.instance_name),
                    *series_cell,
                    wrap_text("Official UET (Audit)"),
                    "Yes" if baseline.stage_1_feasible else "No",
                    f"{baseline.total_penalty:.2f}",
                    missing,
                    f"{baseline.proximity_penalty:.2f}",
                    f"{baseline.high_load_penalty:.2f}",
                    missing,
                    missing,
                    wrap_text(_format_baseline_stage_2_feasibility(baseline, missing)),
                    missing,
                    missing,
                    missing,
                    str(baseline.room_count) if baseline.room_count is not None else missing,
                    (
                        str(baseline.extra_campuses)
                        if baseline.extra_campuses is not None
                        else missing
                    ),
                    (
                        str(baseline.unused_capacity)
                        if baseline.unused_capacity is not None
                        else missing
                    ),
                    missing,
                    missing,
                )
            )
        for row in rows:
            series_cell = (
                (wrap_text(row.series_label) if row.series_label is not None else missing,)
                if table.has_series_labels
                else ()
            )
            best_text = wrap_bold(
                format_optional_float(row.penalty_best, 2, missing), row.is_best_penalty
            )
            mean_standard_deviation_text = wrap_bold(
                format_mean_and_standard_deviation(
                    row.penalty_mean,
                    row.penalty_standard_deviation,
                    plus_minus=plus_minus,
                    missing=missing,
                ),
                row.is_best_mean,
            )
            stage_2_feasible_text = (
                f"{row.stage_2_feasible_runs}/{row.total_runs}" if row.stage_2_enabled else missing
            )
            stage_2_optimal_text = (
                f"{row.stage_2_optimal_runs}/{row.total_runs}" if row.stage_2_enabled else missing
            )
            if row.stage_2_enabled and row.stage_2_slot_optimal_rate_percent is not None:
                stage_2_slot_optimal_text = (
                    rf"{row.stage_2_slot_optimal_rate_percent:.1f}\%"
                    if latex
                    else f"{row.stage_2_slot_optimal_rate_percent:.1f}%"
                )
            else:
                stage_2_slot_optimal_text = missing
            stage_2_gap_text = (
                format_optional_float(row.stage_2_total_objective_gap_mean, 2, missing)
                if row.stage_2_enabled
                else missing
            )
            stage_2_time_text = (
                format_optional_float(row.stage_2_time_mean, 2, missing)
                if row.stage_2_enabled
                else missing
            )
            group_rows.append(
                (
                    wrap_text(row.instance_name),
                    *series_cell,
                    wrap_text(row.algorithm_name),
                    f"{row.stage_1_feasible_runs}/{row.total_runs}",
                    best_text,
                    mean_standard_deviation_text,
                    format_mean_and_standard_deviation(
                        row.proximity_penalty_mean,
                        row.proximity_penalty_standard_deviation,
                        plus_minus=plus_minus,
                        missing=missing,
                    ),
                    format_optional_float(row.high_load_penalty_mean, 2, missing),
                    format_optional_float(row.penalty_median, 2, missing),
                    format_signed_percent(row.mean_gap_percent, latex=latex, missing=missing),
                    stage_2_feasible_text,
                    stage_2_optimal_text,
                    stage_2_slot_optimal_text,
                    stage_2_gap_text,
                    _format_metric_with_gap(
                        row.room_count_mean,
                        1,
                        row.room_count_gap_percent,
                        latex=latex,
                        missing=missing,
                    ),
                    _format_metric_with_gap(
                        row.extra_campuses_mean,
                        2,
                        row.extra_campuses_gap_percent,
                        latex=latex,
                        missing=missing,
                    ),
                    _format_metric_with_gap(
                        row.unused_capacity_mean,
                        1,
                        row.unused_capacity_gap_percent,
                        latex=latex,
                        missing=missing,
                    ),
                    format_optional_float(row.stage_1_time_mean, 2, missing),
                    stage_2_time_text,
                )
            )
        rendered_groups.append(_DisplayGroup(rows=tuple(group_rows)))
    return tuple(rendered_groups)


def _auditing_reference_note(
    table: BenchmarkSummaryTable,
    *,
    include_baseline: bool,
) -> str | None:
    if not include_baseline:
        return None
    included_baselines = [
        baseline
        for baselines, _rows in _rows_grouped_by_instance(table, include_baseline=True)
        for baseline in baselines
    ]
    if not included_baselines:
        return None
    has_hard_violations = any(
        (not baseline.stage_1_feasible) or (baseline.stage_2_feasible is False)
        for baseline in included_baselines
    )
    violation_clause = " (contains hard-constraint violations)" if has_hard_violations else ""
    return (
        f"Note: Official UET (Audit) is an auditing reference only{violation_clause} "
        "and is excluded from Gap vs. DSATUR (%) denominators."
    )


def render_markdown_table(
    table: BenchmarkSummaryTable,
    *,
    include_baseline: bool = True,
) -> str:
    """Render an aggregated ``BenchmarkSummaryTable`` as a Markdown table."""
    columns = _display_columns(table.has_series_labels)
    headers = [column.header for column in columns]
    alignments = [":---" if column.alignment == "left" else "---:" for column in columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(alignments) + " |",
    ]
    for group in _format_display_groups(table, include_baseline=include_baseline, latex=False):
        for cells in group.rows:
            lines.append("| " + " | ".join(cells) + " |")
    auditing_note = _auditing_reference_note(table, include_baseline=include_baseline)
    if auditing_note is not None:
        lines.extend(["", f"*{auditing_note}*"])
    return "\n".join(lines) + "\n"


def render_latex_table(
    table: BenchmarkSummaryTable,
    *,
    include_baseline: bool = True,
    options: LatexTableOptions | None = None,
) -> str:
    """Render an aggregated ``BenchmarkSummaryTable`` as a LaTeX ``booktabs`` table."""
    active_options = options if options is not None else LatexTableOptions()
    columns = _display_columns(table.has_series_labels)
    headers = [column.latex_header for column in columns]
    column_specification = "".join("l" if column.alignment == "left" else "r" for column in columns)
    rendered_caption = (
        escape_latex(active_options.caption)
        if active_options.caption is not None
        else "CETP Stage-1 and Stage-2 Benchmark Summary"
    )
    rendered_label = (
        active_options.label if active_options.label is not None else "tab:benchmark_summary"
    )

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        f"\\caption{{{rendered_caption}}}",
        f"\\label{{{rendered_label}}}",
        f"\\begin{{tabular}}{{{column_specification}}}",
        r"\toprule",
        " & ".join(headers) + r" \\",
        r"\midrule",
    ]
    rendered_groups = _format_display_groups(table, include_baseline=include_baseline, latex=True)
    for group_index, group in enumerate(rendered_groups):
        for cells in group.rows:
            lines.append(" & ".join(cells) + r" \\")
        if group_index + 1 < len(rendered_groups):
            lines.append(r"\midrule")

    lines.extend([r"\bottomrule", r"\end{tabular}"])
    auditing_note = _auditing_reference_note(table, include_baseline=include_baseline)
    if auditing_note is not None:
        lines.append(rf"\par\smallskip\footnotesize\textit{{{escape_latex(auditing_note)}}}")
    lines.append(r"\end{table}")
    return "\n".join(lines) + "\n"


def finite_float(value: Any) -> float | None:
    """Convert numeric values (excluding bool and non-finite floats) to ``float`` or None."""
    if (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    ):
        return float(value)
    return None


def mean_and_standard_deviation(values: Sequence[float]) -> tuple[float | None, float | None]:
    """Return ``(mean, sample_standard_deviation)`` for non-empty values, or ``(None, None)``."""
    if not values:
        return None, None
    mean_value = statistics.fmean(values)
    standard_deviation = statistics.stdev(values) if len(values) > 1 else 0.0
    return mean_value, standard_deviation


def render_for_export_format(
    export_format: ExportFormat,
    *,
    render_markdown: Callable[[], str],
    render_csv: Callable[[], str],
    render_latex: Callable[[], str],
) -> str:
    """Dispatch table rendering by ``export_format`` using a single shared mapping."""
    renderers: dict[ExportFormat, Callable[[], str]] = {
        "markdown": render_markdown,
        "csv": render_csv,
        "latex": render_latex,
    }
    return renderers[export_format]()


def relative_gap_percent(
    metric_value: float | None,
    baseline_value: int | float | None,
) -> float | None:
    """Compute ``((metric - baseline) / baseline) * 100`` when baseline is positive."""
    if metric_value is None or baseline_value is None or float(baseline_value) <= 0.0:
        return None
    baseline_float = float(baseline_value)
    return ((metric_value - baseline_float) / baseline_float) * 100.0


def csv_float(value: float | None) -> str:
    """Format an optional float for RFC-4180 CSV export."""
    return repr(value) if value is not None else ""


def _csv_integer(value: int | None) -> str:
    return str(value) if value is not None else ""


def render_csv_table(
    table: BenchmarkSummaryTable,
    *,
    include_baseline: bool = True,
) -> str:
    """Render an aggregated ``BenchmarkSummaryTable`` as an RFC-4180 CSV string."""
    series_header = ["series"] if table.has_series_labels else []
    headers = [
        "row_type",
        "instance",
        *series_header,
        "algorithm",
        "total_runs",
        "stage_1_feasible_runs",
        "stage_1_feasible_rate",
        "penalty_best",
        "penalty_mean",
        "penalty_standard_deviation",
        "penalty_median",
        "proximity_penalty_best",
        "proximity_penalty_mean",
        "proximity_penalty_standard_deviation",
        "proximity_penalty_median",
        "high_load_penalty_mean",
        "high_load_penalty_standard_deviation",
        "baseline_total_penalty",
        "mean_gap_percent",
        "best_gap_percent",
        "stage_2_enabled",
        "stage_2_feasible_runs",
        "stage_2_feasible_rate",
        "stage_2_optimal_runs",
        "stage_2_optimal_rate",
        "stage_2_slot_optimal_rate_percent",
        "stage_2_feasible_slot_count_mean",
        "stage_2_total_objective_gap_mean",
        "stage_2_max_slot_relative_gap_max",
        "room_count_mean",
        "room_count_gap_percent",
        "extra_campuses_mean",
        "extra_campuses_gap_percent",
        "unused_capacity_mean",
        "unused_capacity_gap_percent",
        "stage_1_time_mean",
        "stage_2_time_mean",
        "is_best_penalty",
        "is_best_mean",
    ]

    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(headers)

    for baselines, rows in _rows_grouped_by_instance(table, include_baseline=include_baseline):
        for baseline in baselines:
            series_cell = [baseline.series_label or ""] if table.has_series_labels else []
            baseline_stage_2_feasible = (
                ""
                if baseline.stage_2_feasible is None
                else ("1" if baseline.stage_2_feasible else "0")
            )
            baseline_stage_2_rate = (
                ""
                if baseline.stage_2_feasible is None
                else ("1.0" if baseline.stage_2_feasible else "0.0")
            )
            writer.writerow(
                [
                    "baseline",
                    baseline.instance_name,
                    *series_cell,
                    "Official UET (Audit)",
                    "1",
                    "1" if baseline.stage_1_feasible else "0",
                    "1.0" if baseline.stage_1_feasible else "0.0",
                    repr(baseline.total_penalty),
                    "",
                    "",
                    "",
                    repr(baseline.proximity_penalty),
                    repr(baseline.proximity_penalty),
                    "",
                    "",
                    repr(baseline.high_load_penalty),
                    "",
                    repr(baseline.total_penalty),
                    "",
                    "",
                    "True" if baseline.room_count is not None else "False",
                    baseline_stage_2_feasible,
                    baseline_stage_2_rate,
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    _csv_integer(baseline.room_count),
                    "",
                    _csv_integer(baseline.extra_campuses),
                    "",
                    _csv_integer(baseline.unused_capacity),
                    "",
                    "",
                    "",
                    "False",
                    "False",
                ]
            )
        for row in rows:
            series_cell = [row.series_label or ""] if table.has_series_labels else []
            stage_1_feasible_rate = row.stage_1_feasible_runs / row.total_runs
            stage_2_feasible_rate = (
                repr(row.stage_2_feasible_runs / row.total_runs) if row.stage_2_enabled else ""
            )
            stage_2_optimal_rate = (
                repr(row.stage_2_optimal_runs / row.total_runs) if row.stage_2_enabled else ""
            )
            writer.writerow(
                [
                    "algorithm",
                    row.instance_name,
                    *series_cell,
                    row.algorithm_name,
                    str(row.total_runs),
                    str(row.stage_1_feasible_runs),
                    repr(stage_1_feasible_rate),
                    csv_float(row.penalty_best),
                    csv_float(row.penalty_mean),
                    csv_float(row.penalty_standard_deviation),
                    csv_float(row.penalty_median),
                    csv_float(row.proximity_penalty_best),
                    csv_float(row.proximity_penalty_mean),
                    csv_float(row.proximity_penalty_standard_deviation),
                    csv_float(row.proximity_penalty_median),
                    csv_float(row.high_load_penalty_mean),
                    csv_float(row.high_load_penalty_standard_deviation),
                    csv_float(row.baseline_total_penalty),
                    csv_float(row.mean_gap_percent),
                    csv_float(row.best_gap_percent),
                    str(row.stage_2_enabled),
                    str(row.stage_2_feasible_runs) if row.stage_2_enabled else "",
                    stage_2_feasible_rate,
                    str(row.stage_2_optimal_runs) if row.stage_2_enabled else "",
                    stage_2_optimal_rate,
                    csv_float(row.stage_2_slot_optimal_rate_percent) if row.stage_2_enabled else "",
                    csv_float(row.stage_2_feasible_slot_count_mean) if row.stage_2_enabled else "",
                    csv_float(row.stage_2_total_objective_gap_mean) if row.stage_2_enabled else "",
                    csv_float(row.stage_2_max_slot_relative_gap_max) if row.stage_2_enabled else "",
                    csv_float(row.room_count_mean),
                    csv_float(row.room_count_gap_percent),
                    csv_float(row.extra_campuses_mean),
                    csv_float(row.extra_campuses_gap_percent),
                    csv_float(row.unused_capacity_mean),
                    csv_float(row.unused_capacity_gap_percent),
                    csv_float(row.stage_1_time_mean),
                    csv_float(row.stage_2_time_mean) if row.stage_2_enabled else "",
                    str(row.is_best_penalty),
                    str(row.is_best_mean),
                ]
            )

    return buffer.getvalue()


def render_table_for_format(
    table: BenchmarkSummaryTable,
    export_format: ExportFormat,
    *,
    include_baseline: bool = True,
    latex_options: LatexTableOptions | None = None,
) -> str:
    """Render an aggregated ``BenchmarkSummaryTable`` in the requested output format."""
    return render_for_export_format(
        export_format,
        render_markdown=lambda: render_markdown_table(table, include_baseline=include_baseline),
        render_csv=lambda: render_csv_table(table, include_baseline=include_baseline),
        render_latex=lambda: render_latex_table(
            table,
            include_baseline=include_baseline,
            options=latex_options,
        ),
    )


__all__ = [
    "ExportFormat",
    "LatexTableOptions",
    "csv_float",
    "escape_latex",
    "finite_float",
    "format_mean_and_standard_deviation",
    "format_optional_float",
    "format_signed_percent",
    "mean_and_standard_deviation",
    "relative_gap_percent",
    "render_csv_table",
    "render_for_export_format",
    "render_latex_table",
    "render_markdown_table",
    "render_table_for_format",
]
