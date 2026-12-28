"""Table 4.7 / 1D high-load penalty sensitivity aggregation and Markdown/CSV/LaTeX renderers."""

from __future__ import annotations

import csv
import io
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from benchmarks.catalog import algorithm_sort_key
from benchmarks.high_load_penalty_sensitivity import (
    HIGH_LOAD_PENALTY_THRESHOLD_SWEEP_FIXED_WEIGHT,
    HIGH_LOAD_PENALTY_WEIGHT_SWEEP_FIXED_THRESHOLD,
    extract_high_load_penalty_pair,
    float_matches,
)
from benchmarks.store import BenchmarkRecord
from benchmarks.table_renderers import (
    ExportFormat,
    LatexTableOptions,
    escape_latex,
    finite_float,
    format_mean_and_standard_deviation,
    format_optional_float,
    format_signed_percent,
    mean_and_standard_deviation,
    render_for_export_format,
)

SweepDimension = Literal["weight", "threshold", "comparison"]

_FLOAT_TOLERANCE = 1e-9


@dataclass(frozen=True, slots=True)
class HighLoadPenaltySensitivityRow:
    """Aggregated Stage-1 decomposition and Stage-2 feasibility metrics for one setting."""

    instance_name: str
    sweep_dimension: SweepDimension
    algorithm_name: str
    high_load_penalty_weight: float
    high_load_threshold: float
    total_runs: int
    stage_1_feasible_runs: int
    proximity_penalty_mean: float | None
    proximity_penalty_standard_deviation: float | None
    high_load_penalty_mean: float | None
    high_load_penalty_standard_deviation: float | None
    total_penalty_mean: float | None
    total_penalty_standard_deviation: float | None
    stage_2_enabled: bool
    stage_2_feasible_runs: int
    stage_2_feasibility_percent: float | None
    proximity_tradeoff_percent_vs_zero: float | None


@dataclass(frozen=True, slots=True)
class HighLoadPenaltySensitivityTable:
    """Aggregated Table 4.7 / 1D high-load penalty sensitivity comparison table."""

    rows: tuple[HighLoadPenaltySensitivityRow, ...]
    has_multiple_dimensions: bool


def _summarize_high_load_bucket(
    *,
    instance_name: str,
    sweep_dimension: SweepDimension,
    algorithm_name: str,
    weight: float,
    threshold: float,
    bucket_records: Sequence[BenchmarkRecord],
    zero_weight_proximity_mean: float | None,
) -> HighLoadPenaltySensitivityRow:
    total_penalties: list[float] = []
    proximity_penalties: list[float] = []
    high_load_penalties: list[float] = []
    has_missing_breakdown = False
    stage_2_enabled = False
    stage_2_feasible_runs = 0

    for record in bucket_records:
        stage_1 = record.stage_1
        total_value = finite_float(stage_1.get("penalty"))
        if bool(stage_1.get("is_found")) and total_value is not None:
            total_penalties.append(total_value)
            proximity_value = finite_float(stage_1.get("proximity_penalty"))
            high_load_value = finite_float(stage_1.get("high_load_penalty"))
            if proximity_value is not None and high_load_value is not None:
                proximity_penalties.append(proximity_value)
                high_load_penalties.append(high_load_value)
            elif float_matches(weight, 0.0):
                proximity_penalties.append(total_value)
                high_load_penalties.append(0.0)
            else:
                has_missing_breakdown = True

        if record.stage_2 is not None or bool(record.budget.get("run_stage_2", False)):
            stage_2_enabled = True
        if record.stage_2 is not None and bool(record.stage_2.get("is_found")):
            stage_2_feasible_runs += 1

    total_mean, total_standard_deviation = mean_and_standard_deviation(total_penalties)
    if proximity_penalties and not has_missing_breakdown:
        proximity_mean, proximity_standard_deviation = mean_and_standard_deviation(
            proximity_penalties
        )
        high_load_mean, high_load_standard_deviation = mean_and_standard_deviation(
            high_load_penalties
        )
    else:
        proximity_mean = None
        proximity_standard_deviation = None
        high_load_mean = None
        high_load_standard_deviation = None

    stage_2_feasibility_percent = (
        (stage_2_feasible_runs / len(bucket_records)) * 100.0 if stage_2_enabled else None
    )

    if (
        proximity_mean is not None
        and zero_weight_proximity_mean is not None
        and abs(zero_weight_proximity_mean) > _FLOAT_TOLERANCE
    ):
        proximity_tradeoff_percent: float | None = (
            (proximity_mean - zero_weight_proximity_mean) / zero_weight_proximity_mean
        ) * 100.0
    else:
        proximity_tradeoff_percent = None

    return HighLoadPenaltySensitivityRow(
        instance_name=instance_name,
        sweep_dimension=sweep_dimension,
        algorithm_name=algorithm_name,
        high_load_penalty_weight=weight,
        high_load_threshold=threshold,
        total_runs=len(bucket_records),
        stage_1_feasible_runs=len(total_penalties),
        proximity_penalty_mean=proximity_mean,
        proximity_penalty_standard_deviation=proximity_standard_deviation,
        high_load_penalty_mean=high_load_mean,
        high_load_penalty_standard_deviation=high_load_standard_deviation,
        total_penalty_mean=total_mean,
        total_penalty_standard_deviation=total_standard_deviation,
        stage_2_enabled=stage_2_enabled,
        stage_2_feasible_runs=stage_2_feasible_runs,
        stage_2_feasibility_percent=stage_2_feasibility_percent,
        proximity_tradeoff_percent_vs_zero=proximity_tradeoff_percent,
    )


def build_high_load_penalty_sensitivity_table(
    records: Sequence[BenchmarkRecord],
    *,
    algorithms: Sequence[str] | None = None,
    fixed_threshold: float = HIGH_LOAD_PENALTY_WEIGHT_SWEEP_FIXED_THRESHOLD,
    fixed_weight: float = HIGH_LOAD_PENALTY_THRESHOLD_SWEEP_FIXED_WEIGHT,
) -> HighLoadPenaltySensitivityTable:
    """Aggregate high-load penalty ablation / 1D sensitivity records vs. weight = 0."""
    if not records:
        raise ValueError(
            "Cannot build high-load penalty sensitivity table from empty benchmark records"
        )

    selected_algorithms = (
        {
            piece.strip()
            for raw_value in algorithms
            for piece in raw_value.split(",")
            if piece.strip()
        }
        if algorithms is not None
        else None
    )

    instance_order: dict[str, int] = {}
    grouped: dict[tuple[str, str, float, float], list[BenchmarkRecord]] = {}
    for record in records:
        algorithm_name = record.algorithm.get("name")
        if not isinstance(algorithm_name, str) or not algorithm_name.strip():
            raise ValueError(
                f"Record for instance {record.instance_name!r} is missing algorithm.name"
            )
        if selected_algorithms is not None and algorithm_name not in selected_algorithms:
            continue
        weight, threshold = extract_high_load_penalty_pair(record.evaluation_params)
        instance_order.setdefault(record.instance_name, len(instance_order))
        key = (record.instance_name, algorithm_name, round(weight, 9), round(threshold, 9))
        grouped.setdefault(key, []).append(record)

    if not grouped:
        raise ValueError("No benchmark records matched the selected algorithm filter")

    # Compute deterministic zero-weight reference proximity mean per (instance_name, algorithm),
    # preferring threshold == fixed_threshold and falling back to the smallest threshold.
    zero_candidates: dict[tuple[str, str], list[tuple[float, float]]] = {}
    for (instance_name, algorithm_name, weight, threshold), bucket in grouped.items():
        if not float_matches(weight, 0.0):
            continue
        baseline_values: list[float] = []
        for record in bucket:
            if not bool(record.stage_1.get("is_found")):
                continue
            proximity_value = finite_float(record.stage_1.get("proximity_penalty"))
            if proximity_value is None:
                proximity_value = finite_float(record.stage_1.get("penalty"))
            if proximity_value is not None:
                baseline_values.append(proximity_value)
        if baseline_values:
            zero_candidates.setdefault((instance_name, algorithm_name), []).append(
                (threshold, statistics.fmean(baseline_values))
            )

    zero_proximity_by_pair: dict[tuple[str, str], float] = {}
    for pair_key, candidates in zero_candidates.items():
        candidates.sort(
            key=lambda item: (0 if float_matches(item[0], fixed_threshold) else 1, item[0])
        )
        zero_proximity_by_pair[pair_key] = candidates[0][1]

    unique_thresholds_at_fixed_weight = {
        threshold
        for (_instance, _algorithm, weight, threshold) in grouped
        if float_matches(weight, fixed_weight)
    }
    has_threshold_sweep = len(unique_thresholds_at_fixed_weight) > 1

    rows: list[HighLoadPenaltySensitivityRow] = []

    def append_panel_rows(
        instance_name: str,
        instance_algorithms: Sequence[str],
        dimension: SweepDimension,
        select_pairs: Any,
    ) -> None:
        for algorithm_name in instance_algorithms:
            zero_reference = zero_proximity_by_pair.get((instance_name, algorithm_name))
            for weight, threshold in select_pairs(algorithm_name):
                rows.append(
                    _summarize_high_load_bucket(
                        instance_name=instance_name,
                        sweep_dimension=dimension,
                        algorithm_name=algorithm_name,
                        weight=weight,
                        threshold=threshold,
                        bucket_records=grouped[(instance_name, algorithm_name, weight, threshold)],
                        zero_weight_proximity_mean=zero_reference,
                    )
                )

    ordered_instances = sorted(instance_order, key=lambda name: instance_order[name])
    for instance_name in ordered_instances:
        instance_algorithms = sorted(
            {
                algorithm_name
                for (instance, algorithm_name, _weight, _threshold) in grouped
                if instance == instance_name
            },
            key=algorithm_sort_key,
        )
        if has_threshold_sweep:
            append_panel_rows(
                instance_name,
                instance_algorithms,
                "weight",
                lambda algorithm_name, target=instance_name: sorted(
                    (
                        (weight, threshold)
                        for (instance, algorithm, weight, threshold) in grouped
                        if instance == target
                        and algorithm == algorithm_name
                        and float_matches(threshold, fixed_threshold)
                    ),
                    key=lambda item: item[0],
                ),
            )
            append_panel_rows(
                instance_name,
                instance_algorithms,
                "threshold",
                lambda algorithm_name, target=instance_name: sorted(
                    (
                        (weight, threshold)
                        for (instance, algorithm, weight, threshold) in grouped
                        if instance == target
                        and algorithm == algorithm_name
                        and float_matches(weight, fixed_weight)
                    ),
                    key=lambda item: item[1],
                ),
            )
            append_panel_rows(
                instance_name,
                instance_algorithms,
                "comparison",
                lambda algorithm_name, target=instance_name: sorted(
                    (
                        (weight, threshold)
                        for (instance, algorithm, weight, threshold) in grouped
                        if instance == target
                        and algorithm == algorithm_name
                        and not float_matches(threshold, fixed_threshold)
                        and not float_matches(weight, fixed_weight)
                    ),
                    key=lambda item: (item[0], item[1]),
                ),
            )
        else:
            append_panel_rows(
                instance_name,
                instance_algorithms,
                "comparison",
                lambda algorithm_name, target=instance_name: sorted(
                    (
                        (weight, threshold)
                        for (instance, algorithm, weight, threshold) in grouped
                        if instance == target and algorithm == algorithm_name
                    ),
                    key=lambda item: (item[0], item[1]),
                ),
            )

    return HighLoadPenaltySensitivityTable(
        rows=tuple(rows),
        has_multiple_dimensions=has_threshold_sweep,
    )


def render_high_load_penalty_sensitivity_markdown(
    table: HighLoadPenaltySensitivityTable,
) -> str:
    """Render a high-load penalty sensitivity table as GitHub-flavored Markdown."""
    sweep_headers = ("Sweep",) if table.has_multiple_dimensions else ()
    headers = (
        "Instance",
        *sweep_headers,
        "Algorithm",
        "w_hlp",
        "theta_hlp",
        "Proximity Penalty",
        "High-Load Penalty",
        "S1 Penalty",
        "Stage-2 Feasibility (%)",
        "Prox Trade-off vs. HLP=0 (%)",
    )
    sweep_align = (":---",) if table.has_multiple_dimensions else ()
    alignments = (
        ":---",
        *sweep_align,
        ":---",
        "---:",
        "---:",
        "---:",
        "---:",
        "---:",
        "---:",
        "---:",
    )
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(alignments) + " |",
    ]
    for row in table.rows:
        sweep_cell = (row.sweep_dimension,) if table.has_multiple_dimensions else ()
        feasibility_text = (
            f"{row.stage_2_feasibility_percent:.1f}% ({row.stage_2_feasible_runs}/{row.total_runs})"
            if row.stage_2_feasibility_percent is not None
            else "—"
        )
        cells = (
            row.instance_name,
            *sweep_cell,
            row.algorithm_name,
            f"{row.high_load_penalty_weight:g}",
            f"{row.high_load_threshold:g}",
            format_mean_and_standard_deviation(
                row.proximity_penalty_mean,
                row.proximity_penalty_standard_deviation,
                plus_minus="±",
                missing="—",
            ),
            format_optional_float(row.high_load_penalty_mean, 2, "—"),
            format_mean_and_standard_deviation(
                row.total_penalty_mean,
                row.total_penalty_standard_deviation,
                plus_minus="±",
                missing="—",
            ),
            feasibility_text,
            format_signed_percent(row.proximity_tradeoff_percent_vs_zero, latex=False, missing="—"),
        )
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def render_high_load_penalty_sensitivity_csv(
    table: HighLoadPenaltySensitivityTable,
) -> str:
    """Render a high-load penalty sensitivity table as RFC 4180 CSV."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(
        [
            "instance_name",
            "sweep_dimension",
            "algorithm_name",
            "high_load_penalty_weight",
            "high_load_threshold",
            "total_runs",
            "stage_1_feasible_runs",
            "proximity_penalty_mean",
            "proximity_penalty_standard_deviation",
            "high_load_penalty_mean",
            "high_load_penalty_standard_deviation",
            "total_penalty_mean",
            "total_penalty_standard_deviation",
            "stage_2_enabled",
            "stage_2_feasible_runs",
            "stage_2_feasibility_percent",
            "proximity_tradeoff_percent_vs_zero",
        ]
    )
    for row in table.rows:
        writer.writerow(
            [
                row.instance_name,
                row.sweep_dimension,
                row.algorithm_name,
                f"{row.high_load_penalty_weight:g}",
                f"{row.high_load_threshold:g}",
                row.total_runs,
                row.stage_1_feasible_runs,
                "" if row.proximity_penalty_mean is None else f"{row.proximity_penalty_mean:.6f}",
                (
                    ""
                    if row.proximity_penalty_standard_deviation is None
                    else f"{row.proximity_penalty_standard_deviation:.6f}"
                ),
                "" if row.high_load_penalty_mean is None else f"{row.high_load_penalty_mean:.6f}",
                (
                    ""
                    if row.high_load_penalty_standard_deviation is None
                    else f"{row.high_load_penalty_standard_deviation:.6f}"
                ),
                "" if row.total_penalty_mean is None else f"{row.total_penalty_mean:.6f}",
                (
                    ""
                    if row.total_penalty_standard_deviation is None
                    else f"{row.total_penalty_standard_deviation:.6f}"
                ),
                str(row.stage_2_enabled).lower(),
                row.stage_2_feasible_runs if row.stage_2_enabled else "",
                (
                    ""
                    if row.stage_2_feasibility_percent is None
                    else f"{row.stage_2_feasibility_percent:.2f}"
                ),
                (
                    ""
                    if row.proximity_tradeoff_percent_vs_zero is None
                    else f"{row.proximity_tradeoff_percent_vs_zero:.6f}"
                ),
            ]
        )
    return buffer.getvalue()


def render_high_load_penalty_sensitivity_latex(
    table: HighLoadPenaltySensitivityTable,
    *,
    options: LatexTableOptions | None = None,
) -> str:
    """Render a high-load penalty sensitivity table as LaTeX booktabs."""
    latex_options = options or LatexTableOptions()
    column_specification = "lllrrrrrrr" if table.has_multiple_dimensions else "llrrrrrrr"
    sweep_header = "Sweep & " if table.has_multiple_dimensions else ""
    lines = [r"\begin{table}[htbp]", r"\centering"]
    if latex_options.caption is not None:
        lines.append(rf"\caption{{{escape_latex(latex_options.caption)}}}")
    if latex_options.label is not None:
        lines.append(rf"\label{{{latex_options.label}}}")
    lines.extend(
        [
            rf"\begin{{tabular}}{{{column_specification}}}",
            r"\toprule",
            (
                rf"Instance & {sweep_header}Algorithm & $w_{{\text{{hlp}}}}$ & "
                r"$\theta_{\text{hlp}}$ & Proximity Penalty ($F_{\text{prox}}$) & "
                r"High-Load Penalty ($F_{\text{hlp}}$) & S1 Penalty & "
                r"Stage-2 Feas. (\%) & Prox Trade-off vs. HLP=0 (\%) \\"
            ),
            r"\midrule",
        ]
    )
    previous_dimension: SweepDimension | None = None
    for row in table.rows:
        if previous_dimension is not None and row.sweep_dimension != previous_dimension:
            lines.append(r"\midrule")
        previous_dimension = row.sweep_dimension
        sweep_cell = (escape_latex(row.sweep_dimension),) if table.has_multiple_dimensions else ()
        feasibility_text = (
            rf"{row.stage_2_feasibility_percent:.1f}\% "
            f"({row.stage_2_feasible_runs}/{row.total_runs})"
            if row.stage_2_feasibility_percent is not None
            else "---"
        )
        cells = (
            escape_latex(row.instance_name),
            *sweep_cell,
            escape_latex(row.algorithm_name),
            f"{row.high_load_penalty_weight:g}",
            f"{row.high_load_threshold:g}",
            format_mean_and_standard_deviation(
                row.proximity_penalty_mean,
                row.proximity_penalty_standard_deviation,
                plus_minus=r"$\pm$",
                missing="---",
            ),
            format_optional_float(row.high_load_penalty_mean, 2, "---"),
            format_mean_and_standard_deviation(
                row.total_penalty_mean,
                row.total_penalty_standard_deviation,
                plus_minus=r"$\pm$",
                missing="---",
            ),
            feasibility_text,
            format_signed_percent(
                row.proximity_tradeoff_percent_vs_zero, latex=True, missing="---"
            ),
        )
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def render_high_load_penalty_sensitivity_for_format(
    table: HighLoadPenaltySensitivityTable,
    export_format: ExportFormat,
    *,
    latex_options: LatexTableOptions | None = None,
) -> str:
    """Render a high-load penalty sensitivity table in Markdown, CSV, or LaTeX."""
    return render_for_export_format(
        export_format,
        render_markdown=lambda: render_high_load_penalty_sensitivity_markdown(table),
        render_csv=lambda: render_high_load_penalty_sensitivity_csv(table),
        render_latex=lambda: render_high_load_penalty_sensitivity_latex(
            table,
            options=latex_options,
        ),
    )


__all__ = [
    "HighLoadPenaltySensitivityRow",
    "HighLoadPenaltySensitivityTable",
    "SweepDimension",
    "build_high_load_penalty_sensitivity_table",
    "render_high_load_penalty_sensitivity_csv",
    "render_high_load_penalty_sensitivity_for_format",
    "render_high_load_penalty_sensitivity_latex",
    "render_high_load_penalty_sensitivity_markdown",
]
