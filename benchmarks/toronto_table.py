"""Capacitated Toronto Stage-1 summary aggregation and Markdown/CSV/LaTeX renderers."""

from __future__ import annotations

import csv
import io
import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from benchmarks.catalog import algorithm_sort_key
from benchmarks.store import BenchmarkRecord
from benchmarks.table_renderers import (
    ExportFormat,
    LatexTableOptions,
    csv_float,
    escape_latex,
    finite_float,
    format_mean_and_standard_deviation,
    format_optional_float,
    format_signed_percent,
    relative_gap_percent,
)
from benchmarks.toronto_dataset import (
    TORONTO_DECAY_BASE,
    TORONTO_INSTANCE_NAMES,
    TORONTO_MAX_PENALTY_DAYS,
    get_toronto_instance_specification,
    raw_penalty_to_toronto_penalty,
)

_PRIMARY_BASELINE_ALGORITHM = "DSATUR"
_TIE_TOLERANCE = 1e-9
_PARAMETER_TOLERANCE = 1e-9

_INSTANCE_RANK: dict[str, int] = {name: index for index, name in enumerate(TORONTO_INSTANCE_NAMES)}


@dataclass(frozen=True, slots=True)
class TorontoSummaryRow:
    """Aggregated multi-seed Stage-1 row with both raw and normalized Toronto penalties."""

    instance_name: str
    algorithm_name: str
    num_students: int
    total_runs: int
    stage_1_feasible_runs: int
    raw_penalty_best: float | None
    raw_penalty_mean: float | None
    raw_penalty_standard_deviation: float | None
    toronto_penalty_best: float | None
    toronto_penalty_mean: float | None
    toronto_penalty_standard_deviation: float | None
    toronto_penalty_median: float | None
    mean_gap_percent: float | None
    stage_1_time_mean: float | None
    is_best_toronto_best: bool
    is_best_toronto_mean: bool


@dataclass(frozen=True, slots=True)
class TorontoSummaryTable:
    """Aggregated Capacitated Toronto Stage-1 comparison table across instances and algorithms."""

    rows: tuple[TorontoSummaryRow, ...]


def _resolve_num_students(record: BenchmarkRecord) -> int:
    raw_students = record.dataset_metadata.get("num_students")
    if isinstance(raw_students, int) and not isinstance(raw_students, bool) and raw_students > 0:
        return raw_students
    try:
        return get_toronto_instance_specification(record.instance_name).published_students
    except ValueError as error:
        raise ValueError(
            f"Record for instance {record.instance_name!r} is missing positive integer "
            "dataset_metadata.num_students"
        ) from error


def _validate_toronto_evaluation_params(record: BenchmarkRecord) -> None:
    evaluation = record.evaluation_params
    decay_base = finite_float(evaluation.get("penalty_decay_base"))
    max_penalty_days = finite_float(evaluation.get("max_penalty_days"))
    if decay_base is None or not math.isclose(
        decay_base, TORONTO_DECAY_BASE, rel_tol=_PARAMETER_TOLERANCE, abs_tol=_PARAMETER_TOLERANCE
    ):
        raise ValueError(
            f"Toronto summary requires penalty_decay_base={TORONTO_DECAY_BASE:g}, "
            f"got {evaluation.get('penalty_decay_base')!r} for instance {record.instance_name!r}"
        )
    if max_penalty_days is None or not math.isclose(
        max_penalty_days,
        TORONTO_MAX_PENALTY_DAYS,
        rel_tol=_PARAMETER_TOLERANCE,
        abs_tol=_PARAMETER_TOLERANCE,
    ):
        raise ValueError(
            f"Toronto summary requires max_penalty_days={TORONTO_MAX_PENALTY_DAYS:g}, "
            f"got {evaluation.get('max_penalty_days')!r} for instance {record.instance_name!r}"
        )


def _extract_raw_proximity_penalty(record: BenchmarkRecord) -> float | None:
    if not bool(record.stage_1.get("found")):
        return None
    proximity = finite_float(record.stage_1.get("proximity_penalty"))
    if proximity is not None:
        return proximity
    high_load_weight = finite_float(record.evaluation_params.get("high_load_penalty_weight"))
    if high_load_weight is None or high_load_weight == 0.0:
        return finite_float(record.stage_1.get("penalty"))
    return None


def _instance_sort_key(
    instance_name: str,
    appearance_order: Mapping[str, int],
) -> tuple[int, int]:
    canonical_rank = _INSTANCE_RANK.get(instance_name)
    if canonical_rank is not None:
        return (0, canonical_rank)
    return (1, appearance_order[instance_name])


def _mean_and_standard_deviation(values: Sequence[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    mean_value = statistics.fmean(values)
    standard_deviation = statistics.stdev(values) if len(values) > 1 else 0.0
    return mean_value, standard_deviation


def _summarize_toronto_group(
    instance_name: str,
    algorithm_name: str,
    group_records: Sequence[BenchmarkRecord],
) -> TorontoSummaryRow:
    num_students = _resolve_num_students(group_records[0])
    raw_penalties: list[float] = []
    toronto_penalties: list[float] = []
    stage_1_times: list[float] = []

    for record in group_records:
        _validate_toronto_evaluation_params(record)
        record_students = _resolve_num_students(record)
        if record_students != num_students:
            raise ValueError(
                f"Conflicting num_students for instance {instance_name!r}: "
                f"{num_students} vs {record_students}"
            )
        elapsed = finite_float(record.stage_1.get("elapsed_seconds"))
        if elapsed is not None:
            stage_1_times.append(elapsed)
        raw_proximity = _extract_raw_proximity_penalty(record)
        if raw_proximity is not None:
            raw_penalties.append(raw_proximity)
            toronto_penalties.append(raw_penalty_to_toronto_penalty(raw_proximity, num_students))

    raw_mean, raw_standard_deviation = _mean_and_standard_deviation(raw_penalties)
    toronto_mean, toronto_standard_deviation = _mean_and_standard_deviation(toronto_penalties)
    return TorontoSummaryRow(
        instance_name=instance_name,
        algorithm_name=algorithm_name,
        num_students=num_students,
        total_runs=len(group_records),
        stage_1_feasible_runs=len(toronto_penalties),
        raw_penalty_best=min(raw_penalties) if raw_penalties else None,
        raw_penalty_mean=raw_mean,
        raw_penalty_standard_deviation=raw_standard_deviation,
        toronto_penalty_best=min(toronto_penalties) if toronto_penalties else None,
        toronto_penalty_mean=toronto_mean,
        toronto_penalty_standard_deviation=toronto_standard_deviation,
        toronto_penalty_median=statistics.median(toronto_penalties) if toronto_penalties else None,
        mean_gap_percent=None,
        stage_1_time_mean=statistics.fmean(stage_1_times) if stage_1_times else None,
        is_best_toronto_best=False,
        is_best_toronto_mean=False,
    )


def build_toronto_summary_table(
    records: Sequence[BenchmarkRecord],
    *,
    algorithms: Sequence[str] | None = None,
) -> TorontoSummaryTable:
    """Aggregate Capacitated Toronto Stage-1 records with raw and normalized penalties."""
    if not records:
        raise ValueError("Cannot build Toronto summary table from empty benchmark records")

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
    if algorithms is not None and not selected_algorithms:
        raise ValueError("--algorithms must specify at least one algorithm name")

    grouped: dict[tuple[str, str], list[BenchmarkRecord]] = {}
    appearance_order: dict[str, int] = {}
    for record in records:
        algorithm_name = str(record.algorithm.get("name", "")).strip()
        if not algorithm_name:
            raise ValueError(
                f"Record for instance {record.instance_name!r} is missing algorithm.name"
            )
        if selected_algorithms is not None and algorithm_name not in selected_algorithms:
            continue
        appearance_order.setdefault(record.instance_name, len(appearance_order))
        grouped.setdefault((record.instance_name, algorithm_name), []).append(record)

    if not grouped:
        raise ValueError("No Toronto benchmark records matched the selected algorithm filter")

    sorted_keys = sorted(
        grouped,
        key=lambda key: (_instance_sort_key(key[0], appearance_order), algorithm_sort_key(key[1])),
    )
    raw_rows = [
        _summarize_toronto_group(
            instance_name, algorithm_name, grouped[(instance_name, algorithm_name)]
        )
        for instance_name, algorithm_name in sorted_keys
    ]

    dsatur_mean_by_instance: dict[str, float | None] = {
        row.instance_name: row.toronto_penalty_mean
        for row in raw_rows
        if row.algorithm_name == _PRIMARY_BASELINE_ALGORITHM
    }
    best_by_instance: dict[str, float] = {}
    best_mean_by_instance: dict[str, float] = {}
    for row in raw_rows:
        if row.toronto_penalty_best is not None:
            previous_best = best_by_instance.get(row.instance_name)
            if previous_best is None or row.toronto_penalty_best < previous_best:
                best_by_instance[row.instance_name] = row.toronto_penalty_best
        if row.toronto_penalty_mean is not None:
            previous_mean = best_mean_by_instance.get(row.instance_name)
            if previous_mean is None or row.toronto_penalty_mean < previous_mean:
                best_mean_by_instance[row.instance_name] = row.toronto_penalty_mean

    def matches_instance_minimum(
        value: float | None,
        minimums: Mapping[str, float],
        instance_name: str,
    ) -> bool:
        target = minimums.get(instance_name)
        if value is None or target is None:
            return False
        return math.isclose(value, target, rel_tol=_TIE_TOLERANCE, abs_tol=_TIE_TOLERANCE)

    finalized_rows: list[TorontoSummaryRow] = []
    for row in raw_rows:
        is_best_value = matches_instance_minimum(
            row.toronto_penalty_best, best_by_instance, row.instance_name
        )
        is_best_mean = matches_instance_minimum(
            row.toronto_penalty_mean, best_mean_by_instance, row.instance_name
        )
        finalized_rows.append(
            replace(
                row,
                mean_gap_percent=relative_gap_percent(
                    row.toronto_penalty_mean,
                    dsatur_mean_by_instance.get(row.instance_name),
                ),
                is_best_toronto_best=is_best_value,
                is_best_toronto_mean=is_best_mean,
            )
        )

    return TorontoSummaryTable(rows=tuple(finalized_rows))


def _format_toronto_row_cells(row: TorontoSummaryRow, *, latex: bool) -> tuple[str, ...]:
    missing = "---" if latex else "—"
    plus_minus = r"$\pm$" if latex else "±"

    def wrap_text(value: str) -> str:
        return escape_latex(value) if latex else value

    def wrap_bold(value: str, highlight: bool) -> str:
        if not highlight or value == missing:
            return value
        return f"\\textbf{{{value}}}" if latex else f"**{value}**"

    toronto_best_text = wrap_bold(
        format_optional_float(row.toronto_penalty_best, 2, missing),
        row.is_best_toronto_best,
    )
    toronto_mean_text = wrap_bold(
        format_mean_and_standard_deviation(
            row.toronto_penalty_mean,
            row.toronto_penalty_standard_deviation,
            plus_minus=plus_minus,
            missing=missing,
        ),
        row.is_best_toronto_mean,
    )
    return (
        wrap_text(row.instance_name),
        wrap_text(row.algorithm_name),
        f"{row.stage_1_feasible_runs}/{row.total_runs}",
        format_optional_float(row.raw_penalty_best, 2, missing),
        format_mean_and_standard_deviation(
            row.raw_penalty_mean,
            row.raw_penalty_standard_deviation,
            plus_minus=plus_minus,
            missing=missing,
        ),
        toronto_best_text,
        toronto_mean_text,
        format_signed_percent(row.mean_gap_percent, latex=latex, missing=missing),
        format_optional_float(row.stage_1_time_mean, 2, missing),
    )


def _group_rows_by_instance(table: TorontoSummaryTable) -> list[list[TorontoSummaryRow]]:
    groups: list[list[TorontoSummaryRow]] = []
    current_instance: str | None = None
    for row in table.rows:
        if row.instance_name != current_instance:
            groups.append([row])
            current_instance = row.instance_name
        else:
            groups[-1].append(row)
    return groups


def render_toronto_markdown(table: TorontoSummaryTable) -> str:
    """Render a Capacitated Toronto Stage-1 summary table as GitHub-flavored Markdown."""
    headers = (
        "Instance",
        "Algorithm",
        "S1 Feas",
        "Raw Best",
        "Raw Mean ± Std",
        "Toronto Best",
        "Toronto Mean ± Std",
        "Gap vs. DSATUR (%)",
        "S1 Time (s)",
    )
    alignments = (":---", ":---", "---:", "---:", "---:", "---:", "---:", "---:", "---:")
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(alignments) + " |",
    ]
    for row in table.rows:
        lines.append("| " + " | ".join(_format_toronto_row_cells(row, latex=False)) + " |")
    return "\n".join(lines) + "\n"


def render_toronto_latex(
    table: TorontoSummaryTable,
    *,
    options: LatexTableOptions | None = None,
) -> str:
    """Render a Capacitated Toronto Stage-1 summary table as a LaTeX ``booktabs`` table."""
    active_options = options if options is not None else LatexTableOptions()
    rendered_caption = (
        escape_latex(active_options.caption)
        if active_options.caption is not None
        else "Capacitated Toronto Stage-1 Benchmark Summary"
    )
    rendered_label = (
        active_options.label if active_options.label is not None else "tab:toronto_summary"
    )
    headers = (
        "Instance",
        "Algorithm",
        "S1 Feas",
        "Raw Best",
        r"Raw Mean $\pm$ Std",
        "Toronto Best",
        r"Toronto Mean $\pm$ Std",
        r"Gap vs. DSATUR (\%)",
        "S1 Time (s)",
    )
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        f"\\caption{{{rendered_caption}}}",
        f"\\label{{{rendered_label}}}",
        r"\begin{tabular}{llrrrrrrr}",
        r"\toprule",
        " & ".join(headers) + r" \\",
        r"\midrule",
    ]
    groups = _group_rows_by_instance(table)
    for group_index, instance_rows in enumerate(groups):
        for row in instance_rows:
            lines.append(" & ".join(_format_toronto_row_cells(row, latex=True)) + r" \\")
        if group_index + 1 < len(groups):
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def render_toronto_csv(table: TorontoSummaryTable) -> str:
    """Render a Capacitated Toronto Stage-1 summary table as RFC-4180 CSV."""
    headers = [
        "instance",
        "algorithm",
        "num_students",
        "total_runs",
        "stage_1_feasible_runs",
        "stage_1_feasible_rate",
        "raw_penalty_best",
        "raw_penalty_mean",
        "raw_penalty_standard_deviation",
        "toronto_penalty_best",
        "toronto_penalty_mean",
        "toronto_penalty_standard_deviation",
        "toronto_penalty_median",
        "mean_gap_percent",
        "stage_1_time_mean",
        "is_best_toronto_best",
        "is_best_toronto_mean",
    ]
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(headers)
    for row in table.rows:
        feasible_rate = row.stage_1_feasible_runs / row.total_runs
        writer.writerow(
            [
                row.instance_name,
                row.algorithm_name,
                str(row.num_students),
                str(row.total_runs),
                str(row.stage_1_feasible_runs),
                repr(feasible_rate),
                csv_float(row.raw_penalty_best),
                csv_float(row.raw_penalty_mean),
                csv_float(row.raw_penalty_standard_deviation),
                csv_float(row.toronto_penalty_best),
                csv_float(row.toronto_penalty_mean),
                csv_float(row.toronto_penalty_standard_deviation),
                csv_float(row.toronto_penalty_median),
                csv_float(row.mean_gap_percent),
                csv_float(row.stage_1_time_mean),
                str(row.is_best_toronto_best),
                str(row.is_best_toronto_mean),
            ]
        )
    return buffer.getvalue()


def render_toronto_for_format(
    table: TorontoSummaryTable,
    export_format: ExportFormat,
    *,
    latex_options: LatexTableOptions | None = None,
) -> str:
    """Render a ``TorontoSummaryTable`` in the requested output format."""
    if export_format == "markdown":
        return render_toronto_markdown(table)
    if export_format == "csv":
        return render_toronto_csv(table)
    return render_toronto_latex(table, options=latex_options)


__all__ = [
    "TorontoSummaryRow",
    "TorontoSummaryTable",
    "build_toronto_summary_table",
    "render_toronto_csv",
    "render_toronto_for_format",
    "render_toronto_latex",
    "render_toronto_markdown",
]
