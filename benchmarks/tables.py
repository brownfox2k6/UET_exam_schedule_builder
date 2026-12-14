"""Thesis summary table aggregation and Markdown, CSV, and LaTeX booktabs exporters."""

from __future__ import annotations

import argparse
import csv
import io
import math
import statistics
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from benchmarks.catalog import STANDARD_ALGORITHM_NAMES
from benchmarks.store import BenchmarkRecord, BenchmarkStore

_ALGORITHM_RANK: dict[str, int] = {
    name: index for index, name in enumerate(STANDARD_ALGORITHM_NAMES)
}
_TIE_TOLERANCE = 1e-9

ExportFormat = Literal["markdown", "csv", "latex"]


@dataclass(frozen=True, slots=True)
class TableInput:
    """Normalized JSONL file input paired with an optional comparison series label."""

    path: Path
    label: str | None = None


@dataclass(frozen=True, slots=True)
class _GroupKey:
    instance_name: str
    series_label: str | None


@dataclass(frozen=True, slots=True)
class _ObjectiveSignature:
    penalty_decay_base: float
    max_penalty_days: float | None
    high_load_penalty_weight: float
    high_load_threshold: float


@dataclass(frozen=True, slots=True)
class BaselineReference:
    """Official UET schedule baseline reference metrics for an instance and optional series."""

    instance_name: str
    series_label: str | None
    total_penalty: float
    proximity_penalty: float
    high_load_penalty: float
    stage_1_feasible: bool
    room_count: int | None
    shared_room_conflicts: int | None
    extra_locations: int | None
    unused_capacity: int | None

    @property
    def stage_2_feasible(self) -> bool | None:
        """Return Stage-2 conflict-free feasibility when room diagnostics exist, else None."""
        if self.room_count is None or self.shared_room_conflicts is None:
            return None
        return self.shared_room_conflicts == 0

    def deduplication_key(self) -> tuple[Any, ...]:
        """Return a value-based identity key independent of ``series_label``."""
        return (
            self.instance_name,
            self.total_penalty,
            self.proximity_penalty,
            self.high_load_penalty,
            self.stage_1_feasible,
            self.room_count,
            self.shared_room_conflicts,
            self.extra_locations,
            self.unused_capacity,
        )


@dataclass(frozen=True, slots=True)
class SummaryRow:
    """Aggregated multi-seed Stage-1, Stage-2, baseline gap, and runtime metrics for one group."""

    instance_name: str
    series_label: str | None
    algorithm_name: str
    total_runs: int
    stage_1_feasible_runs: int
    penalty_best: float | None
    penalty_mean: float | None
    penalty_standard_deviation: float | None
    penalty_median: float | None
    baseline_total_penalty: float | None
    mean_gap_percent: float | None
    best_gap_percent: float | None
    stage_2_enabled: bool
    stage_2_feasible_runs: int
    stage_2_optimal_runs: int
    room_count_mean: float | None
    extra_locations_mean: float | None
    unused_capacity_mean: float | None
    stage_1_time_mean: float | None
    stage_2_time_mean: float | None
    is_best_penalty: bool
    is_best_mean: bool


@dataclass(frozen=True, slots=True)
class BenchmarkSummaryTable:
    """Aggregated thesis summary table with instance baselines and comparison rows."""

    rows: tuple[SummaryRow, ...]
    baselines: tuple[BaselineReference, ...]
    has_series_labels: bool


@dataclass(frozen=True, slots=True)
class _DisplayGroup:
    rows: tuple[tuple[str, ...], ...]


def parse_input_specification(raw_specification: str) -> TableInput:
    """Parse ``path.jsonl`` or ``label=path.jsonl`` into a validated ``TableInput``."""
    stripped = raw_specification.strip()
    if not stripped:
        raise ValueError("Empty input specification; expected path.jsonl or label=path.jsonl")
    direct_path = Path(raw_specification)
    if direct_path.is_file():
        return TableInput(path=direct_path, label=None)
    if "=" in raw_specification:
        label, path_text = raw_specification.rsplit("=", 1)
        clean_label = label.strip()
        clean_path = path_text.strip()
        if not clean_label or not clean_path:
            raise ValueError(
                f"Invalid labeled input specification {raw_specification!r}; "
                "expected non-empty label=path.jsonl"
            )
        return TableInput(path=Path(clean_path), label=clean_label)
    return TableInput(path=direct_path, label=None)


def load_labeled_records(
    inputs: Sequence[TableInput | Path | str],
) -> list[tuple[str | None, BenchmarkRecord]]:
    """Load JSONL ``BenchmarkRecord`` entries paired with normalized optional series labels."""
    if not inputs:
        raise ValueError("At least one JSONL input file is required")

    normalized_inputs: list[TableInput] = []
    for item in inputs:
        if isinstance(item, TableInput):
            normalized_inputs.append(item)
        elif isinstance(item, Path):
            normalized_inputs.append(TableInput(path=item, label=None))
        else:
            normalized_inputs.append(parse_input_specification(item))

    for entry in normalized_inputs:
        if not entry.path.exists():
            raise FileNotFoundError(f"Benchmark JSONL file not found: {entry.path}")
        if not entry.path.is_file():
            raise ValueError(f"Benchmark input path must be a file, got directory {entry.path}")

    has_any_label = any(entry.label is not None for entry in normalized_inputs)
    labeled_records: list[tuple[str | None, BenchmarkRecord]] = []
    for entry in normalized_inputs:
        series_label = (
            (entry.label if entry.label is not None else entry.path.stem) if has_any_label else None
        )
        for record in BenchmarkStore(entry.path).load():
            labeled_records.append((series_label, record))

    if not labeled_records:
        raise ValueError("No benchmark records found in the provided JSONL input file(s)")
    return labeled_records


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _finite_float(value: Any) -> float | None:
    return float(value) if _is_finite_number(value) else None


def _optional_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _compute_mean(values: Sequence[float]) -> float | None:
    return statistics.fmean(values) if values else None


def _parse_algorithm_filter(
    algorithms: Sequence[str],
    available_names: set[str],
) -> set[str]:
    requested: list[str] = []
    for token in algorithms:
        for piece in token.split(","):
            stripped = piece.strip()
            if stripped:
                requested.append(stripped)
    if not requested:
        raise ValueError("--algorithms must specify at least one algorithm name")

    known_names = set(STANDARD_ALGORITHM_NAMES) | available_names
    unknown = [name for name in requested if name not in known_names]
    if unknown:
        valid = ", ".join(STANDARD_ALGORITHM_NAMES)
        raise ValueError(f"Unknown algorithm name(s) {unknown}; expected subset of [{valid}]")
    return set(requested)


def _extract_algorithm_name(record: BenchmarkRecord) -> str:
    name = record.algorithm.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"Record for instance {record.instance_name!r} is missing algorithm.name")
    return name


def _extract_objective_signature(record: BenchmarkRecord) -> _ObjectiveSignature:
    evaluation = record.evaluation_params
    raw_decay = _finite_float(evaluation.get("penalty_decay_base"))
    decay_base = raw_decay if raw_decay is not None else 2.0
    cutoff = _finite_float(evaluation.get("max_penalty_days"))
    raw_weight = _finite_float(evaluation.get("high_load_penalty_weight"))
    high_load_weight = raw_weight if raw_weight is not None else 0.0
    raw_threshold = _finite_float(evaluation.get("high_load_threshold"))
    high_load_threshold = (
        (raw_threshold if raw_threshold is not None else 0.8) if high_load_weight > 0.0 else 0.0
    )
    return _ObjectiveSignature(
        penalty_decay_base=decay_base,
        max_penalty_days=cutoff,
        high_load_penalty_weight=high_load_weight,
        high_load_threshold=high_load_threshold,
    )


def _baseline_from_record(
    group: _GroupKey,
    baseline_payload: Mapping[str, Any] | None,
) -> BaselineReference | None:
    if baseline_payload is None:
        return None
    total_penalty = _finite_float(baseline_payload.get("total_penalty"))
    proximity_penalty = _finite_float(baseline_payload.get("proximity_penalty"))
    if total_penalty is None or proximity_penalty is None:
        raise ValueError(
            f"Baseline for instance {group.instance_name!r} is missing finite penalty totals"
        )
    raw_high_load = _finite_float(baseline_payload.get("high_load_penalty"))
    high_load_penalty = raw_high_load if raw_high_load is not None else 0.0
    stage_1_feasible = bool(
        baseline_payload.get("stage1_feasible", baseline_payload.get("stage_1_feasible", False))
    )
    return BaselineReference(
        instance_name=group.instance_name,
        series_label=group.series_label,
        total_penalty=total_penalty,
        proximity_penalty=proximity_penalty,
        high_load_penalty=high_load_penalty,
        stage_1_feasible=stage_1_feasible,
        room_count=_optional_int(baseline_payload.get("room_count")),
        shared_room_conflicts=_optional_int(baseline_payload.get("shared_room_conflicts")),
        extra_locations=_optional_int(baseline_payload.get("extra_locations")),
        unused_capacity=_optional_int(baseline_payload.get("unused_capacity")),
    )


def _relative_gap_percent(penalty: float | None, baseline_total: float | None) -> float | None:
    if penalty is None or baseline_total is None or baseline_total <= 0.0:
        return None
    return ((penalty - baseline_total) / baseline_total) * 100.0


def _summarize_group(
    group: _GroupKey,
    algorithm_name: str,
    group_records: Sequence[BenchmarkRecord],
) -> tuple[SummaryRow, BaselineReference | None, _ObjectiveSignature]:
    feasible_penalties: list[float] = []
    stage_1_times: list[float] = []
    stage_2_times: list[float] = []
    room_counts: list[float] = []
    extra_locations: list[float] = []
    unused_capacities: list[float] = []

    stage_2_enabled = False
    stage_2_feasible_runs = 0
    stage_2_optimal_runs = 0

    group_baseline: BaselineReference | None = None
    group_objective = _extract_objective_signature(group_records[0])

    for record in group_records:
        if _extract_objective_signature(record) != group_objective:
            raise ValueError(
                f"Conflicting evaluation_params within group "
                f"({group.instance_name!r}, {group.series_label!r}, {algorithm_name!r})"
            )

        candidate_baseline = _baseline_from_record(group, record.baseline)
        if candidate_baseline is not None:
            if group_baseline is None:
                group_baseline = candidate_baseline
            elif group_baseline != candidate_baseline:
                raise ValueError(
                    f"Conflicting baseline values within group "
                    f"({group.instance_name!r}, {group.series_label!r}, {algorithm_name!r})"
                )

        stage_1 = record.stage_1
        stage_1_time = _finite_float(stage_1.get("elapsed_seconds"))
        if stage_1_time is not None:
            stage_1_times.append(stage_1_time)

        stage_1_penalty = _finite_float(stage_1.get("penalty"))
        if bool(stage_1.get("found")) and stage_1_penalty is not None:
            feasible_penalties.append(stage_1_penalty)

        if record.stage_2 is not None or bool(record.budget.get("run_stage_2", False)):
            stage_2_enabled = True

        stage_2 = record.stage_2
        if stage_2 is not None:
            stage_2_time = _finite_float(stage_2.get("elapsed_seconds"))
            if stage_2_time is not None:
                stage_2_times.append(stage_2_time)
            if bool(stage_2.get("found")):
                stage_2_feasible_runs += 1
                if stage_2.get("status") == "OPTIMAL":
                    stage_2_optimal_runs += 1
                room_count = _finite_float(stage_2.get("room_count"))
                extra_location = _finite_float(stage_2.get("extra_locations"))
                unused_seat_count = _finite_float(stage_2.get("unused_capacity"))
                if room_count is not None:
                    room_counts.append(room_count)
                if extra_location is not None:
                    extra_locations.append(extra_location)
                if unused_seat_count is not None:
                    unused_capacities.append(unused_seat_count)

    penalty_best = min(feasible_penalties) if feasible_penalties else None
    penalty_mean = _compute_mean(feasible_penalties)
    if not feasible_penalties:
        penalty_standard_deviation: float | None = None
    elif len(feasible_penalties) == 1:
        penalty_standard_deviation = 0.0
    else:
        penalty_standard_deviation = statistics.stdev(feasible_penalties)
    penalty_median = statistics.median(feasible_penalties) if feasible_penalties else None

    baseline_total = group_baseline.total_penalty if group_baseline is not None else None

    row = SummaryRow(
        instance_name=group.instance_name,
        series_label=group.series_label,
        algorithm_name=algorithm_name,
        total_runs=len(group_records),
        stage_1_feasible_runs=len(feasible_penalties),
        penalty_best=penalty_best,
        penalty_mean=penalty_mean,
        penalty_standard_deviation=penalty_standard_deviation,
        penalty_median=penalty_median,
        baseline_total_penalty=baseline_total,
        mean_gap_percent=_relative_gap_percent(penalty_mean, baseline_total),
        best_gap_percent=_relative_gap_percent(penalty_best, baseline_total),
        stage_2_enabled=stage_2_enabled,
        stage_2_feasible_runs=stage_2_feasible_runs,
        stage_2_optimal_runs=stage_2_optimal_runs,
        room_count_mean=_compute_mean(room_counts),
        extra_locations_mean=_compute_mean(extra_locations),
        unused_capacity_mean=_compute_mean(unused_capacities),
        stage_1_time_mean=_compute_mean(stage_1_times),
        stage_2_time_mean=_compute_mean(stage_2_times),
        is_best_penalty=False,
        is_best_mean=False,
    )
    return row, group_baseline, group_objective


def _algorithm_sort_key(algorithm_name: str) -> tuple[int, str]:
    rank = _ALGORITHM_RANK.get(algorithm_name)
    if rank is not None:
        return (rank, algorithm_name)
    return (len(STANDARD_ALGORITHM_NAMES), algorithm_name)


def aggregate_benchmark_records(
    records: Sequence[BenchmarkRecord] | Sequence[tuple[str | None, BenchmarkRecord]],
    *,
    algorithms: Sequence[str] | None = None,
) -> BenchmarkSummaryTable:
    """Aggregate multi-seed benchmark records into sorted summary rows and baselines."""
    if not records:
        raise ValueError("Cannot aggregate an empty sequence of benchmark records")

    normalized_records: list[tuple[str | None, BenchmarkRecord]] = []
    available_algorithm_names: set[str] = set()
    for entry in records:
        if isinstance(entry, tuple):
            series_label, record = entry
        else:
            series_label, record = None, entry
        available_algorithm_names.add(_extract_algorithm_name(record))
        normalized_records.append((series_label, record))

    selected_algorithms = (
        _parse_algorithm_filter(algorithms, available_algorithm_names)
        if algorithms is not None
        else None
    )

    instance_order: dict[str, int] = {}
    series_order: dict[str | None, int] = {}
    grouped: dict[tuple[_GroupKey, str], list[BenchmarkRecord]] = {}

    for series_label, record in normalized_records:
        algorithm_name = _extract_algorithm_name(record)
        if selected_algorithms is not None and algorithm_name not in selected_algorithms:
            continue
        if record.instance_name not in instance_order:
            instance_order[record.instance_name] = len(instance_order)
        if series_label not in series_order:
            series_order[series_label] = len(series_order)
        group_key = (_GroupKey(record.instance_name, series_label), algorithm_name)
        grouped.setdefault(group_key, []).append(record)

    if not grouped:
        raise ValueError("No benchmark records matched the selected algorithm filter")

    sorted_keys = sorted(
        grouped,
        key=lambda key: (
            instance_order[key[0].instance_name],
            series_order[key[0].series_label],
            _algorithm_sort_key(key[1]),
        ),
    )

    summarized: list[tuple[SummaryRow, _ObjectiveSignature]] = []
    baselines_by_group: dict[_GroupKey, BaselineReference] = {}

    for group_key in sorted_keys:
        group, algorithm_name = group_key
        row, baseline, objective = _summarize_group(
            group=group,
            algorithm_name=algorithm_name,
            group_records=grouped[group_key],
        )
        summarized.append((row, objective))
        if baseline is not None:
            existing = baselines_by_group.get(group)
            if existing is None:
                baselines_by_group[group] = baseline
            elif existing != baseline:
                raise ValueError(
                    f"Conflicting baseline values for "
                    f"({group.instance_name!r}, {group.series_label!r})"
                )

    best_penalty_by_scope: dict[tuple[str, _ObjectiveSignature], float] = {}
    best_mean_by_scope: dict[tuple[str, _ObjectiveSignature], float] = {}
    for row, objective in summarized:
        scope = (row.instance_name, objective)
        if row.penalty_best is not None:
            previous_best = best_penalty_by_scope.get(scope)
            if previous_best is None or row.penalty_best < previous_best:
                best_penalty_by_scope[scope] = row.penalty_best
        if row.penalty_mean is not None:
            previous_mean = best_mean_by_scope.get(scope)
            if previous_mean is None or row.penalty_mean < previous_mean:
                best_mean_by_scope[scope] = row.penalty_mean

    highlighted_rows: list[SummaryRow] = []
    for row, objective in summarized:
        scope = (row.instance_name, objective)
        target_best = best_penalty_by_scope.get(scope)
        target_mean = best_mean_by_scope.get(scope)
        is_best_penalty = (
            row.penalty_best is not None
            and target_best is not None
            and math.isclose(
                row.penalty_best, target_best, rel_tol=_TIE_TOLERANCE, abs_tol=_TIE_TOLERANCE
            )
        )
        is_best_mean = (
            row.penalty_mean is not None
            and target_mean is not None
            and math.isclose(
                row.penalty_mean, target_mean, rel_tol=_TIE_TOLERANCE, abs_tol=_TIE_TOLERANCE
            )
        )
        highlighted_rows.append(
            replace(row, is_best_penalty=is_best_penalty, is_best_mean=is_best_mean)
        )

    has_series_labels = any(label is not None for label in series_order)
    deduplicated_baselines: list[BaselineReference] = []
    seen_baseline_signatures: set[tuple[Any, ...]] = set()
    for instance_name in instance_order:
        instance_baselines = [
            baseline
            for group, baseline in baselines_by_group.items()
            if group.instance_name == instance_name
        ]
        if not instance_baselines:
            continue
        unique_values = {item.deduplication_key() for item in instance_baselines}
        if len(unique_values) == 1:
            deduplicated_baselines.append(replace(instance_baselines[0], series_label=None))
            continue
        for baseline in instance_baselines:
            signature = (baseline.series_label, baseline.deduplication_key())
            if signature not in seen_baseline_signatures:
                seen_baseline_signatures.add(signature)
                deduplicated_baselines.append(baseline)

    return BenchmarkSummaryTable(
        rows=tuple(highlighted_rows),
        baselines=tuple(deduplicated_baselines),
        has_series_labels=has_series_labels,
    )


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


def escape_latex(text: str) -> str:
    """Escape LaTeX special characters cleanly without double-escaping."""
    return "".join(_LATEX_REPLACEMENTS.get(character, character) for character in text)


def _format_optional_float(value: float | None, precision: int, missing: str) -> str:
    if value is None:
        return missing
    return f"{value:.{precision}f}"


def _format_mean_and_standard_deviation(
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


def _format_gap(value: float | None, *, percent_symbol: str, missing: str) -> str:
    if value is None:
        return missing
    return f"{value:+.2f}{percent_symbol}"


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
    percent_symbol = r"\%" if latex else "%"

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
                    wrap_text("Official UET"),
                    "Yes" if baseline.stage_1_feasible else "No",
                    f"{baseline.total_penalty:.2f}",
                    missing,
                    missing,
                    f"0.00{percent_symbol}",
                    wrap_text(_format_baseline_stage_2_feasibility(baseline, missing)),
                    missing,
                    str(baseline.room_count) if baseline.room_count is not None else missing,
                    (
                        str(baseline.extra_locations)
                        if baseline.extra_locations is not None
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
                _format_optional_float(row.penalty_best, 2, missing), row.is_best_penalty
            )
            mean_standard_deviation_text = wrap_bold(
                _format_mean_and_standard_deviation(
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
            stage_2_time_text = (
                _format_optional_float(row.stage_2_time_mean, 2, missing)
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
                    _format_optional_float(row.penalty_median, 2, missing),
                    _format_gap(
                        row.mean_gap_percent, percent_symbol=percent_symbol, missing=missing
                    ),
                    stage_2_feasible_text,
                    stage_2_optimal_text,
                    _format_optional_float(row.room_count_mean, 1, missing),
                    _format_optional_float(row.extra_locations_mean, 2, missing),
                    _format_optional_float(row.unused_capacity_mean, 1, missing),
                    _format_optional_float(row.stage_1_time_mean, 2, missing),
                    stage_2_time_text,
                )
            )
        rendered_groups.append(_DisplayGroup(rows=tuple(group_rows)))
    return tuple(rendered_groups)


def _display_headers(has_series_labels: bool, *, latex: bool) -> list[str]:
    series_header = ["Series"] if has_series_labels else []
    headers = [
        "Instance",
        *series_header,
        "Algorithm",
        "S1 Feas",
        "Best",
        "Mean ± Std",
        "Median",
        "Gap (%)",
        "S2 Feas",
        "S2 Opt",
        "Rooms",
        "Extra Campuses",
        "Unused Seats",
        "S1 Time (s)",
        "S2 Time (s)",
    ]
    if not latex:
        return headers
    return [
        r"Mean $\pm$ Std" if header == "Mean ± Std" else escape_latex(header) for header in headers
    ]


def render_markdown_table(
    table: BenchmarkSummaryTable,
    *,
    include_baseline: bool = True,
) -> str:
    """Render an aggregated ``BenchmarkSummaryTable`` as a Markdown table."""
    headers = _display_headers(table.has_series_labels, latex=False)
    numeric_start = 4 if table.has_series_labels else 3
    alignments = [":---" if index < numeric_start else "---:" for index in range(len(headers))]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(alignments) + " |",
    ]
    for group in _format_display_groups(table, include_baseline=include_baseline, latex=False):
        for cells in group.rows:
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def render_latex_table(
    table: BenchmarkSummaryTable,
    *,
    include_baseline: bool = True,
    caption: str | None = None,
    label: str | None = None,
) -> str:
    """Render an aggregated ``BenchmarkSummaryTable`` as a LaTeX ``booktabs`` table."""
    headers = _display_headers(table.has_series_labels, latex=True)
    text_columns = 3 if table.has_series_labels else 2
    column_specification = ("l" * text_columns) + ("r" * (len(headers) - text_columns))
    rendered_caption = (
        escape_latex(caption)
        if caption is not None
        else "CETP Stage-1 and Stage-2 Benchmark Summary"
    )
    rendered_label = label if label is not None else "tab:benchmark_summary"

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

    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def _csv_float(value: float | None) -> str:
    return repr(value) if value is not None else ""


def _csv_int(value: int | None) -> str:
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
        "baseline_total_penalty",
        "mean_gap_percent",
        "best_gap_percent",
        "stage_2_enabled",
        "stage_2_feasible_runs",
        "stage_2_feasible_rate",
        "stage_2_optimal_runs",
        "stage_2_optimal_rate",
        "room_count_mean",
        "extra_locations_mean",
        "unused_capacity_mean",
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
                    "Official UET",
                    "1",
                    "1" if baseline.stage_1_feasible else "0",
                    "1.0" if baseline.stage_1_feasible else "0.0",
                    repr(baseline.total_penalty),
                    "",
                    "",
                    "",
                    repr(baseline.total_penalty),
                    "0.0",
                    "0.0",
                    "True" if baseline.room_count is not None else "False",
                    baseline_stage_2_feasible,
                    baseline_stage_2_rate,
                    "",
                    "",
                    _csv_int(baseline.room_count),
                    _csv_int(baseline.extra_locations),
                    _csv_int(baseline.unused_capacity),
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
                    _csv_float(row.penalty_best),
                    _csv_float(row.penalty_mean),
                    _csv_float(row.penalty_standard_deviation),
                    _csv_float(row.penalty_median),
                    _csv_float(row.baseline_total_penalty),
                    _csv_float(row.mean_gap_percent),
                    _csv_float(row.best_gap_percent),
                    str(row.stage_2_enabled),
                    str(row.stage_2_feasible_runs) if row.stage_2_enabled else "",
                    stage_2_feasible_rate,
                    str(row.stage_2_optimal_runs) if row.stage_2_enabled else "",
                    stage_2_optimal_rate,
                    _csv_float(row.room_count_mean),
                    _csv_float(row.extra_locations_mean),
                    _csv_float(row.unused_capacity_mean),
                    _csv_float(row.stage_1_time_mean),
                    _csv_float(row.stage_2_time_mean) if row.stage_2_enabled else "",
                    str(row.is_best_penalty),
                    str(row.is_best_mean),
                ]
            )

    return buffer.getvalue()


def build_tables_argument_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the CETP summary table exporter CLI."""
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks.tables",
        description=(
            "Aggregate saved benchmark JSONL files into Markdown, CSV, and LaTeX booktabs tables."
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
        "--algorithms",
        nargs="+",
        default=None,
        help="Optional subset of algorithm names to include (space- or comma-separated).",
    )
    parser.add_argument(
        "--format",
        choices=("markdown", "csv", "latex"),
        default="markdown",
        help="Format printed to stdout when no file output flags are set (default: markdown).",
    )
    parser.add_argument(
        "--markdown-output",
        type=Path,
        default=None,
        help="Optional file path to write the rendered Markdown table.",
    )
    parser.add_argument(
        "--csv-output",
        type=Path,
        default=None,
        help="Optional file path to write the rendered CSV table.",
    )
    parser.add_argument(
        "--latex-output",
        type=Path,
        default=None,
        help="Optional file path to write the rendered LaTeX booktabs table.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional directory in which to write <stem>.md, <stem>.csv, and <stem>.tex.",
    )
    parser.add_argument(
        "--stem",
        default="benchmark_summary",
        help="Filename stem used with --output-dir (default: benchmark_summary).",
    )
    parser.add_argument(
        "--no-baseline",
        action="store_true",
        help="Omit Official UET baseline reference rows from exported tables.",
    )
    parser.add_argument(
        "--caption",
        default=None,
        help="Optional custom caption for LaTeX booktabs output.",
    )
    parser.add_argument(
        "--label",
        default=None,
        help="Optional custom LaTeX label for LaTeX booktabs output.",
    )
    return parser


def _render_table_for_format(
    table: BenchmarkSummaryTable,
    export_format: ExportFormat,
    *,
    include_baseline: bool,
    caption: str | None,
    label: str | None,
) -> str:
    if export_format == "markdown":
        return render_markdown_table(table, include_baseline=include_baseline)
    if export_format == "csv":
        return render_csv_table(table, include_baseline=include_baseline)
    return render_latex_table(
        table,
        include_baseline=include_baseline,
        caption=caption,
        label=label,
    )


def _write_table_file(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def run_tables_cli(argv: Sequence[str] | None = None) -> BenchmarkSummaryTable:
    """Parse table CLI arguments, aggregate records, write/print exports, and return summary."""
    parser = build_tables_argument_parser()
    parsed = parser.parse_args(list(argv) if argv is not None else None)

    records = load_labeled_records(parsed.inputs)
    table = aggregate_benchmark_records(records, algorithms=parsed.algorithms)
    include_baseline = not parsed.no_baseline

    output_paths: dict[ExportFormat, Path | None] = {
        "markdown": parsed.markdown_output,
        "csv": parsed.csv_output,
        "latex": parsed.latex_output,
    }
    if parsed.output_dir is not None:
        clean_stem = parsed.stem.strip()
        if not clean_stem:
            raise ValueError("--stem must not be empty")
        extensions: dict[ExportFormat, str] = {"markdown": "md", "csv": "csv", "latex": "tex"}
        for export_format, extension in extensions.items():
            if output_paths[export_format] is None:
                output_paths[export_format] = parsed.output_dir / f"{clean_stem}.{extension}"

    wrote_file = False
    for export_format, target_path in output_paths.items():
        if target_path is None:
            continue
        content = _render_table_for_format(
            table,
            export_format,
            include_baseline=include_baseline,
            caption=parsed.caption,
            label=parsed.label,
        )
        _write_table_file(target_path, content)
        wrote_file = True

    if not wrote_file:
        print(
            _render_table_for_format(
                table,
                parsed.format,
                include_baseline=include_baseline,
                caption=parsed.caption,
                label=parsed.label,
            ),
            end="",
        )

    return table


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning POSIX exit code 0 on success or 2 on validation errors."""
    try:
        run_tables_cli(argv)
    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    return 0


__all__ = [
    "BaselineReference",
    "BenchmarkSummaryTable",
    "ExportFormat",
    "SummaryRow",
    "TableInput",
    "aggregate_benchmark_records",
    "build_tables_argument_parser",
    "escape_latex",
    "load_labeled_records",
    "main",
    "parse_input_specification",
    "render_csv_table",
    "render_latex_table",
    "render_markdown_table",
    "run_tables_cli",
]

if __name__ == "__main__":
    raise SystemExit(main())
