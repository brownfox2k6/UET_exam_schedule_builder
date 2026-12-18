"""Multi-seed CETP benchmark table loading, aggregation, and exporter CLI."""

from __future__ import annotations

import argparse
import math
import statistics
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from benchmarks.catalog import STANDARD_ALGORITHM_NAMES, algorithm_sort_key
from benchmarks.high_load_penalty_table import (
    HighLoadPenaltySensitivityTable,
    build_high_load_penalty_sensitivity_table,
    render_high_load_penalty_sensitivity_for_format,
)
from benchmarks.kempe_ablation import (
    KempeAblationTable,
    build_kempe_ablation_table,
    render_kempe_ablation_for_format,
)
from benchmarks.store import BenchmarkRecord, BenchmarkStore
from benchmarks.table_renderers import (
    ExportFormat,
    LatexTableOptions,
    finite_float,
    relative_gap_percent,
    render_table_for_format,
)
from benchmarks.toronto_table import (
    TorontoSummaryTable,
    build_toronto_summary_table,
    render_toronto_for_format,
)

_PRIMARY_BASELINE_ALGORITHM = "DSATUR"

_TIE_TOLERANCE = 1e-9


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
    extra_campuses: int | None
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
            self.extra_campuses,
            self.unused_capacity,
        )


@dataclass(frozen=True, slots=True)
class SummaryRow:
    """Aggregated multi-seed Stage-1, Stage-2, DSATUR-relative gap, and runtime metrics."""

    instance_name: str
    series_label: str | None
    algorithm_name: str
    total_runs: int
    stage_1_feasible_runs: int
    penalty_best: float | None
    penalty_mean: float | None
    penalty_standard_deviation: float | None
    penalty_median: float | None
    proximity_penalty_best: float | None
    proximity_penalty_mean: float | None
    proximity_penalty_standard_deviation: float | None
    proximity_penalty_median: float | None
    high_load_penalty_mean: float | None
    high_load_penalty_standard_deviation: float | None
    baseline_total_penalty: float | None
    mean_gap_percent: float | None
    best_gap_percent: float | None
    stage_2_enabled: bool
    stage_2_feasible_runs: int
    stage_2_optimal_runs: int
    stage_2_slot_optimal_rate_percent: float | None
    stage_2_feasible_slot_count_mean: float | None
    stage_2_total_objective_gap_mean: float | None
    stage_2_max_slot_relative_gap_max: float | None
    room_count_mean: float | None
    room_count_gap_percent: float | None
    extra_campuses_mean: float | None
    extra_campuses_gap_percent: float | None
    unused_capacity_mean: float | None
    unused_capacity_gap_percent: float | None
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


def parse_input_specification(raw_specification: str) -> TableInput:
    """Parse ``path.jsonl`` or ``label=path.jsonl`` into a validated ``TableInput``."""
    stripped = raw_specification.strip()
    if not stripped:
        raise ValueError("Empty input specification; expected path.jsonl or label=path.jsonl")
    direct_path = Path(raw_specification)
    if direct_path.is_file():
        return TableInput(path=direct_path, label=None)

    if "=" in raw_specification:
        for index, character in enumerate(raw_specification):
            if character != "=":
                continue
            candidate_label = raw_specification[:index].strip()
            candidate_path_text = raw_specification[index + 1 :].strip()
            if not candidate_label or not candidate_path_text:
                continue
            candidate_path = Path(candidate_path_text)
            if candidate_path.is_file():
                return TableInput(path=candidate_path, label=candidate_label)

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
    raw_decay = finite_float(evaluation.get("penalty_decay_base"))
    decay_base = raw_decay if raw_decay is not None else 2.0
    cutoff = finite_float(evaluation.get("max_penalty_days"))
    raw_weight = finite_float(evaluation.get("high_load_penalty_weight"))
    high_load_weight = raw_weight if raw_weight is not None else 0.0
    raw_threshold = finite_float(evaluation.get("high_load_threshold"))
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
    total_penalty = finite_float(baseline_payload.get("total_penalty"))
    proximity_penalty = finite_float(baseline_payload.get("proximity_penalty"))
    if total_penalty is None or proximity_penalty is None:
        raise ValueError(
            f"Baseline for instance {group.instance_name!r} is missing finite penalty totals"
        )
    raw_high_load = finite_float(baseline_payload.get("high_load_penalty"))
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
        # JSONL schema stores `extra_locations` from OfficialBaseline.to_dict() / C++.
        extra_campuses=_optional_int(baseline_payload.get("extra_locations")),
        unused_capacity=_optional_int(baseline_payload.get("unused_capacity")),
    )


def _summarize_group(
    group: _GroupKey,
    algorithm_name: str,
    group_records: Sequence[BenchmarkRecord],
) -> tuple[SummaryRow, BaselineReference | None, _ObjectiveSignature]:
    feasible_penalties: list[float] = []
    feasible_proximity_penalties: list[float] = []
    feasible_high_load_penalties: list[float] = []
    has_missing_breakdown = False
    stage_1_times: list[float] = []
    stage_2_times: list[float] = []
    room_counts: list[float] = []
    extra_campuses: list[float] = []
    unused_capacities: list[float] = []

    stage_2_enabled = False
    stage_2_feasible_runs = 0
    stage_2_optimal_runs = 0
    stage_2_non_empty_slot_total = 0
    stage_2_optimal_slot_total = 0
    stage_2_feasible_slot_counts: list[float] = []
    stage_2_total_objective_gaps: list[float] = []
    stage_2_max_slot_relative_gaps: list[float] = []
    has_missing_stage_2_slot_counts = False
    has_missing_stage_2_gaps = False

    group_baseline: BaselineReference | None = None
    reference_record = group_records[0]
    group_objective = _extract_objective_signature(reference_record)

    for record in group_records:
        if _extract_objective_signature(record) != group_objective:
            raise ValueError(
                f"Conflicting evaluation_params within group "
                f"({group.instance_name!r}, {group.series_label!r}, {algorithm_name!r})"
            )
        for field_name, existing_value, reference_value in (
            ("budget", record.budget, reference_record.budget),
            ("room_params", record.room_params, reference_record.room_params),
            ("algorithm", record.algorithm, reference_record.algorithm),
        ):
            if existing_value != reference_value:
                raise ValueError(
                    f"Conflicting {field_name} within group "
                    f"({group.instance_name!r}, {group.series_label!r}, {algorithm_name!r}); "
                    "pass label=path.jsonl inputs to compare distinct configurations"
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
        stage_1_time = finite_float(stage_1.get("elapsed_seconds"))
        if stage_1_time is not None:
            stage_1_times.append(stage_1_time)

        stage_1_penalty = finite_float(stage_1.get("penalty"))
        if bool(stage_1.get("found")) and stage_1_penalty is not None:
            feasible_penalties.append(stage_1_penalty)
            proximity_value = finite_float(stage_1.get("proximity_penalty"))
            high_load_value = finite_float(stage_1.get("high_load_penalty"))
            if proximity_value is not None and high_load_value is not None:
                feasible_proximity_penalties.append(proximity_value)
                feasible_high_load_penalties.append(high_load_value)
            elif group_objective.high_load_penalty_weight == 0.0:
                feasible_proximity_penalties.append(stage_1_penalty)
                feasible_high_load_penalties.append(0.0)
            else:
                has_missing_breakdown = True

        if record.stage_2 is not None or bool(record.budget.get("run_stage_2", False)):
            stage_2_enabled = True

        stage_2 = record.stage_2
        if stage_2 is not None:
            stage_2_time = finite_float(stage_2.get("elapsed_seconds"))
            if stage_2_time is not None:
                stage_2_times.append(stage_2_time)
            if bool(stage_2.get("found")):
                stage_2_feasible_runs += 1
                if stage_2.get("status") == "OPTIMAL":
                    stage_2_optimal_runs += 1
                room_count = finite_float(stage_2.get("room_count"))
                # JSONL schema stores `extra_locations` from RoomAssignment.to_dict().
                campus_splits = finite_float(stage_2.get("extra_locations"))
                unused_seat_count = finite_float(stage_2.get("unused_capacity"))
                if room_count is not None:
                    room_counts.append(room_count)
                if campus_splits is not None:
                    extra_campuses.append(campus_splits)
                if unused_seat_count is not None:
                    unused_capacities.append(unused_seat_count)
                non_empty_slots = finite_float(stage_2.get("non_empty_slot_count"))
                optimal_slots = finite_float(stage_2.get("optimal_slot_count"))
                feasible_slots = finite_float(stage_2.get("feasible_slot_count"))
                if (
                    non_empty_slots is not None
                    and optimal_slots is not None
                    and feasible_slots is not None
                ):
                    stage_2_non_empty_slot_total += int(non_empty_slots)
                    stage_2_optimal_slot_total += int(optimal_slots)
                    stage_2_feasible_slot_counts.append(feasible_slots)
                else:
                    has_missing_stage_2_slot_counts = True
                total_gap = finite_float(stage_2.get("total_objective_gap"))
                max_relative_gap = finite_float(stage_2.get("max_slot_relative_gap"))
                if total_gap is not None and max_relative_gap is not None:
                    stage_2_total_objective_gaps.append(total_gap)
                    stage_2_max_slot_relative_gaps.append(max_relative_gap)
                else:
                    has_missing_stage_2_gaps = True

    penalty_best = min(feasible_penalties) if feasible_penalties else None
    penalty_mean = _compute_mean(feasible_penalties)
    if not feasible_penalties:
        penalty_standard_deviation: float | None = None
    elif len(feasible_penalties) == 1:
        penalty_standard_deviation = 0.0
    else:
        penalty_standard_deviation = statistics.stdev(feasible_penalties)
    penalty_median = statistics.median(feasible_penalties) if feasible_penalties else None

    if feasible_proximity_penalties and not has_missing_breakdown:
        proximity_penalty_best: float | None = min(feasible_proximity_penalties)
        proximity_penalty_mean: float | None = _compute_mean(feasible_proximity_penalties)
        proximity_penalty_standard_deviation: float | None = (
            statistics.stdev(feasible_proximity_penalties)
            if len(feasible_proximity_penalties) > 1
            else 0.0
        )
        proximity_penalty_median: float | None = statistics.median(feasible_proximity_penalties)
        high_load_penalty_mean: float | None = _compute_mean(feasible_high_load_penalties)
        high_load_penalty_standard_deviation: float | None = (
            statistics.stdev(feasible_high_load_penalties)
            if len(feasible_high_load_penalties) > 1
            else 0.0
        )
    else:
        proximity_penalty_best = None
        proximity_penalty_mean = None
        proximity_penalty_standard_deviation = None
        proximity_penalty_median = None
        high_load_penalty_mean = None
        high_load_penalty_standard_deviation = None

    if (
        stage_2_feasible_runs > 0
        and not has_missing_stage_2_slot_counts
        and stage_2_non_empty_slot_total > 0
    ):
        stage_2_slot_optimal_rate_percent: float | None = (
            100.0 * stage_2_optimal_slot_total / stage_2_non_empty_slot_total
        )
        stage_2_feasible_slot_count_mean: float | None = _compute_mean(stage_2_feasible_slot_counts)
    else:
        stage_2_slot_optimal_rate_percent = None
        stage_2_feasible_slot_count_mean = None

    if stage_2_feasible_runs > 0 and not has_missing_stage_2_gaps and stage_2_total_objective_gaps:
        stage_2_total_objective_gap_mean: float | None = _compute_mean(stage_2_total_objective_gaps)
        stage_2_max_slot_relative_gap_max: float | None = max(stage_2_max_slot_relative_gaps)
    else:
        stage_2_total_objective_gap_mean = None
        stage_2_max_slot_relative_gap_max = None

    room_count_mean = _compute_mean(room_counts)
    extra_campuses_mean = _compute_mean(extra_campuses)
    unused_capacity_mean = _compute_mean(unused_capacities)

    baseline_total: float | None = (
        group_baseline.total_penalty if group_baseline is not None else None
    )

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
        proximity_penalty_best=proximity_penalty_best,
        proximity_penalty_mean=proximity_penalty_mean,
        proximity_penalty_standard_deviation=proximity_penalty_standard_deviation,
        proximity_penalty_median=proximity_penalty_median,
        high_load_penalty_mean=high_load_penalty_mean,
        high_load_penalty_standard_deviation=high_load_penalty_standard_deviation,
        baseline_total_penalty=baseline_total,
        mean_gap_percent=None,
        best_gap_percent=None,
        stage_2_enabled=stage_2_enabled,
        stage_2_feasible_runs=stage_2_feasible_runs,
        stage_2_optimal_runs=stage_2_optimal_runs,
        stage_2_slot_optimal_rate_percent=stage_2_slot_optimal_rate_percent,
        stage_2_feasible_slot_count_mean=stage_2_feasible_slot_count_mean,
        stage_2_total_objective_gap_mean=stage_2_total_objective_gap_mean,
        stage_2_max_slot_relative_gap_max=stage_2_max_slot_relative_gap_max,
        room_count_mean=room_count_mean,
        room_count_gap_percent=None,
        extra_campuses_mean=extra_campuses_mean,
        extra_campuses_gap_percent=None,
        unused_capacity_mean=unused_capacity_mean,
        unused_capacity_gap_percent=None,
        stage_1_time_mean=_compute_mean(stage_1_times),
        stage_2_time_mean=_compute_mean(stage_2_times),
        is_best_penalty=False,
        is_best_mean=False,
    )
    return row, group_baseline, group_objective


def _minimum_by_scope(
    entries: Sequence[tuple[SummaryRow, _ObjectiveSignature]],
    extract_value: Any,
) -> dict[tuple[str, _ObjectiveSignature], float]:
    minimums: dict[tuple[str, _ObjectiveSignature], float] = {}
    for row, objective in entries:
        value = extract_value(row)
        if value is None:
            continue
        scope = (row.instance_name, objective)
        previous = minimums.get(scope)
        if previous is None or value < previous:
            minimums[scope] = value
    return minimums


def _matches_scope_minimum(
    value: float | None,
    scope: tuple[str, _ObjectiveSignature],
    minimums: Mapping[tuple[str, _ObjectiveSignature], float],
) -> bool:
    target = minimums.get(scope)
    if value is None or target is None:
        return False
    return math.isclose(value, target, rel_tol=_TIE_TOLERANCE, abs_tol=_TIE_TOLERANCE)


def _record_series_value[SeriesValue](
    registry: dict[_GroupKey, SeriesValue],
    group: _GroupKey,
    value: SeriesValue,
    label: str,
    *,
    suggest_labels: bool = True,
) -> None:
    existing = registry.get(group)
    if existing is None:
        registry[group] = value
        return
    if existing != value:
        suffix = (
            "; pass label=path.jsonl inputs to compare distinct configurations"
            if suggest_labels
            else ""
        )
        raise ValueError(
            f"Conflicting {label} for ({group.instance_name!r}, {group.series_label!r}){suffix}"
        )


def _group_records_for_aggregation(
    records: Sequence[BenchmarkRecord] | Sequence[tuple[str | None, BenchmarkRecord]],
    algorithms: Sequence[str] | None,
) -> tuple[
    dict[tuple[_GroupKey, str], list[BenchmarkRecord]],
    dict[str, int],
    dict[str | None, int],
]:
    normalized_records: list[tuple[str | None, BenchmarkRecord]] = []
    available_algorithm_names: set[str] = set()
    for entry in records:
        series_label, record = entry if isinstance(entry, tuple) else (None, entry)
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
        instance_order.setdefault(record.instance_name, len(instance_order))
        series_order.setdefault(series_label, len(series_order))
        group_key = (_GroupKey(record.instance_name, series_label), algorithm_name)
        grouped.setdefault(group_key, []).append(record)

    if not grouped:
        raise ValueError("No benchmark records matched the selected algorithm filter")
    return grouped, instance_order, series_order


def _deduplicate_baselines(
    instance_order: Mapping[str, int],
    baselines_by_group: Mapping[_GroupKey, BaselineReference],
) -> tuple[BaselineReference, ...]:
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
        if len({item.deduplication_key() for item in instance_baselines}) == 1:
            deduplicated_baselines.append(replace(instance_baselines[0], series_label=None))
            continue
        for baseline in instance_baselines:
            signature = (baseline.series_label, baseline.deduplication_key())
            if signature not in seen_baseline_signatures:
                seen_baseline_signatures.add(signature)
                deduplicated_baselines.append(baseline)
    return tuple(deduplicated_baselines)


def _finalize_summary_row(
    *,
    row: SummaryRow,
    dsatur_row: SummaryRow | None,
    is_best_penalty: bool,
    is_best_mean: bool,
) -> SummaryRow:
    if dsatur_row is None:
        return replace(row, is_best_penalty=is_best_penalty, is_best_mean=is_best_mean)
    return replace(
        row,
        mean_gap_percent=relative_gap_percent(row.penalty_mean, dsatur_row.penalty_mean),
        best_gap_percent=relative_gap_percent(row.penalty_best, dsatur_row.penalty_best),
        room_count_gap_percent=relative_gap_percent(
            row.room_count_mean, dsatur_row.room_count_mean
        ),
        extra_campuses_gap_percent=relative_gap_percent(
            row.extra_campuses_mean, dsatur_row.extra_campuses_mean
        ),
        unused_capacity_gap_percent=relative_gap_percent(
            row.unused_capacity_mean, dsatur_row.unused_capacity_mean
        ),
        is_best_penalty=is_best_penalty,
        is_best_mean=is_best_mean,
    )


def aggregate_benchmark_records(
    records: Sequence[BenchmarkRecord] | Sequence[tuple[str | None, BenchmarkRecord]],
    *,
    algorithms: Sequence[str] | None = None,
) -> BenchmarkSummaryTable:
    """Aggregate multi-seed benchmark records into sorted summary rows and baselines."""
    if not records:
        raise ValueError("Cannot aggregate an empty sequence of benchmark records")

    grouped, instance_order, series_order = _group_records_for_aggregation(records, algorithms)
    sorted_keys = sorted(
        grouped,
        key=lambda key: (
            instance_order[key[0].instance_name],
            series_order[key[0].series_label],
            algorithm_sort_key(key[1]),
        ),
    )

    summarized: list[tuple[SummaryRow, _ObjectiveSignature]] = []
    baselines_by_group: dict[_GroupKey, BaselineReference] = {}
    objectives_by_series: dict[_GroupKey, _ObjectiveSignature] = {}
    budgets_by_series: dict[_GroupKey, tuple[Any, bool, Any]] = {}
    room_params_by_series: dict[_GroupKey, Mapping[str, Any]] = {}

    for group_key in sorted_keys:
        group, algorithm_name = group_key
        group_records = grouped[group_key]
        row, baseline, objective = _summarize_group(
            group=group,
            algorithm_name=algorithm_name,
            group_records=group_records,
        )
        summarized.append((row, objective))

        _record_series_value(objectives_by_series, group, objective, "evaluation_params")
        reference_record = group_records[0]
        series_budget = (
            reference_record.budget.get("stage_1_time_limit"),
            bool(reference_record.budget.get("run_stage_2", False)),
            reference_record.budget.get("enforce_single_thread"),
        )
        _record_series_value(budgets_by_series, group, series_budget, "budget")
        if reference_record.room_params is not None:
            _record_series_value(
                room_params_by_series, group, reference_record.room_params, "room_params"
            )
        if baseline is not None:
            _record_series_value(
                baselines_by_group,
                group,
                baseline,
                "baseline values",
                suggest_labels=False,
            )

    dsatur_rows_by_group: dict[_GroupKey, SummaryRow] = {
        _GroupKey(row.instance_name, row.series_label): row
        for row, _objective in summarized
        if row.algorithm_name == _PRIMARY_BASELINE_ALGORITHM
    }

    best_penalty_by_scope = _minimum_by_scope(summarized, lambda row: row.penalty_best)
    best_mean_by_scope = _minimum_by_scope(summarized, lambda row: row.penalty_mean)

    finalized_rows = tuple(
        _finalize_summary_row(
            row=row,
            dsatur_row=dsatur_rows_by_group.get(_GroupKey(row.instance_name, row.series_label)),
            is_best_penalty=_matches_scope_minimum(
                row.penalty_best, (row.instance_name, objective), best_penalty_by_scope
            ),
            is_best_mean=_matches_scope_minimum(
                row.penalty_mean, (row.instance_name, objective), best_mean_by_scope
            ),
        )
        for row, objective in summarized
    )

    has_series_labels = any(label is not None for label in series_order)
    deduplicated_baselines = _deduplicate_baselines(instance_order, baselines_by_group)
    return BenchmarkSummaryTable(
        rows=finalized_rows,
        baselines=deduplicated_baselines,
        has_series_labels=has_series_labels,
    )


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
        dest="output_directory",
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
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--kempe-ablation",
        action="store_true",
        help=(
            "Render a paired Kempe-chain ablation comparison table with two-sided "
            "Wilcoxon signed-rank p-values instead of the standard summary table."
        ),
    )
    mode_group.add_argument(
        "--high-load-penalty-sensitivity",
        action="store_true",
        help=(
            "Render a Table 4.7 / 1D high-load penalty sensitivity comparison table with separate "
            "Proximity Penalty, High-Load Penalty, Stage-2 feasibility, and trade-off vs. weight=0."
        ),
    )
    mode_group.add_argument(
        "--toronto",
        action="store_true",
        help=(
            "Render a Capacitated Toronto Stage-1 summary table reporting both raw solver "
            "objective and normalized Carter/Toronto proximity penalty."
        ),
    )
    return parser


def _write_table_file(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def run_tables_cli(
    argv: Sequence[str] | None = None,
) -> (
    BenchmarkSummaryTable
    | KempeAblationTable
    | HighLoadPenaltySensitivityTable
    | TorontoSummaryTable
):
    """Parse table CLI arguments, aggregate records, write/print exports, and return summary."""
    parser = build_tables_argument_parser()
    parsed = parser.parse_args(list(argv) if argv is not None else None)

    records = load_labeled_records(parsed.inputs)
    latex_options = LatexTableOptions(caption=parsed.caption, label=parsed.label)
    table: (
        BenchmarkSummaryTable
        | KempeAblationTable
        | HighLoadPenaltySensitivityTable
        | TorontoSummaryTable
    )
    if parsed.kempe_ablation:
        ablation_table = build_kempe_ablation_table(
            [record for _, record in records],
            algorithms=parsed.algorithms,
        )
        table = ablation_table

        def render(export_format: ExportFormat) -> str:
            return render_kempe_ablation_for_format(
                ablation_table,
                export_format,
                latex_options=latex_options,
            )
    elif parsed.high_load_penalty_sensitivity:
        sensitivity_table = build_high_load_penalty_sensitivity_table(
            [record for _, record in records],
            algorithms=parsed.algorithms,
        )
        table = sensitivity_table

        def render(export_format: ExportFormat) -> str:
            return render_high_load_penalty_sensitivity_for_format(
                sensitivity_table,
                export_format,
                latex_options=latex_options,
            )
    elif parsed.toronto:
        toronto_table = build_toronto_summary_table(
            [record for _, record in records],
            algorithms=parsed.algorithms,
        )
        table = toronto_table

        def render(export_format: ExportFormat) -> str:
            return render_toronto_for_format(
                toronto_table,
                export_format,
                latex_options=latex_options,
            )
    else:
        summary_table = aggregate_benchmark_records(records, algorithms=parsed.algorithms)
        table = summary_table
        include_baseline = not parsed.no_baseline

        def render(export_format: ExportFormat) -> str:
            return render_table_for_format(
                summary_table,
                export_format,
                include_baseline=include_baseline,
                latex_options=latex_options,
            )

    output_paths: dict[ExportFormat, Path | None] = {
        "markdown": parsed.markdown_output,
        "csv": parsed.csv_output,
        "latex": parsed.latex_output,
    }
    if parsed.output_directory is not None:
        clean_stem = parsed.stem.strip()
        if not clean_stem:
            raise ValueError("--stem must not be empty")
        extensions: dict[ExportFormat, str] = {"markdown": "md", "csv": "csv", "latex": "tex"}
        for export_format, extension in extensions.items():
            if output_paths[export_format] is None:
                output_paths[export_format] = parsed.output_directory / f"{clean_stem}.{extension}"

    wrote_file = False
    for export_format, target_path in output_paths.items():
        if target_path is None:
            continue
        _write_table_file(target_path, render(export_format))
        wrote_file = True

    if not wrote_file:
        print(render(parsed.format), end="")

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
    "SummaryRow",
    "TableInput",
    "aggregate_benchmark_records",
    "build_tables_argument_parser",
    "finite_float",
    "load_labeled_records",
    "main",
    "parse_input_specification",
    "run_tables_cli",
]

if __name__ == "__main__":
    raise SystemExit(main())
