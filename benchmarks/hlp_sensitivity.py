"""1D HLP sensitivity sweep execution, Table 4.7 / sensitivity aggregation, and renderers."""

from __future__ import annotations

import csv
import io
import math
import statistics
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from benchmarks.catalog import STANDARD_ALGORITHM_NAMES, AlgorithmConfig
from benchmarks.resume import ResumeState
from benchmarks.store import BenchmarkRecord, BenchmarkStore, validate_seed
from benchmarks.table_renderers import (
    ExportFormat,
    LatexTableOptions,
    escape_latex,
    format_mean_and_standard_deviation,
    format_optional_float,
    format_signed_percent,
)

if TYPE_CHECKING:
    import solvers
    from benchmarks.runner import BenchmarkInstance, BenchmarkRunConfig, SuiteProgressCallback

HLP_SENSITIVITY_ALGORITHM_NAMES: tuple[str, ...] = ("DSATUR", "DSATUR+SA", "ACO+SA")
HLP_SENSITIVITY_SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46)
HLP_WEIGHT_SWEEP_VALUES: tuple[float, ...] = (0.0, 10.0, 50.0, 100.0, 250.0, 500.0)
HLP_WEIGHT_SWEEP_FIXED_THRESHOLD: float = 0.8
HLP_THRESHOLD_SWEEP_VALUES: tuple[float, ...] = (0.7, 0.8, 0.9)
HLP_THRESHOLD_SWEEP_FIXED_WEIGHT: float = 500.0

SweepDimension = Literal["weight", "threshold", "comparison"]
HlpSweepRunKey = tuple[str, str, int, float, float]

_FLOAT_TOLERANCE = 1e-9
_ALGORITHM_RANK: dict[str, int] = {
    name: index for index, name in enumerate(STANDARD_ALGORITHM_NAMES)
}


@dataclass(frozen=True, slots=True)
class HlpSweepPoint:
    """Single (high_load_penalty_weight, high_load_threshold) point in the 1D HLP sweep."""

    high_load_penalty_weight: float
    high_load_threshold: float


@dataclass(frozen=True, slots=True)
class HlpSensitivityRow:
    """Aggregated Stage-1 decomposition and Stage-2 feasibility metrics for one HLP setting."""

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
class HlpSensitivityTable:
    """Aggregated Table 4.7 / 1D HLP sensitivity comparison table."""

    rows: tuple[HlpSensitivityRow, ...]
    has_multiple_dimensions: bool


def build_hlp_sensitivity_grid(
    *,
    weight_values: Sequence[float] = HLP_WEIGHT_SWEEP_VALUES,
    fixed_threshold: float = HLP_WEIGHT_SWEEP_FIXED_THRESHOLD,
    threshold_values: Sequence[float] = HLP_THRESHOLD_SWEEP_VALUES,
    fixed_weight: float = HLP_THRESHOLD_SWEEP_FIXED_WEIGHT,
) -> tuple[HlpSweepPoint, ...]:
    """Return deduplicated 1D weight-sweep and threshold-sweep grid points."""
    points: list[HlpSweepPoint] = []
    seen: set[tuple[float, float]] = set()

    for weight in weight_values:
        key = (float(weight), float(fixed_threshold))
        if key not in seen:
            seen.add(key)
            points.append(
                HlpSweepPoint(
                    high_load_penalty_weight=key[0],
                    high_load_threshold=key[1],
                )
            )
    for threshold in threshold_values:
        key = (float(fixed_weight), float(threshold))
        if key not in seen:
            seen.add(key)
            points.append(
                HlpSweepPoint(
                    high_load_penalty_weight=key[0],
                    high_load_threshold=key[1],
                )
            )
    return tuple(points)


def _finite_float(value: Any) -> float | None:
    if (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    ):
        return float(value)
    return None


def _float_matches(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=_FLOAT_TOLERANCE, abs_tol=_FLOAT_TOLERANCE)


def _normalize_sweep_key(
    instance_name: str,
    algorithm_name: str,
    base_seed: int,
    high_load_penalty_weight: float,
    high_load_threshold: float,
) -> HlpSweepRunKey:
    return (
        instance_name,
        algorithm_name,
        base_seed,
        round(float(high_load_penalty_weight), 9),
        round(float(high_load_threshold), 9),
    )


def _extract_high_load_pair(evaluation_params: Mapping[str, Any]) -> tuple[float, float]:
    raw_weight = _finite_float(evaluation_params.get("high_load_penalty_weight"))
    weight = raw_weight if raw_weight is not None else 0.0
    raw_threshold = _finite_float(evaluation_params.get("high_load_threshold"))
    threshold = raw_threshold if raw_threshold is not None else HLP_WEIGHT_SWEEP_FIXED_THRESHOLD
    return weight, threshold


def _values_match(left: Any, right: Any) -> bool:
    if left is None or right is None:
        return left is right
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left is right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return _float_matches(float(left), float(right))
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return set(left.keys()) == set(right.keys()) and all(
            _values_match(left[key], right[key]) for key in left
        )
    return bool(left == right)


def _prepare_sweep_resume_keys(
    store: BenchmarkStore,
    *,
    base_evaluation: solvers.EvaluationParams,
    base_budget: Mapping[str, Any],
    expected_room_params: Mapping[str, Any] | None,
    algorithms_by_name: Mapping[str, Mapping[str, Any]],
) -> tuple[frozenset[HlpSweepRunKey], int, bool]:
    repair_result = store.load_and_repair_tail()
    completed_keys: set[HlpSweepRunKey] = set()
    base_evaluation_values = base_evaluation.to_dict()

    for entry in repair_result.entries:
        record = entry.record
        algorithm_name = record.algorithm.get("name")
        if not isinstance(algorithm_name, str) or not algorithm_name.strip():
            raise ValueError(f"Existing record in {store.path} is missing algorithm.name")

        expected_algorithm = algorithms_by_name.get(algorithm_name)
        expected_fraction = (
            expected_algorithm["stage_1a_time_fraction"]
            if expected_algorithm is not None
            else record.algorithm.get("stage_1a_time_fraction")
        )
        expected_budget = {
            **base_budget,
            "stage_1a_time_fraction": expected_fraction,
        }
        for field in (
            "stage_1_time_limit",
            "stage_1a_time_fraction",
            "run_stage_2",
            "enforce_single_thread",
        ):
            if not _values_match(record.budget.get(field), expected_budget.get(field)):
                raise ValueError(
                    f"Cannot resume {store.path}: record at line {entry.line_number} used "
                    f"budget.{field}={record.budget.get(field)!r}, "
                    f"but current run uses {expected_budget.get(field)!r}"
                )
        for field in ("penalty_decay_base", "max_penalty_days"):
            if not _values_match(
                record.evaluation_params.get(field), base_evaluation_values.get(field)
            ):
                raise ValueError(
                    f"Cannot resume {store.path}: record at line {entry.line_number} used "
                    f"evaluation_params.{field}={record.evaluation_params.get(field)!r}, "
                    f"but current run uses {base_evaluation_values.get(field)!r}"
                )
        if not _values_match(record.room_params, expected_room_params):
            raise ValueError(
                f"Cannot resume {store.path}: record at line {entry.line_number} used "
                f"room_params={record.room_params!r}, "
                f"but current run uses {expected_room_params!r}"
            )
        if expected_algorithm is not None and not _values_match(
            record.algorithm, expected_algorithm
        ):
            raise ValueError(
                f"Cannot resume {store.path}: record at line {entry.line_number} used "
                f"algorithm={record.algorithm!r}, "
                f"but current run uses {expected_algorithm!r}"
            )

        weight, threshold = _extract_high_load_pair(record.evaluation_params)
        completed_keys.add(
            _normalize_sweep_key(
                record.instance_name,
                algorithm_name,
                record.base_seed,
                weight,
                threshold,
            )
        )

    return (
        frozenset(completed_keys),
        len(repair_result.entries),
        repair_result.repaired_truncated_tail,
    )


def run_hlp_sensitivity_sweep(
    instances: Sequence[BenchmarkInstance],
    algorithms: Sequence[AlgorithmConfig],
    seeds: Sequence[int],
    *,
    sweep_points: Sequence[HlpSweepPoint] | None = None,
    run_config: BenchmarkRunConfig | None = None,
    output_path: Path | None = None,
    store: BenchmarkStore | None = None,
    resume: bool = False,
    progress_callback: SuiteProgressCallback | None = None,
) -> list[BenchmarkRecord]:
    """Execute the 1D HLP sensitivity sweep across (instance, sweep_point, algorithm, seed)."""
    import solvers
    from benchmarks.runner import (
        BenchmarkRunConfig,
        RunCompletedEvent,
        RunStartedEvent,
        SuiteCompletedEvent,
        SuitePreparedEvent,
        resolve_git_commit,
        run_benchmark_run,
    )

    if not isinstance(resume, bool):
        raise ValueError(f"resume must be a boolean, got {resume!r}")
    if not instances:
        raise ValueError("instances must not be empty")
    if not algorithms:
        raise ValueError("algorithms must not be empty")
    if not seeds:
        raise ValueError("seeds must not be empty")
    if output_path is not None and store is not None:
        raise ValueError("Pass either output_path or store, not both")

    grid = tuple(sweep_points) if sweep_points is not None else build_hlp_sensitivity_grid()
    if not grid:
        raise ValueError("sweep_points must not be empty")

    config = run_config if run_config is not None else BenchmarkRunConfig()
    validated_seeds = [validate_seed(seed) for seed in seeds]
    base_evaluation = (
        config.evaluation_params
        if config.evaluation_params is not None
        else solvers.EvaluationParams()
    )
    target_store = (
        store
        if store is not None
        else (BenchmarkStore(output_path) if output_path is not None else None)
    )
    if resume and target_store is None:
        raise ValueError("resume=True requires output_path or store")

    expected_room_params = (
        (
            config.room_params.to_dict()
            if config.room_params is not None
            else solvers.RoomAssignmentParams(num_workers=1).to_dict()
        )
        if config.run_stage_2
        else None
    )

    algorithms_by_name = {algorithm.name: algorithm.to_dict() for algorithm in algorithms}
    if resume:
        assert target_store is not None
        completed_sweep_keys, existing_count, repaired_tail = _prepare_sweep_resume_keys(
            target_store,
            base_evaluation=base_evaluation,
            base_budget=config.to_budget_dict(),
            expected_room_params=expected_room_params,
            algorithms_by_name=algorithms_by_name,
        )
    else:
        completed_sweep_keys = frozenset()
        existing_count = 0
        repaired_tail = False

    planned_runs: list[tuple[BenchmarkInstance, HlpSweepPoint, AlgorithmConfig, int]] = [
        (instance, point, algorithm, seed)
        for instance in instances
        for point in grid
        for algorithm in algorithms
        for seed in validated_seeds
    ]
    pending_runs = [
        entry
        for entry in planned_runs
        if _normalize_sweep_key(
            entry[0].name,
            entry[2].name,
            entry[3],
            entry[1].high_load_penalty_weight,
            entry[1].high_load_threshold,
        )
        not in completed_sweep_keys
    ]
    skipped_count = len(planned_runs) - len(pending_runs)

    resume_state = ResumeState(
        completed_keys=frozenset(),
        existing_record_count=existing_count,
        repaired_truncated_tail=repaired_tail,
    )
    if progress_callback is not None:
        progress_callback(
            SuitePreparedEvent(
                total_planned=len(planned_runs),
                total_pending=len(pending_runs),
                skipped_count=skipped_count,
                resume_state=resume_state,
            )
        )

    started_at = time.monotonic()
    git_commit = resolve_git_commit()
    records: list[BenchmarkRecord] = []

    for run_index, (instance, point, algorithm, seed) in enumerate(pending_runs, start=1):
        label = (
            f"{algorithm.name} "
            f"[w={point.high_load_penalty_weight:g}, theta={point.high_load_threshold:g}]"
        )
        if progress_callback is not None:
            progress_callback(
                RunStartedEvent(
                    run_index=run_index,
                    total_pending=len(pending_runs),
                    instance_name=instance.name,
                    algorithm_name=label,
                    base_seed=seed,
                )
            )

        point_evaluation = solvers.EvaluationParams(
            penalty_decay_base=base_evaluation.penalty_decay_base,
            max_penalty_days=base_evaluation.max_penalty_days,
            high_load_penalty_weight=point.high_load_penalty_weight,
            high_load_threshold=point.high_load_threshold,
        )
        point_run_config = BenchmarkRunConfig(
            stage_1_time_limit=config.stage_1_time_limit,
            run_stage_2=config.run_stage_2,
            evaluation_params=point_evaluation,
            room_params=config.room_params,
            enforce_single_thread=config.enforce_single_thread,
        )
        record = run_benchmark_run(
            instance,
            algorithm,
            base_seed=seed,
            run_config=point_run_config,
            store=target_store,
            git_commit=git_commit,
        )
        records.append(record)

        if progress_callback is not None:
            progress_callback(
                RunCompletedEvent(
                    run_index=run_index,
                    total_pending=len(pending_runs),
                    record=record,
                )
            )

    if progress_callback is not None:
        progress_callback(
            SuiteCompletedEvent(
                completed_count=len(records),
                total_planned=len(planned_runs),
                skipped_count=skipped_count,
                elapsed_seconds=time.monotonic() - started_at,
            )
        )
    return records


def _algorithm_sort_key(algorithm_name: str) -> tuple[int, str]:
    rank = _ALGORITHM_RANK.get(algorithm_name)
    if rank is not None:
        return (rank, algorithm_name)
    return (len(STANDARD_ALGORITHM_NAMES), algorithm_name)


def _mean_and_standard_deviation(values: Sequence[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    mean_value = statistics.fmean(values)
    standard_deviation = statistics.stdev(values) if len(values) > 1 else 0.0
    return mean_value, standard_deviation


def _summarize_high_load_bucket(
    *,
    instance_name: str,
    sweep_dimension: SweepDimension,
    algorithm_name: str,
    weight: float,
    threshold: float,
    bucket_records: Sequence[BenchmarkRecord],
    zero_weight_proximity_mean: float | None,
) -> HlpSensitivityRow:
    total_penalties: list[float] = []
    proximity_penalties: list[float] = []
    high_load_penalties: list[float] = []
    has_missing_breakdown = False
    stage_2_enabled = False
    stage_2_feasible_runs = 0

    for record in bucket_records:
        stage_1 = record.stage_1
        total_value = _finite_float(stage_1.get("penalty"))
        if bool(stage_1.get("found")) and total_value is not None:
            total_penalties.append(total_value)
            proximity_value = _finite_float(stage_1.get("proximity_penalty"))
            high_load_value = _finite_float(stage_1.get("high_load_penalty"))
            if proximity_value is not None and high_load_value is not None:
                proximity_penalties.append(proximity_value)
                high_load_penalties.append(high_load_value)
            elif _float_matches(weight, 0.0):
                proximity_penalties.append(total_value)
                high_load_penalties.append(0.0)
            else:
                has_missing_breakdown = True

        if record.stage_2 is not None or bool(record.budget.get("run_stage_2", False)):
            stage_2_enabled = True
        if record.stage_2 is not None and bool(record.stage_2.get("found")):
            stage_2_feasible_runs += 1

    total_mean, total_standard_deviation = _mean_and_standard_deviation(total_penalties)
    if proximity_penalties and not has_missing_breakdown:
        proximity_mean, proximity_standard_deviation = _mean_and_standard_deviation(
            proximity_penalties
        )
        high_load_mean, high_load_standard_deviation = _mean_and_standard_deviation(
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

    return HlpSensitivityRow(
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


def build_hlp_sensitivity_table(
    records: Sequence[BenchmarkRecord],
    *,
    algorithms: Sequence[str] | None = None,
    fixed_threshold: float = HLP_WEIGHT_SWEEP_FIXED_THRESHOLD,
    fixed_weight: float = HLP_THRESHOLD_SWEEP_FIXED_WEIGHT,
) -> HlpSensitivityTable:
    """Aggregate HLP ablation / 1D sensitivity records with proximity trade-off vs. HLP=0."""
    if not records:
        raise ValueError("Cannot build HLP sensitivity table from empty benchmark records")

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
        weight, threshold = _extract_high_load_pair(record.evaluation_params)
        instance_order.setdefault(record.instance_name, len(instance_order))
        key = (record.instance_name, algorithm_name, round(weight, 9), round(threshold, 9))
        grouped.setdefault(key, []).append(record)

    if not grouped:
        raise ValueError("No benchmark records matched the selected algorithm filter")

    # Compute deterministic HLP=0 reference proximity mean per (instance_name, algorithm_name),
    # preferring threshold == fixed_threshold and falling back to the smallest threshold.
    zero_candidates: dict[tuple[str, str], list[tuple[float, float]]] = {}
    for (instance_name, algorithm_name, weight, threshold), bucket in grouped.items():
        if not _float_matches(weight, 0.0):
            continue
        baseline_values: list[float] = []
        for record in bucket:
            if not bool(record.stage_1.get("found")):
                continue
            proximity_value = _finite_float(record.stage_1.get("proximity_penalty"))
            if proximity_value is None:
                proximity_value = _finite_float(record.stage_1.get("penalty"))
            if proximity_value is not None:
                baseline_values.append(proximity_value)
        if baseline_values:
            zero_candidates.setdefault((instance_name, algorithm_name), []).append(
                (threshold, statistics.fmean(baseline_values))
            )

    zero_proximity_by_pair: dict[tuple[str, str], float] = {}
    for pair_key, candidates in zero_candidates.items():
        candidates.sort(
            key=lambda item: (0 if _float_matches(item[0], fixed_threshold) else 1, item[0])
        )
        zero_proximity_by_pair[pair_key] = candidates[0][1]

    unique_thresholds_at_fixed_weight = {
        threshold
        for (_instance, _algorithm, weight, threshold) in grouped
        if _float_matches(weight, fixed_weight)
    }
    has_threshold_sweep = len(unique_thresholds_at_fixed_weight) > 1

    rows: list[HlpSensitivityRow] = []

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
            key=_algorithm_sort_key,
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
                        and _float_matches(threshold, fixed_threshold)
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
                        and _float_matches(weight, fixed_weight)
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
                        and not _float_matches(threshold, fixed_threshold)
                        and not _float_matches(weight, fixed_weight)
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

    return HlpSensitivityTable(
        rows=tuple(rows),
        has_multiple_dimensions=has_threshold_sweep,
    )


def render_hlp_sensitivity_markdown(table: HlpSensitivityTable) -> str:
    """Render an HLP ablation / sensitivity table as GitHub-flavored Markdown."""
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


def render_hlp_sensitivity_csv(table: HlpSensitivityTable) -> str:
    """Render an HLP ablation / sensitivity table as RFC 4180 CSV."""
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


def render_hlp_sensitivity_latex(
    table: HlpSensitivityTable,
    *,
    options: LatexTableOptions | None = None,
) -> str:
    """Render an HLP ablation / sensitivity table as LaTeX booktabs."""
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


def render_hlp_sensitivity_for_format(
    table: HlpSensitivityTable,
    export_format: ExportFormat,
    *,
    latex_options: LatexTableOptions | None = None,
) -> str:
    """Render an HLP ablation / sensitivity table in Markdown, CSV, or LaTeX."""
    if export_format == "markdown":
        return render_hlp_sensitivity_markdown(table)
    if export_format == "csv":
        return render_hlp_sensitivity_csv(table)
    return render_hlp_sensitivity_latex(table, options=latex_options)


__all__ = [
    "HLP_SENSITIVITY_ALGORITHM_NAMES",
    "HLP_SENSITIVITY_SEEDS",
    "HLP_THRESHOLD_SWEEP_FIXED_WEIGHT",
    "HLP_THRESHOLD_SWEEP_VALUES",
    "HLP_WEIGHT_SWEEP_FIXED_THRESHOLD",
    "HLP_WEIGHT_SWEEP_VALUES",
    "HlpSensitivityRow",
    "HlpSensitivityTable",
    "HlpSweepPoint",
    "HlpSweepRunKey",
    "SweepDimension",
    "build_hlp_sensitivity_grid",
    "build_hlp_sensitivity_table",
    "render_hlp_sensitivity_csv",
    "render_hlp_sensitivity_for_format",
    "render_hlp_sensitivity_latex",
    "render_hlp_sensitivity_markdown",
    "run_hlp_sensitivity_sweep",
]
