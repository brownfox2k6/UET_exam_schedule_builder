"""1D high-load penalty sensitivity sweep execution and resume helpers."""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from benchmarks.catalog import AlgorithmConfig
from benchmarks.resume import ResumeState
from benchmarks.store import BenchmarkRecord, BenchmarkStore, validate_seed
from benchmarks.table_renderers import finite_float

if TYPE_CHECKING:
    import solvers
    from benchmarks.runner import BenchmarkInstance, BenchmarkRunConfig, SuiteProgressCallback

HIGH_LOAD_PENALTY_SENSITIVITY_ALGORITHM_NAMES: tuple[str, ...] = (
    "DSATUR",
    "DSATUR+SA",
    "ACO+SA",
)
HIGH_LOAD_PENALTY_SENSITIVITY_SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46)
HIGH_LOAD_PENALTY_WEIGHT_SWEEP_VALUES: tuple[float, ...] = (
    0.0,
    10.0,
    50.0,
    100.0,
    250.0,
    500.0,
)
HIGH_LOAD_PENALTY_WEIGHT_SWEEP_FIXED_THRESHOLD: float = 0.8
HIGH_LOAD_PENALTY_THRESHOLD_SWEEP_VALUES: tuple[float, ...] = (0.7, 0.8, 0.9)
HIGH_LOAD_PENALTY_THRESHOLD_SWEEP_FIXED_WEIGHT: float = 500.0

HighLoadPenaltySweepRunKey = tuple[str, str, int, float, float]

_FLOAT_TOLERANCE = 1e-9


@dataclass(frozen=True, slots=True)
class HighLoadPenaltySweepPoint:
    """Single (high_load_penalty_weight, high_load_threshold) point in the 1D sweep."""

    high_load_penalty_weight: float
    high_load_threshold: float


def build_high_load_penalty_sensitivity_grid(
    *,
    weight_values: Sequence[float] = HIGH_LOAD_PENALTY_WEIGHT_SWEEP_VALUES,
    fixed_threshold: float = HIGH_LOAD_PENALTY_WEIGHT_SWEEP_FIXED_THRESHOLD,
    threshold_values: Sequence[float] = HIGH_LOAD_PENALTY_THRESHOLD_SWEEP_VALUES,
    fixed_weight: float = HIGH_LOAD_PENALTY_THRESHOLD_SWEEP_FIXED_WEIGHT,
) -> tuple[HighLoadPenaltySweepPoint, ...]:
    """Return deduplicated 1D weight-sweep and threshold-sweep grid points."""
    points: list[HighLoadPenaltySweepPoint] = []
    seen: set[tuple[float, float]] = set()

    for weight in weight_values:
        key = (float(weight), float(fixed_threshold))
        if key not in seen:
            seen.add(key)
            points.append(
                HighLoadPenaltySweepPoint(
                    high_load_penalty_weight=key[0],
                    high_load_threshold=key[1],
                )
            )
    for threshold in threshold_values:
        key = (float(fixed_weight), float(threshold))
        if key not in seen:
            seen.add(key)
            points.append(
                HighLoadPenaltySweepPoint(
                    high_load_penalty_weight=key[0],
                    high_load_threshold=key[1],
                )
            )
    return tuple(points)


def float_matches(left: float, right: float) -> bool:
    """Return True when two floats agree within the shared high-load sweep tolerance."""
    return math.isclose(left, right, rel_tol=_FLOAT_TOLERANCE, abs_tol=_FLOAT_TOLERANCE)


def extract_high_load_penalty_pair(
    evaluation_params: Mapping[str, Any],
) -> tuple[float, float]:
    """Extract ``(high_load_penalty_weight, high_load_threshold)`` with canonical defaults."""
    raw_weight = finite_float(evaluation_params.get("high_load_penalty_weight"))
    weight = raw_weight if raw_weight is not None else 0.0
    raw_threshold = finite_float(evaluation_params.get("high_load_threshold"))
    threshold = (
        raw_threshold
        if raw_threshold is not None
        else HIGH_LOAD_PENALTY_WEIGHT_SWEEP_FIXED_THRESHOLD
    )
    return weight, threshold


def _normalize_sweep_key(
    instance_name: str,
    algorithm_name: str,
    base_seed: int,
    high_load_penalty_weight: float,
    high_load_threshold: float,
) -> HighLoadPenaltySweepRunKey:
    return (
        instance_name,
        algorithm_name,
        base_seed,
        round(float(high_load_penalty_weight), 9),
        round(float(high_load_threshold), 9),
    )


def _values_match(left: Any, right: Any) -> bool:
    if left is None or right is None:
        return left is right
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left is right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return float_matches(float(left), float(right))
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
) -> tuple[frozenset[HighLoadPenaltySweepRunKey], int, bool]:
    repair_result = store.load_and_repair_tail()
    completed_keys: set[HighLoadPenaltySweepRunKey] = set()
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

        weight, threshold = extract_high_load_penalty_pair(record.evaluation_params)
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


def run_high_load_penalty_sensitivity_sweep(
    instances: Sequence[BenchmarkInstance],
    algorithms: Sequence[AlgorithmConfig],
    seeds: Sequence[int],
    *,
    sweep_points: Sequence[HighLoadPenaltySweepPoint] | None = None,
    run_config: BenchmarkRunConfig | None = None,
    output_path: Path | None = None,
    store: BenchmarkStore | None = None,
    resume: bool = False,
    progress_callback: SuiteProgressCallback | None = None,
) -> list[BenchmarkRecord]:
    """Execute the 1D high-load penalty sweep across (instance, sweep_point, algorithm, seed)."""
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

    grid = (
        tuple(sweep_points)
        if sweep_points is not None
        else build_high_load_penalty_sensitivity_grid()
    )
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

    planned_runs: list[
        tuple[BenchmarkInstance, HighLoadPenaltySweepPoint, AlgorithmConfig, int]
    ] = [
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


__all__ = [
    "HIGH_LOAD_PENALTY_SENSITIVITY_ALGORITHM_NAMES",
    "HIGH_LOAD_PENALTY_SENSITIVITY_SEEDS",
    "HIGH_LOAD_PENALTY_THRESHOLD_SWEEP_FIXED_WEIGHT",
    "HIGH_LOAD_PENALTY_THRESHOLD_SWEEP_VALUES",
    "HIGH_LOAD_PENALTY_WEIGHT_SWEEP_FIXED_THRESHOLD",
    "HIGH_LOAD_PENALTY_WEIGHT_SWEEP_VALUES",
    "HighLoadPenaltySweepPoint",
    "HighLoadPenaltySweepRunKey",
    "build_high_load_penalty_sensitivity_grid",
    "extract_high_load_penalty_pair",
    "float_matches",
    "run_high_load_penalty_sensitivity_sweep",
]
