"""Multi-seed Stage-1 and Stage-2 CETP benchmark execution engine and suite orchestration."""

from __future__ import annotations

import copy
import math
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import solvers
from benchmarks.catalog import AlgorithmConfig
from benchmarks.resume import ExpectedResumeConfig, ResumeState, prepare_resume_state
from benchmarks.store import (
    BenchmarkRecord,
    BenchmarkStore,
    validate_seed,
)
from benchmarks.synthetic import SyntheticInstance
from benchmarks.toronto_dataset import TorontoDataset
from benchmarks.uet_dataset import OfficialBaseline, UetDataset

_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
_PENALTY_RELATIVE_TOLERANCE = 1e-9
_PENALTY_ABSOLUTE_TOLERANCE = 1e-9


@dataclass(frozen=True, slots=True)
class BenchmarkInstance:
    """Normalized benchmark problem bundle accepted by the execution engine."""

    name: str
    problem: solvers.ProblemData
    dataset_metadata: Mapping[str, Any]
    baseline: OfficialBaseline | None = None

    @classmethod
    def from_uet_dataset(
        cls,
        dataset: UetDataset,
        *,
        baseline: OfficialBaseline | None = None,
        name: str | None = None,
    ) -> BenchmarkInstance:
        """Wrap a loaded UET dataset and optional official-schedule baseline."""
        return cls(
            name=name if name is not None else dataset.metadata.dataset,
            problem=dataset.problem,
            dataset_metadata=dataset.metadata.to_dict(),
            baseline=baseline,
        )

    @classmethod
    def from_synthetic_instance(
        cls,
        instance: SyntheticInstance,
        *,
        name: str | None = None,
    ) -> BenchmarkInstance:
        """Wrap a generated synthetic CETP instance."""
        default_name = f"synthetic_{instance.metadata.tier}_seed{instance.metadata.seed}"
        return cls(
            name=name if name is not None else default_name,
            problem=instance.problem,
            dataset_metadata=instance.metadata.to_dict(),
            baseline=None,
        )

    @classmethod
    def from_toronto_dataset(
        cls,
        dataset: TorontoDataset,
        *,
        name: str | None = None,
    ) -> BenchmarkInstance:
        """Wrap a loaded Capacitated Toronto benchmark instance."""
        return cls(
            name=name if name is not None else dataset.metadata.dataset,
            problem=dataset.problem,
            dataset_metadata=dataset.metadata.to_dict(),
            baseline=None,
        )


@dataclass(frozen=True, slots=True)
class BenchmarkRunConfig:
    """Shared execution budget, evaluation, and threading policy across benchmark runs."""

    stage_1_time_limit: float | None = 10.0
    run_stage_2: bool = True
    evaluation_params: solvers.EvaluationParams | None = None
    room_params: solvers.RoomAssignmentParams | None = None
    enforce_single_thread: bool = True

    def to_budget_dict(self, *, stage_1a_time_fraction: float | None = None) -> dict[str, Any]:
        """Serialize execution budget policy for JSONL persistence and --resume checks."""
        return {
            "stage_1_time_limit": self.stage_1_time_limit,
            "stage_1a_time_fraction": stage_1a_time_fraction,
            "run_stage_2": self.run_stage_2,
            "enforce_single_thread": self.enforce_single_thread,
        }


@dataclass(frozen=True, slots=True)
class SuitePreparedEvent:
    """Progress event emitted after resume preparation and pending-run filtering."""

    total_planned: int
    total_pending: int
    skipped_count: int
    resume_state: ResumeState


@dataclass(frozen=True, slots=True)
class RunStartedEvent:
    """Progress event emitted immediately before executing a single benchmark run."""

    run_index: int
    total_pending: int
    instance_name: str
    algorithm_name: str
    base_seed: int


@dataclass(frozen=True, slots=True)
class RunCompletedEvent:
    """Progress event emitted immediately after persisting a single benchmark run."""

    run_index: int
    total_pending: int
    record: BenchmarkRecord


@dataclass(frozen=True, slots=True)
class SuiteCompletedEvent:
    """Progress event emitted when a benchmark suite completes (including zero-run no-ops)."""

    completed_count: int
    total_planned: int
    skipped_count: int
    elapsed_seconds: float


BenchmarkSuiteEvent = SuitePreparedEvent | RunStartedEvent | RunCompletedEvent | SuiteCompletedEvent
SuiteProgressCallback = Callable[[BenchmarkSuiteEvent], None]


def resolve_git_commit(repository_directory: Path | None = None) -> str | None:
    """Return the current Git HEAD commit SHA, or None if unavailable."""
    target_directory = (
        repository_directory if repository_directory is not None else _REPOSITORY_ROOT
    )
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=target_directory,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    if completed.returncode != 0:
        return None
    commit_sha = completed.stdout.strip()
    return commit_sha if commit_sha else None


def _build_stage_1_budget(stage_1_time_limit: float | None) -> solvers.SearchBudget:
    if isinstance(stage_1_time_limit, bool):
        raise ValueError(
            f"Invalid stage_1_time_limit={stage_1_time_limit!r}: "
            "must be a positive finite number or None"
        )
    try:
        return solvers.SearchBudget(time_limit=stage_1_time_limit)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid stage_1_time_limit={stage_1_time_limit!r}: {error}") from error


def _validate_run_config(run_config: BenchmarkRunConfig) -> solvers.SearchBudget:
    slot_budget = _build_stage_1_budget(run_config.stage_1_time_limit)
    if not isinstance(run_config.enforce_single_thread, bool):
        raise ValueError(
            f"enforce_single_thread must be a boolean, got {run_config.enforce_single_thread!r}"
        )
    return slot_budget


@dataclass(frozen=True, slots=True)
class _PreparedAlgorithm:
    """Validated algorithm name paired with its immutable Stage-1/Stage-2 execution plan."""

    name: str
    plan: solvers.TimetablePlan

    def to_algorithm_dict(self) -> dict[str, Any]:
        """Serialize the snapshotted algorithm configuration for JSONL persistence."""
        return AlgorithmConfig(
            name=self.name,
            constructor=self.plan.constructor,
            improver=self.plan.improver,
            stage_1a_time_fraction=self.plan.stage_1a_time_fraction,
        ).to_dict()


def _prepare_algorithm_plan(
    algorithm: AlgorithmConfig,
    run_config: BenchmarkRunConfig,
    slot_budget: solvers.SearchBudget,
) -> _PreparedAlgorithm:
    if not isinstance(algorithm.name, str) or not algorithm.name.strip():
        raise ValueError("algorithm.name must be a non-empty string")
    if algorithm.constructor is None:
        raise ValueError(
            "algorithm.constructor must be DsaturConstruction, AntColonyOptimization, "
            "or MemeticAntColonyOptimization, got NoneType"
        )
    plan = solvers.prepare_timetable_plan(
        algorithm.constructor,
        run_config.evaluation_params,
        improver=algorithm.improver,
        room_params=run_config.room_params,
        run_stage_2=run_config.run_stage_2,
        budget=slot_budget,
        stage_1a_time_fraction=algorithm.stage_1a_time_fraction,
        has_callback=False,
    )
    constructor_num_workers: int | None = None
    if isinstance(plan.constructor, solvers.AntColonyOptimization):
        constructor_num_workers = plan.constructor.num_workers
    elif isinstance(plan.constructor, solvers.MemeticAntColonyOptimization):
        constructor_num_workers = plan.constructor.ant_colony.num_workers
    if (
        run_config.enforce_single_thread
        and constructor_num_workers is not None
        and constructor_num_workers != 1
    ):
        raise ValueError(
            f"Algorithm {algorithm.name!r} has num_workers={constructor_num_workers}, "
            "which violates enforce_single_thread=True; pass enforce_single_thread=False "
            "for parallel scaling experiments"
        )
    if (
        run_config.enforce_single_thread
        and plan.room_params is not None
        and plan.room_params.num_workers != 1
    ):
        raise ValueError(
            f"room_params.num_workers={plan.room_params.num_workers} violates "
            "enforce_single_thread=True; pass enforce_single_thread=False "
            "for parallel scaling experiments"
        )
    return _PreparedAlgorithm(name=algorithm.name, plan=plan)


def _verify_feasible_stage_1(
    problem: solvers.ProblemData,
    slot_result: solvers.SlotResult,
    evaluation_params: solvers.EvaluationParams,
    *,
    algorithm_name: str,
    instance_name: str,
    base_seed: int,
) -> None:
    if not slot_result.found:
        return
    solvers.validate_schedule(problem, slot_result.schedule)
    diagnostics = solvers.diagnose_schedule(problem, slot_result.schedule, evaluation_params)
    if not math.isclose(
        slot_result.penalty,
        diagnostics.total_penalty,
        rel_tol=_PENALTY_RELATIVE_TOLERANCE,
        abs_tol=_PENALTY_ABSOLUTE_TOLERANCE,
    ):
        raise RuntimeError(
            f"Stage-1 penalty mismatch for instance={instance_name!r}, "
            f"algorithm={algorithm_name!r}, seed={base_seed}: "
            f"solver reported {slot_result.penalty!r}, "
            f"diagnose_schedule returned {diagnostics.total_penalty!r}"
        )
    if not math.isclose(
        slot_result.proximity_penalty,
        diagnostics.proximity_penalty,
        rel_tol=_PENALTY_RELATIVE_TOLERANCE,
        abs_tol=_PENALTY_ABSOLUTE_TOLERANCE,
    ) or not math.isclose(
        slot_result.high_load_penalty,
        diagnostics.high_load_penalty,
        rel_tol=_PENALTY_RELATIVE_TOLERANCE,
        abs_tol=_PENALTY_ABSOLUTE_TOLERANCE,
    ):
        raise RuntimeError(
            f"Stage-1 objective breakdown mismatch for instance={instance_name!r}, "
            f"algorithm={algorithm_name!r}, seed={base_seed}: "
            f"solver reported (proximity={slot_result.proximity_penalty!r}, "
            f"high_load={slot_result.high_load_penalty!r}), "
            f"diagnose_schedule returned (proximity={diagnostics.proximity_penalty!r}, "
            f"high_load={diagnostics.high_load_penalty!r})"
        )
    if (
        abs((slot_result.proximity_penalty + slot_result.high_load_penalty) - slot_result.penalty)
        > _PENALTY_ABSOLUTE_TOLERANCE
    ):
        raise RuntimeError(
            f"Stage-1 objective decomposition invariant violated for instance={instance_name!r}, "
            f"algorithm={algorithm_name!r}, seed={base_seed}: "
            f"proximity ({slot_result.proximity_penalty!r}) + high_load "
            f"({slot_result.high_load_penalty!r}) != total ({slot_result.penalty!r})"
        )


def _verify_feasible_stage_2(
    room_assignment: solvers.RoomAssignment | None,
    *,
    algorithm_name: str,
    instance_name: str,
    base_seed: int,
) -> None:
    if room_assignment is None or not room_assignment.found:
        return
    if (
        room_assignment.optimal_slot_count + room_assignment.feasible_slot_count
        != room_assignment.non_empty_slot_count
    ):
        raise RuntimeError(
            f"Stage-2 slot optimality count invariant violated for instance={instance_name!r}, "
            f"algorithm={algorithm_name!r}, seed={base_seed}: "
            f"optimal ({room_assignment.optimal_slot_count}) + feasible "
            f"({room_assignment.feasible_slot_count}) != non_empty "
            f"({room_assignment.non_empty_slot_count})"
        )
    if room_assignment.status == solvers.RoomAssignmentStatus.OPTIMAL and (
        room_assignment.feasible_slot_count != 0 or room_assignment.total_objective_gap != 0.0
    ):
        raise RuntimeError(
            f"Stage-2 OPTIMAL telemetry invariant violated for instance={instance_name!r}, "
            f"algorithm={algorithm_name!r}, seed={base_seed}: "
            f"feasible_slot_count={room_assignment.feasible_slot_count}, "
            f"total_objective_gap={room_assignment.total_objective_gap!r}"
        )


def _resolve_target_store(
    output_path: Path | None,
    store: BenchmarkStore | None,
) -> BenchmarkStore | None:
    if output_path is not None and store is not None:
        raise ValueError("Pass either output_path or store, not both")
    if store is not None:
        return store
    if output_path is not None:
        return BenchmarkStore(output_path)
    return None


def _execute_benchmark_run(
    instance: BenchmarkInstance,
    prepared: _PreparedAlgorithm,
    *,
    base_seed: int,
    run_config: BenchmarkRunConfig,
    store: BenchmarkStore | None,
    git_commit: str | None,
) -> BenchmarkRecord:
    plan = prepared.plan
    if plan.room_params is not None:
        timetable = plan.run_timetable(instance.problem, base_seed=base_seed)
        slot_result = timetable.slots
        room_assignment = timetable.rooms
    else:
        slot_result = plan.run_slots(instance.problem, base_seed=base_seed)
        room_assignment = None

    _verify_feasible_stage_1(
        instance.problem,
        slot_result,
        plan.evaluation_params,
        algorithm_name=prepared.name,
        instance_name=instance.name,
        base_seed=base_seed,
    )
    _verify_feasible_stage_2(
        room_assignment,
        algorithm_name=prepared.name,
        instance_name=instance.name,
        base_seed=base_seed,
    )

    resolved_commit = git_commit if git_commit is not None else resolve_git_commit()
    record = BenchmarkRecord(
        git_commit=resolved_commit,
        timestamp=datetime.now(UTC).isoformat(),
        instance_name=instance.name,
        dataset_metadata=copy.deepcopy(dict(instance.dataset_metadata)),
        baseline=instance.baseline.to_dict() if instance.baseline is not None else None,
        algorithm=prepared.to_algorithm_dict(),
        evaluation_params=plan.evaluation_params.to_dict(),
        room_params=plan.room_params.to_dict() if plan.room_params is not None else None,
        base_seed=base_seed,
        budget=run_config.to_budget_dict(stage_1a_time_fraction=plan.stage_1a_time_fraction),
        stage_1=slot_result.to_dict(),
        stage_2=room_assignment.to_dict() if room_assignment is not None else None,
    )

    if store is not None:
        store.append(record)

    return record


def run_benchmark_run(
    instance: BenchmarkInstance,
    algorithm: AlgorithmConfig,
    *,
    base_seed: int = 42,
    run_config: BenchmarkRunConfig | None = None,
    output_path: Path | None = None,
    store: BenchmarkStore | None = None,
    git_commit: str | None = None,
) -> BenchmarkRecord:
    """Execute one (instance, algorithm, seed) benchmark run, verify it, and optionally persist."""
    validated_seed = validate_seed(base_seed)
    config = run_config if run_config is not None else BenchmarkRunConfig()
    slot_budget = _validate_run_config(config)
    prepared = _prepare_algorithm_plan(algorithm, config, slot_budget)
    target_store = _resolve_target_store(output_path, store)
    return _execute_benchmark_run(
        instance,
        prepared,
        base_seed=validated_seed,
        run_config=config,
        store=target_store,
        git_commit=git_commit,
    )


def _emit_progress(
    progress_callback: SuiteProgressCallback | None,
    event: BenchmarkSuiteEvent,
) -> None:
    if progress_callback is not None:
        progress_callback(event)


def run_benchmark_suite(
    instances: Sequence[BenchmarkInstance],
    algorithms: Sequence[AlgorithmConfig],
    seeds: Sequence[int],
    *,
    run_config: BenchmarkRunConfig | None = None,
    output_path: Path | None = None,
    store: BenchmarkStore | None = None,
    resume: bool = False,
    progress_callback: SuiteProgressCallback | None = None,
) -> list[BenchmarkRecord]:
    """Run planned (instance, algorithm, seed) runs with optional --resume and progress events."""
    if not isinstance(resume, bool):
        raise ValueError(f"resume must be a boolean, got {resume!r}")
    if not instances:
        raise ValueError("instances must not be empty")
    if not algorithms:
        raise ValueError("algorithms must not be empty")
    if not seeds:
        raise ValueError("seeds must not be empty")

    config = run_config if run_config is not None else BenchmarkRunConfig()
    slot_budget = _validate_run_config(config)
    validated_seeds = [validate_seed(seed) for seed in seeds]
    prepared_algorithms = [
        _prepare_algorithm_plan(algorithm, config, slot_budget) for algorithm in algorithms
    ]
    target_store = _resolve_target_store(output_path, store)
    if resume and target_store is None:
        raise ValueError("resume=True requires output_path or store")

    if resume:
        assert target_store is not None
        reference_plan = prepared_algorithms[0].plan
        expected_resume_config = ExpectedResumeConfig(
            base_budget=config.to_budget_dict(),
            evaluation_params=reference_plan.evaluation_params.to_dict(),
            room_params=(
                reference_plan.room_params.to_dict()
                if reference_plan.room_params is not None
                else None
            ),
            algorithms_by_name={
                prepared.name: prepared.to_algorithm_dict() for prepared in prepared_algorithms
            },
        )
        resume_state = prepare_resume_state(
            target_store,
            expected=expected_resume_config,
        )
    else:
        resume_state = ResumeState(
            completed_keys=frozenset(),
            existing_record_count=0,
            repaired_truncated_tail=False,
        )

    planned_runs = [
        (instance, prepared, seed)
        for instance in instances
        for prepared in prepared_algorithms
        for seed in validated_seeds
    ]
    pending_runs = [
        (instance, prepared, seed)
        for instance, prepared, seed in planned_runs
        if (instance.name, prepared.name, seed) not in resume_state.completed_keys
    ]
    total_planned = len(planned_runs)
    total_pending = len(pending_runs)
    skipped_count = total_planned - total_pending

    _emit_progress(
        progress_callback,
        SuitePreparedEvent(
            total_planned=total_planned,
            total_pending=total_pending,
            skipped_count=skipped_count,
            resume_state=resume_state,
        ),
    )

    if not pending_runs:
        _emit_progress(
            progress_callback,
            SuiteCompletedEvent(
                completed_count=0,
                total_planned=total_planned,
                skipped_count=skipped_count,
                elapsed_seconds=0.0,
            ),
        )
        return []

    commit_sha = resolve_git_commit()
    suite_start_time = time.monotonic()
    records: list[BenchmarkRecord] = []
    for run_index, (instance, prepared, seed) in enumerate(pending_runs, start=1):
        _emit_progress(
            progress_callback,
            RunStartedEvent(
                run_index=run_index,
                total_pending=total_pending,
                instance_name=instance.name,
                algorithm_name=prepared.name,
                base_seed=seed,
            ),
        )
        record = _execute_benchmark_run(
            instance,
            prepared,
            base_seed=seed,
            run_config=config,
            store=target_store,
            git_commit=commit_sha,
        )
        _emit_progress(
            progress_callback,
            RunCompletedEvent(
                run_index=run_index,
                total_pending=total_pending,
                record=record,
            ),
        )
        records.append(record)

    total_elapsed = time.monotonic() - suite_start_time
    _emit_progress(
        progress_callback,
        SuiteCompletedEvent(
            completed_count=total_pending,
            total_planned=total_planned,
            skipped_count=skipped_count,
            elapsed_seconds=total_elapsed,
        ),
    )
    return records


__all__ = [
    "BenchmarkInstance",
    "BenchmarkRunConfig",
    "BenchmarkSuiteEvent",
    "RunCompletedEvent",
    "RunStartedEvent",
    "SuiteCompletedEvent",
    "SuitePreparedEvent",
    "SuiteProgressCallback",
    "resolve_git_commit",
    "run_benchmark_run",
    "run_benchmark_suite",
]
