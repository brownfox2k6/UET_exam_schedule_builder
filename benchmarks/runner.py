"""Multi-seed Stage-1 and Stage-2 CETP benchmark execution engine and JSONL persistence."""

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
from benchmarks.store import (
    DEFAULT_RESULTS_DIRECTORY,
    BenchmarkRecord,
    BenchmarkStore,
    validate_seed,
)
from benchmarks.synthetic import SyntheticInstance
from benchmarks.uet_dataset import OfficialBaseline, UetDataset

DEFAULT_HYBRID_STAGE_1A_TIME_FRACTION = 0.5
_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
_PENALTY_RELATIVE_TOLERANCE = 1e-9
_PENALTY_ABSOLUTE_TOLERANCE = 1e-9

RunKey = tuple[str, str, int]


@dataclass(frozen=True, slots=True)
class ResumeState:
    """Summary of completed runs recovered from an existing JSONL output file."""

    completed_keys: frozenset[RunKey]
    existing_record_count: int
    repaired_truncated_tail: bool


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


@dataclass(frozen=True, slots=True)
class AlgorithmConfig:
    """Named Stage-1a + optional Stage-1b solver configuration."""

    name: str
    constructor: solvers.SlotConstructorConfig
    improver: solvers.SlotImproverConfig | None = None
    stage_1a_time_fraction: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize algorithm identity and solver parameters into a JSON-compatible dict."""
        return _serialize_algorithm(
            self.name,
            self.constructor,
            self.improver,
            self.stage_1a_time_fraction,
        )


def _serialize_algorithm(
    name: str,
    constructor: solvers.SlotConstructorConfig,
    improver: solvers.SlotImproverConfig | None,
    stage_1a_time_fraction: float | None,
) -> dict[str, Any]:
    return {
        "name": name,
        "constructor": {
            "type": type(constructor).__name__,
            "params": constructor.to_dict(),
        },
        "improver": (
            {
                "type": type(improver).__name__,
                "params": improver.to_dict(),
            }
            if improver is not None
            else None
        ),
        "stage_1a_time_fraction": stage_1a_time_fraction,
    }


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


def build_standard_algorithms(
    *,
    stage_1a_time_fraction: float = DEFAULT_HYBRID_STAGE_1A_TIME_FRACTION,
    time_budgeted: bool = True,
) -> tuple[AlgorithmConfig, ...]:
    """Return the standard pure and hybrid Stage-1 algorithm suite for thesis benchmarks."""
    solvers.validate_stage_1a_time_fraction(stage_1a_time_fraction)
    tabu_iterations = None if time_budgeted else 500
    trajectory_iterations = None if time_budgeted else 10000
    ant_colony_iterations = None if time_budgeted else 100
    local_search_improvements = None if time_budgeted else 10
    local_search_patience = None if time_budgeted else 100
    # Horizon cooling activates in C++ SimulatedAnnealing when cooling_rate is None.
    annealing_cooling_rate = None if time_budgeted else 0.999

    return (
        AlgorithmConfig(name="DSATUR", constructor=solvers.DsaturConstruction()),
        AlgorithmConfig(
            name="DSATUR+LS",
            constructor=solvers.DsaturConstruction(),
            improver=solvers.LocalSearch(
                max_improvements=local_search_improvements,
                patience=local_search_patience,
            ),
        ),
        AlgorithmConfig(
            name="DSATUR+TS",
            constructor=solvers.DsaturConstruction(),
            improver=solvers.TabuSearch(num_iterations=tabu_iterations),
        ),
        AlgorithmConfig(
            name="DSATUR+SA",
            constructor=solvers.DsaturConstruction(),
            improver=solvers.SimulatedAnnealing(
                num_iterations=trajectory_iterations,
                cooling_rate=annealing_cooling_rate,
            ),
        ),
        AlgorithmConfig(
            name="DSATUR+LAHC",
            constructor=solvers.DsaturConstruction(),
            improver=solvers.LateAcceptance(num_iterations=trajectory_iterations),
        ),
        AlgorithmConfig(
            name="DSATUR+GD",
            constructor=solvers.DsaturConstruction(),
            improver=solvers.GreatDeluge(num_iterations=trajectory_iterations),
        ),
        AlgorithmConfig(
            name="ACO",
            constructor=solvers.AntColonyOptimization(
                num_iterations=ant_colony_iterations,
                num_workers=1,
            ),
        ),
        AlgorithmConfig(
            name="ACO+LS",
            constructor=solvers.AntColonyOptimization(
                num_iterations=ant_colony_iterations,
                num_workers=1,
            ),
            improver=solvers.LocalSearch(
                max_improvements=local_search_improvements,
                patience=local_search_patience,
            ),
            stage_1a_time_fraction=stage_1a_time_fraction,
        ),
        AlgorithmConfig(
            name="ACO+TS",
            constructor=solvers.AntColonyOptimization(
                num_iterations=ant_colony_iterations,
                num_workers=1,
            ),
            improver=solvers.TabuSearch(num_iterations=tabu_iterations),
            stage_1a_time_fraction=stage_1a_time_fraction,
        ),
        AlgorithmConfig(
            name="ACO+SA",
            constructor=solvers.AntColonyOptimization(
                num_iterations=ant_colony_iterations,
                num_workers=1,
            ),
            improver=solvers.SimulatedAnnealing(
                num_iterations=trajectory_iterations,
                cooling_rate=annealing_cooling_rate,
            ),
            stage_1a_time_fraction=stage_1a_time_fraction,
        ),
    )


STANDARD_ALGORITHM_NAMES: tuple[str, ...] = tuple(
    algorithm.name for algorithm in build_standard_algorithms()
)


def select_standard_algorithms(
    selected_names: Sequence[str],
    *,
    stage_1a_time_fraction: float = DEFAULT_HYBRID_STAGE_1A_TIME_FRACTION,
    time_budgeted: bool = True,
) -> tuple[AlgorithmConfig, ...]:
    """Validate, deduplicate, and return standard AlgorithmConfig entries for selected names."""
    if not selected_names:
        raise ValueError("selected_names must specify at least one algorithm name")
    catalog = {
        algorithm.name: algorithm
        for algorithm in build_standard_algorithms(
            stage_1a_time_fraction=stage_1a_time_fraction,
            time_budgeted=time_budgeted,
        )
    }
    unknown = [name for name in selected_names if name not in catalog]
    if unknown:
        valid_names = ", ".join(catalog)
        raise ValueError(f"Unknown algorithm name(s) {unknown}; expected subset of [{valid_names}]")

    deduplicated: list[AlgorithmConfig] = []
    seen: set[str] = set()
    for name in selected_names:
        if name not in seen:
            seen.add(name)
            deduplicated.append(catalog[name])
    return tuple(deduplicated)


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


def _prepare_algorithm_plan(
    algorithm: AlgorithmConfig,
    run_config: BenchmarkRunConfig,
    slot_budget: solvers.SearchBudget,
) -> solvers.TimetablePlan:
    if not isinstance(algorithm.name, str) or not algorithm.name.strip():
        raise ValueError("algorithm.name must be a non-empty string")
    if algorithm.constructor is None:
        raise ValueError(
            "algorithm.constructor must be DsaturConstruction or AntColonyOptimization, "
            "got NoneType"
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
    if (
        run_config.enforce_single_thread
        and isinstance(plan.constructor, solvers.AntColonyOptimization)
        and plan.constructor.num_workers != 1
    ):
        raise ValueError(
            f"Algorithm {algorithm.name!r} has num_workers={plan.constructor.num_workers}, "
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
    return plan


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
    verified_penalty = solvers.evaluate_schedule(problem, slot_result.schedule, evaluation_params)
    if not math.isclose(
        slot_result.penalty,
        verified_penalty,
        rel_tol=_PENALTY_RELATIVE_TOLERANCE,
        abs_tol=_PENALTY_ABSOLUTE_TOLERANCE,
    ):
        raise RuntimeError(
            f"Stage-1 penalty mismatch for instance={instance_name!r}, "
            f"algorithm={algorithm_name!r}, seed={base_seed}: "
            f"solver reported {slot_result.penalty!r}, "
            f"evaluate_schedule returned {verified_penalty!r}"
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
    algorithm_name: str,
    plan: solvers.TimetablePlan,
    *,
    base_seed: int,
    run_config: BenchmarkRunConfig,
    store: BenchmarkStore | None,
    git_commit: str | None,
) -> BenchmarkRecord:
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
        algorithm_name=algorithm_name,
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
        algorithm=_serialize_algorithm(
            algorithm_name,
            plan.constructor,
            plan.improver,
            plan.stage_1a_time_fraction,
        ),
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
    plan = _prepare_algorithm_plan(algorithm, config, slot_budget)
    target_store = _resolve_target_store(output_path, store)
    return _execute_benchmark_run(
        instance,
        algorithm.name,
        plan,
        base_seed=validated_seed,
        run_config=config,
        store=target_store,
        git_commit=git_commit,
    )


def _is_positive_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and float(value) > 0.0


def _values_match(left: Any, right: Any) -> bool:
    if left is None or right is None:
        return left is right
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left is right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return math.isclose(float(left), float(right), rel_tol=1e-9, abs_tol=1e-9)
    return bool(left == right)


def _require_matching_field(
    field_name: str,
    existing_value: Any,
    current_value: Any,
    *,
    line_number: int,
    output_path: Path,
) -> None:
    if not _values_match(existing_value, current_value):
        raise ValueError(
            f"Cannot resume {output_path}: record at line {line_number} used "
            f"{field_name}={existing_value!r}, but current run uses {current_value!r}"
        )


def _verify_record_resume_compatibility(
    record: BenchmarkRecord,
    *,
    expected_budget: Mapping[str, Any],
    expected_evaluation_params: Mapping[str, Any],
    default_evaluation_params: Mapping[str, Any],
    line_number: int,
    output_path: Path,
) -> None:
    for field_name in sorted(set(expected_budget.keys()) | set(record.budget.keys())):
        if field_name not in expected_budget:
            raise ValueError(
                f"Cannot resume {output_path}: record at line {line_number} has unexpected "
                f"budget key {field_name!r}={record.budget[field_name]!r}"
            )
        _require_matching_field(
            field_name,
            record.budget.get(field_name),
            expected_budget[field_name],
            line_number=line_number,
            output_path=output_path,
        )

    existing_evaluation_params = record.evaluation_params
    active_weight = expected_evaluation_params.get("high_load_penalty_weight", 0.0)
    existing_weight = existing_evaluation_params.get(
        "high_load_penalty_weight",
        default_evaluation_params.get("high_load_penalty_weight", 0.0),
    )
    high_load_active = _is_positive_number(active_weight) or _is_positive_number(existing_weight)

    for field_name in sorted(
        set(expected_evaluation_params.keys()) | set(existing_evaluation_params.keys())
    ):
        if field_name not in expected_evaluation_params:
            raise ValueError(
                f"Cannot resume {output_path}: record at line {line_number} has unexpected "
                f"evaluation_params key {field_name!r}={existing_evaluation_params[field_name]!r}"
            )
        if field_name == "penalty_decay_base" and field_name not in existing_evaluation_params:
            continue
        if field_name == "high_load_threshold" and not high_load_active:
            continue
        existing_value = existing_evaluation_params.get(
            field_name, default_evaluation_params.get(field_name)
        )
        _require_matching_field(
            field_name,
            existing_value,
            expected_evaluation_params[field_name],
            line_number=line_number,
            output_path=output_path,
        )


def _prepare_resume_state(
    store: BenchmarkStore,
    *,
    algorithms: Sequence[AlgorithmConfig],
    run_config: BenchmarkRunConfig,
    evaluation_params: solvers.EvaluationParams,
) -> ResumeState:
    repair_result = store.load_and_repair_tail()
    algorithms_by_name = {algorithm.name: algorithm for algorithm in algorithms}
    expected_evaluation_params = evaluation_params.to_dict()
    default_evaluation_params = solvers.EvaluationParams().to_dict()

    completed_keys: set[RunKey] = set()
    for entry in repair_result.entries:
        record = entry.record
        algorithm_name = record.algorithm.get("name")
        if not isinstance(algorithm_name, str):
            raise ValueError(f"Existing record in {store.path} is missing algorithm.name")
        matching_algorithm = algorithms_by_name.get(algorithm_name)
        expected_fraction = (
            matching_algorithm.stage_1a_time_fraction
            if matching_algorithm is not None
            else record.algorithm.get("stage_1a_time_fraction")
        )
        expected_budget = run_config.to_budget_dict(stage_1a_time_fraction=expected_fraction)
        _verify_record_resume_compatibility(
            record,
            expected_budget=expected_budget,
            expected_evaluation_params=expected_evaluation_params,
            default_evaluation_params=default_evaluation_params,
            line_number=entry.line_number,
            output_path=store.path,
        )
        completed_keys.add((record.instance_name, algorithm_name, record.base_seed))

    return ResumeState(
        completed_keys=frozenset(completed_keys),
        existing_record_count=len(repair_result.entries),
        repaired_truncated_tail=repair_result.repaired_truncated_tail,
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
    plans_by_index = [
        _prepare_algorithm_plan(algorithm, config, slot_budget) for algorithm in algorithms
    ]
    target_store = _resolve_target_store(output_path, store)
    if resume and target_store is None:
        raise ValueError("resume=True requires output_path or store")

    effective_evaluation_params = (
        config.evaluation_params
        if config.evaluation_params is not None
        else solvers.EvaluationParams()
    )
    if resume:
        assert target_store is not None
        resume_state = _prepare_resume_state(
            target_store,
            algorithms=algorithms,
            run_config=config,
            evaluation_params=effective_evaluation_params,
        )
    else:
        resume_state = ResumeState(
            completed_keys=frozenset(),
            existing_record_count=0,
            repaired_truncated_tail=False,
        )

    planned_runs = [
        (instance, algorithm, plan, seed)
        for instance in instances
        for algorithm, plan in zip(algorithms, plans_by_index, strict=True)
        for seed in validated_seeds
    ]
    pending_runs = [
        (instance, algorithm, plan, seed)
        for instance, algorithm, plan, seed in planned_runs
        if (instance.name, algorithm.name, seed) not in resume_state.completed_keys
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
    for run_index, (instance, algorithm, plan, seed) in enumerate(pending_runs, start=1):
        _emit_progress(
            progress_callback,
            RunStartedEvent(
                run_index=run_index,
                total_pending=total_pending,
                instance_name=instance.name,
                algorithm_name=algorithm.name,
                base_seed=seed,
            ),
        )
        record = _execute_benchmark_run(
            instance,
            algorithm.name,
            plan,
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
    "DEFAULT_HYBRID_STAGE_1A_TIME_FRACTION",
    "DEFAULT_RESULTS_DIRECTORY",
    "STANDARD_ALGORITHM_NAMES",
    "AlgorithmConfig",
    "BenchmarkInstance",
    "BenchmarkRecord",
    "BenchmarkRunConfig",
    "BenchmarkSuiteEvent",
    "ResumeState",
    "RunCompletedEvent",
    "RunKey",
    "RunStartedEvent",
    "SuiteCompletedEvent",
    "SuitePreparedEvent",
    "SuiteProgressCallback",
    "build_standard_algorithms",
    "resolve_git_commit",
    "run_benchmark_run",
    "run_benchmark_suite",
    "select_standard_algorithms",
]
