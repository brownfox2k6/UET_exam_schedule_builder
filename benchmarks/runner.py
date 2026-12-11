"""Multi-seed Stage-1 and Stage-2 CETP benchmark execution engine and JSONL persistence."""

from __future__ import annotations

import copy
import json
import math
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, get_args

import solvers
from benchmarks.synthetic import SyntheticInstance
from benchmarks.uet_dataset import OfficialBaseline, UetDataset

DEFAULT_RESULTS_DIRECTORY = Path("results")
DEFAULT_HYBRID_STAGE_1A_TIME_FRACTION = 0.5
_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
_PENALTY_RELATIVE_TOLERANCE = 1e-9
_PENALTY_ABSOLUTE_TOLERANCE = 1e-9
_REQUIRED_RECORD_FIELDS = frozenset(
    {
        "git_commit",
        "timestamp",
        "instance_name",
        "dataset_metadata",
        "baseline",
        "algorithm",
        "evaluation_params",
        "room_params",
        "base_seed",
        "budget",
        "stage_1",
        "stage_2",
    }
)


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


def _require_mapping_field(
    payload: Mapping[str, Any],
    field_name: str,
    *,
    allow_none: bool = False,
) -> dict[str, Any] | None:
    value = payload[field_name]
    if value is None and allow_none:
        return None
    if not isinstance(value, Mapping):
        raise ValueError(f"{field_name} must be a JSON object, got {type(value).__name__}")
    return copy.deepcopy(dict(value))


def _require_string_field(
    payload: Mapping[str, Any],
    field_name: str,
    *,
    allow_none: bool = False,
) -> str | None:
    value = payload[field_name]
    if value is None and allow_none:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string, got {type(value).__name__}")
    return value


@dataclass(frozen=True, slots=True)
class BenchmarkRecord:
    """One persisted JSONL record for a completed (instance, algorithm, seed) run."""

    git_commit: str | None
    timestamp: str
    instance_name: str
    dataset_metadata: dict[str, Any]
    baseline: dict[str, Any] | None
    algorithm: dict[str, Any]
    evaluation_params: dict[str, Any]
    room_params: dict[str, Any] | None
    base_seed: int
    budget: dict[str, Any]
    stage_1: dict[str, Any]
    stage_2: dict[str, Any] | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize this benchmark record into a detached JSON-compatible dictionary."""
        return {
            "git_commit": self.git_commit,
            "timestamp": self.timestamp,
            "instance_name": self.instance_name,
            "dataset_metadata": copy.deepcopy(self.dataset_metadata),
            "baseline": copy.deepcopy(self.baseline),
            "algorithm": copy.deepcopy(self.algorithm),
            "evaluation_params": copy.deepcopy(self.evaluation_params),
            "room_params": copy.deepcopy(self.room_params),
            "base_seed": self.base_seed,
            "budget": copy.deepcopy(self.budget),
            "stage_1": copy.deepcopy(self.stage_1),
            "stage_2": copy.deepcopy(self.stage_2),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> BenchmarkRecord:
        """Reconstruct and validate a BenchmarkRecord from a parsed JSON dictionary."""
        missing_fields = sorted(_REQUIRED_RECORD_FIELDS - set(payload.keys()))
        if missing_fields:
            raise ValueError(f"BenchmarkRecord payload missing required fields: {missing_fields}")
        base_seed = _validate_seed(payload["base_seed"])
        git_commit = _require_string_field(payload, "git_commit", allow_none=True)
        timestamp = _require_string_field(payload, "timestamp")
        instance_name = _require_string_field(payload, "instance_name")
        dataset_metadata = _require_mapping_field(payload, "dataset_metadata")
        baseline = _require_mapping_field(payload, "baseline", allow_none=True)
        algorithm = _require_mapping_field(payload, "algorithm")
        evaluation_params = _require_mapping_field(payload, "evaluation_params")
        room_params = _require_mapping_field(payload, "room_params", allow_none=True)
        budget = _require_mapping_field(payload, "budget")
        stage_1 = _require_mapping_field(payload, "stage_1")
        stage_2 = _require_mapping_field(payload, "stage_2", allow_none=True)
        assert timestamp is not None
        assert instance_name is not None
        assert dataset_metadata is not None
        assert algorithm is not None
        assert evaluation_params is not None
        assert budget is not None
        assert stage_1 is not None
        return cls(
            git_commit=git_commit,
            timestamp=timestamp,
            instance_name=instance_name,
            dataset_metadata=dataset_metadata,
            baseline=baseline,
            algorithm=algorithm,
            evaluation_params=evaluation_params,
            room_params=room_params,
            base_seed=base_seed,
            budget=budget,
            stage_1=stage_1,
            stage_2=stage_2,
        )


def build_standard_algorithms(
    *,
    stage_1a_time_fraction: float = DEFAULT_HYBRID_STAGE_1A_TIME_FRACTION,
    time_budgeted: bool = True,
) -> tuple[AlgorithmConfig, ...]:
    """Return the standard pure and hybrid Stage-1 algorithm suite for thesis benchmarks."""
    _validate_time_fraction(stage_1a_time_fraction)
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


def append_benchmark_record(path: Path, record: BenchmarkRecord) -> None:
    """Append a single BenchmarkRecord as one strict JSON line to an append-only JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(record.to_dict(), allow_nan=False)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(serialized + "\n")
        handle.flush()


def load_benchmark_records(path: Path) -> list[BenchmarkRecord]:
    """Load all BenchmarkRecord entries from a JSONL file."""
    records: list[BenchmarkRecord] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON at {path}:{line_number}: {error}") from error
            if not isinstance(parsed, Mapping):
                raise ValueError(f"Expected JSON object at {path}:{line_number}")
            records.append(BenchmarkRecord.from_dict(parsed))
    return records


def _validate_seed(seed: Any) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"base_seed must be an integer, got {seed!r}")
    return seed


def _validate_time_fraction(fraction: Any) -> float:
    if (
        isinstance(fraction, bool)
        or not isinstance(fraction, (int, float))
        or not math.isfinite(fraction)
        or fraction <= 0.0
        or fraction >= 1.0
    ):
        raise ValueError(f"stage_1a_time_fraction must lie in (0.0, 1.0), got {fraction!r}")
    return float(fraction)


def _requires_time_limit(algorithm: AlgorithmConfig) -> bool:
    if (
        isinstance(algorithm.constructor, solvers.AntColonyOptimization)
        and algorithm.constructor.num_iterations is None
    ):
        return True
    improver = algorithm.improver
    if improver is None:
        return False
    if isinstance(improver, solvers.LocalSearch):
        return improver.max_improvements is None and improver.patience is None
    return improver.num_iterations is None


def _validate_algorithm_config(algorithm: AlgorithmConfig, run_config: BenchmarkRunConfig) -> None:
    if not isinstance(algorithm.name, str) or not algorithm.name.strip():
        raise ValueError("algorithm.name must be a non-empty string")
    if not isinstance(algorithm.constructor, get_args(solvers.SlotConstructorConfig)):
        raise ValueError(
            "algorithm.constructor must be DsaturConstruction or AntColonyOptimization, "
            f"got {type(algorithm.constructor).__name__}"
        )
    if algorithm.improver is not None and not isinstance(
        algorithm.improver, get_args(solvers.SlotImproverConfig)
    ):
        raise ValueError(
            "algorithm.improver must be a Stage-1b improver config or None, "
            f"got {type(algorithm.improver).__name__}"
        )
    if algorithm.stage_1a_time_fraction is not None:
        _validate_time_fraction(algorithm.stage_1a_time_fraction)
        if algorithm.improver is None:
            raise ValueError("stage_1a_time_fraction requires an improver config")
        if run_config.stage_1_time_limit is None:
            raise ValueError("stage_1a_time_fraction requires a finite stage_1_time_limit")
    if run_config.stage_1_time_limit is None and _requires_time_limit(algorithm):
        raise ValueError(
            f"Algorithm {algorithm.name!r} has unbounded iterations and requires a finite "
            "stage_1_time_limit"
        )
    if (
        run_config.enforce_single_thread
        and isinstance(algorithm.constructor, solvers.AntColonyOptimization)
        and algorithm.constructor.num_workers != 1
    ):
        raise ValueError(
            f"Algorithm {algorithm.name!r} has num_workers={algorithm.constructor.num_workers}, "
            "which violates enforce_single_thread=True; pass enforce_single_thread=False "
            "for parallel scaling experiments"
        )


def _validate_run_config(run_config: BenchmarkRunConfig) -> None:
    if run_config.stage_1_time_limit is not None:
        limit = run_config.stage_1_time_limit
        if (
            isinstance(limit, bool)
            or not isinstance(limit, (int, float))
            or not math.isfinite(limit)
            or limit <= 0.0
        ):
            raise ValueError(
                f"stage_1_time_limit must be a positive finite number or None, got {limit!r}"
            )
    if not isinstance(run_config.run_stage_2, bool):
        raise ValueError(f"run_stage_2 must be a boolean, got {run_config.run_stage_2!r}")
    if not isinstance(run_config.enforce_single_thread, bool):
        raise ValueError(
            f"enforce_single_thread must be a boolean, got {run_config.enforce_single_thread!r}"
        )
    if (
        run_config.enforce_single_thread
        and run_config.run_stage_2
        and run_config.room_params is not None
        and run_config.room_params.num_workers != 1
    ):
        raise ValueError(
            f"room_params.num_workers={run_config.room_params.num_workers} violates "
            "enforce_single_thread=True; pass enforce_single_thread=False "
            "for parallel scaling experiments"
        )


def _mark_stopped_early(result: solvers.SlotResult) -> solvers.SlotResult:
    if result.stopped_early:
        return result
    return solvers.SlotResult(
        schedule=result.schedule,
        penalty=result.penalty,
        elapsed_seconds=result.elapsed_seconds,
        iterations=result.iterations,
        stopped_early=True,
        history=result.history,
    )


def _merge_slot_results(
    primary: solvers.SlotResult,
    improved: solvers.SlotResult,
) -> solvers.SlotResult:
    base_elapsed = primary.elapsed_seconds
    merged_history = list(primary.history)
    last_penalty = merged_history[-1].penalty if merged_history else primary.penalty

    for point in improved.history:
        if not merged_history or point.penalty < last_penalty:
            merged_history.append(
                solvers.ProgressPoint(
                    elapsed_seconds=base_elapsed + point.elapsed_seconds,
                    penalty=point.penalty,
                )
            )
            last_penalty = point.penalty

    return solvers.SlotResult(
        schedule=improved.schedule,
        penalty=improved.penalty,
        elapsed_seconds=base_elapsed + improved.elapsed_seconds,
        iterations=primary.iterations + improved.iterations,
        stopped_early=primary.stopped_early or improved.stopped_early,
        history=merged_history,
    )


def _execute_split_hybrid(
    problem: solvers.ProblemData,
    constructor: solvers.SlotConstructorConfig,
    improver: solvers.SlotImproverConfig,
    evaluation_params: solvers.EvaluationParams,
    *,
    total_time_limit: float,
    stage_1a_time_fraction: float,
    room_params: solvers.RoomAssignmentParams | None,
    base_seed: int,
) -> tuple[solvers.SlotResult, solvers.RoomAssignment | None]:
    stage_1a_budget = solvers.SearchBudget(time_limit=total_time_limit * stage_1a_time_fraction)
    primary = solvers.construct_slots(
        problem,
        constructor,
        evaluation_params,
        budget=stage_1a_budget,
        base_seed=base_seed,
    )

    if primary.found:
        remaining_time = max(0.0, total_time_limit - primary.elapsed_seconds)
        if remaining_time <= 0.0:
            slot_result = _mark_stopped_early(primary)
        else:
            improved = solvers.improve_slots(
                problem,
                primary.schedule,
                improver,
                evaluation_params,
                budget=solvers.SearchBudget(time_limit=remaining_time),
                base_seed=base_seed,
            )
            slot_result = _merge_slot_results(primary, improved)
    else:
        slot_result = primary

    room_assignment = (
        solvers.assign_rooms(problem, slot_result.schedule, room_params, base_seed=base_seed)
        if room_params is not None and slot_result.found
        else None
    )
    return slot_result, room_assignment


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


def run_benchmark_run(
    instance: BenchmarkInstance,
    algorithm: AlgorithmConfig,
    *,
    base_seed: int = 42,
    run_config: BenchmarkRunConfig | None = None,
    output_path: Path | None = None,
    git_commit: str | None = None,
) -> BenchmarkRecord:
    """Execute one (instance, algorithm, seed) benchmark run, verify it, and optionally persist."""
    validated_seed = _validate_seed(base_seed)
    config = run_config if run_config is not None else BenchmarkRunConfig()
    _validate_run_config(config)
    _validate_algorithm_config(algorithm, config)

    constructor_snapshot = copy.copy(algorithm.constructor)
    improver_snapshot = copy.copy(algorithm.improver) if algorithm.improver is not None else None
    evaluation_snapshot = (
        copy.copy(config.evaluation_params)
        if config.evaluation_params is not None
        else solvers.EvaluationParams()
    )
    room_snapshot = (
        (
            copy.copy(config.room_params)
            if config.room_params is not None
            else solvers.RoomAssignmentParams()
        )
        if config.run_stage_2
        else None
    )

    if (
        algorithm.stage_1a_time_fraction is not None
        and improver_snapshot is not None
        and config.stage_1_time_limit is not None
    ):
        slot_result, room_assignment = _execute_split_hybrid(
            instance.problem,
            constructor_snapshot,
            improver_snapshot,
            evaluation_snapshot,
            total_time_limit=config.stage_1_time_limit,
            stage_1a_time_fraction=algorithm.stage_1a_time_fraction,
            room_params=room_snapshot,
            base_seed=validated_seed,
        )
    else:
        slot_budget = solvers.SearchBudget(time_limit=config.stage_1_time_limit)
        if config.run_stage_2:
            timetable = solvers.solve_timetable(
                instance.problem,
                constructor_snapshot,
                evaluation_snapshot,
                improver=improver_snapshot,
                room_params=room_snapshot,
                budget=slot_budget,
                base_seed=validated_seed,
            )
            slot_result = timetable.slots
            room_assignment = timetable.rooms
        else:
            slot_result = solvers.solve_slots(
                instance.problem,
                constructor_snapshot,
                evaluation_snapshot,
                improver=improver_snapshot,
                budget=slot_budget,
                base_seed=validated_seed,
            )
            room_assignment = None

    _verify_feasible_stage_1(
        instance.problem,
        slot_result,
        evaluation_snapshot,
        algorithm_name=algorithm.name,
        instance_name=instance.name,
        base_seed=validated_seed,
    )

    resolved_commit = git_commit if git_commit is not None else resolve_git_commit()
    record = BenchmarkRecord(
        git_commit=resolved_commit,
        timestamp=datetime.now(UTC).isoformat(),
        instance_name=instance.name,
        dataset_metadata=copy.deepcopy(dict(instance.dataset_metadata)),
        baseline=instance.baseline.to_dict() if instance.baseline is not None else None,
        algorithm=_serialize_algorithm(
            algorithm.name,
            constructor_snapshot,
            improver_snapshot,
            algorithm.stage_1a_time_fraction,
        ),
        evaluation_params=evaluation_snapshot.to_dict(),
        room_params=room_snapshot.to_dict() if room_snapshot is not None else None,
        base_seed=validated_seed,
        budget={
            "stage_1_time_limit": config.stage_1_time_limit,
            "stage_1a_time_fraction": algorithm.stage_1a_time_fraction,
            "run_stage_2": config.run_stage_2,
            "enforce_single_thread": config.enforce_single_thread,
        },
        stage_1=slot_result.to_dict(),
        stage_2=room_assignment.to_dict() if room_assignment is not None else None,
    )

    if output_path is not None:
        append_benchmark_record(output_path, record)

    return record


def run_benchmark_suite(
    instances: Sequence[BenchmarkInstance],
    algorithms: Sequence[AlgorithmConfig],
    seeds: Sequence[int],
    *,
    run_config: BenchmarkRunConfig | None = None,
    output_path: Path | None = None,
) -> list[BenchmarkRecord]:
    """Run all (instance, algorithm, seed) combinations and persist each record as it finishes."""
    if not instances:
        raise ValueError("instances must not be empty")
    if not algorithms:
        raise ValueError("algorithms must not be empty")
    if not seeds:
        raise ValueError("seeds must not be empty")

    config = run_config if run_config is not None else BenchmarkRunConfig()
    _validate_run_config(config)
    validated_seeds = [_validate_seed(seed) for seed in seeds]
    for algorithm in algorithms:
        _validate_algorithm_config(algorithm, config)

    commit_sha = resolve_git_commit()
    records: list[BenchmarkRecord] = []
    for instance in instances:
        for algorithm in algorithms:
            for seed in validated_seeds:
                record = run_benchmark_run(
                    instance,
                    algorithm,
                    base_seed=seed,
                    run_config=config,
                    output_path=output_path,
                    git_commit=commit_sha,
                )
                records.append(record)
    return records
