"""Tests for the Stage-1 & Stage-2 multi-seed benchmark execution engine and JSONL store."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, cast

import pytest

import solvers
from benchmarks.catalog import (
    KEMPE_ABLATION_ALGORITHM_NAMES,
    KEMPE_ABLATION_NO_KEMPE_WEIGHTS,
    KEMPE_ABLATION_WITH_KEMPE_WEIGHTS,
    STANDARD_ALGORITHM_NAMES,
    AlgorithmConfig,
    build_kempe_ablation_algorithms,
    build_standard_algorithms,
    select_kempe_ablation_algorithms,
    select_standard_algorithms,
)
from benchmarks.runner import (
    BenchmarkInstance,
    BenchmarkRunConfig,
    BenchmarkSuiteEvent,
    RunCompletedEvent,
    RunStartedEvent,
    SuiteCompletedEvent,
    SuitePreparedEvent,
    run_benchmark_run,
    run_benchmark_suite,
)
from benchmarks.store import DEFAULT_RESULTS_DIRECTORY, BenchmarkStore
from benchmarks.synthetic import SyntheticGeneratorConfig, generate_synthetic_instance
from benchmarks.toronto_dataset import load_toronto_dataset, toronto_evaluation_params
from benchmarks.uet_dataset import evaluate_official_baseline, load_uet_dataset
from solvers import pipeline


def _make_small_fixture_bundle(seed: int = 7) -> tuple[BenchmarkInstance, list[int]]:
    config = SyntheticGeneratorConfig(
        num_exams=8,
        num_slots=4,
        num_campuses=2,
        conflict_density=0.25,
        restricted_pool_ratio=0.50,
        capacity_tightness=0.75,
        multi_section_ratio=0.25,
        min_section_students=10,
        max_section_students=25,
        tier="fixture",
    )
    synthetic = generate_synthetic_instance(config, seed=seed)
    return (
        BenchmarkInstance.from_synthetic_instance(synthetic, name="fixture_small"),
        list(synthetic.planted_schedule),
    )


def test_results_directory_is_gitignored():
    gitignore_path = Path(__file__).resolve().parents[2] / ".gitignore"
    entries = {line.strip() for line in gitignore_path.read_text(encoding="utf-8").splitlines()}
    assert f"{DEFAULT_RESULTS_DIRECTORY.name}/" in entries


def test_build_standard_algorithms_covers_pure_and_hybrid_suite():
    algorithms = build_standard_algorithms(stage_1a_time_fraction=0.4, time_budgeted=True)
    names = [algorithm.name for algorithm in algorithms]

    assert tuple(names) == STANDARD_ALGORITHM_NAMES
    assert names == [
        "DSATUR",
        "DSATUR+LS",
        "DSATUR+TS",
        "DSATUR+SA",
        "DSATUR+LAHC",
        "DSATUR+GD",
        "ACO",
        "ACO+LS",
        "ACO+TS",
        "ACO+SA",
        "ACO+LAHC",
        "ACO+GD",
        "ACO-LS-Memetic",
    ]
    for algorithm in algorithms:
        if isinstance(algorithm.constructor, solvers.AntColonyOptimization):
            assert algorithm.constructor.num_workers == 1
            if algorithm.constructor.intensifier is not None:
                assert algorithm.name == "ACO-LS-Memetic"
                assert algorithm.improver is None
                assert isinstance(algorithm.constructor.intensifier, solvers.LocalSearch)
                assert (
                    algorithm.constructor.intensifier.weight_1_move,
                    algorithm.constructor.intensifier.weight_2_swap,
                    algorithm.constructor.intensifier.weight_kempe,
                ) == pytest.approx(KEMPE_ABLATION_WITH_KEMPE_WEIGHTS)
        if algorithm.improver is not None:
            assert (
                algorithm.improver.weight_1_move,
                algorithm.improver.weight_2_swap,
                algorithm.improver.weight_kempe,
            ) == pytest.approx(KEMPE_ABLATION_WITH_KEMPE_WEIGHTS)
        if isinstance(algorithm.improver, solvers.SimulatedAnnealing):
            assert algorithm.improver.cooling_rate is None
        if algorithm.name.startswith("ACO+"):
            assert algorithm.stage_1a_time_fraction == pytest.approx(0.4)
            assert algorithm.improver is not None
        else:
            assert algorithm.stage_1a_time_fraction is None


def test_standard_suite_runs_end_to_end_with_monotone_history(tmp_path: Path):
    instance, _planted = _make_small_fixture_bundle(seed=13)
    output_path = tmp_path / "standard_suite.jsonl"
    algorithms = build_standard_algorithms(stage_1a_time_fraction=0.5, time_budgeted=True)

    records = run_benchmark_suite(
        [instance],
        algorithms,
        [42],
        run_config=BenchmarkRunConfig(stage_1_time_limit=0.05, run_stage_2=False),
        output_path=output_path,
    )

    assert len(records) == len(algorithms)
    for record in records:
        assert record.stage_1["is_found"] is True
        history_penalties = [point["penalty"] for point in record.stage_1["history"]]
        assert all(left >= right for left, right in zip(history_penalties, history_penalties[1:]))
    assert BenchmarkStore(output_path).load() == records


def test_stage_1_only_and_two_stage_execution_with_jsonl_round_trip(tmp_path: Path):
    instance, _planted = _make_small_fixture_bundle()
    output_path = tmp_path / "nested" / "runs.jsonl"

    stage_1_only = AlgorithmConfig(
        name="DSATUR+TS",
        constructor=solvers.DsaturConstruction(),
        improver=solvers.TabuSearch(num_iterations=25),
    )
    hybrid_aco = AlgorithmConfig(
        name="ACO+SA",
        constructor=solvers.AntColonyOptimization(num_iterations=3, num_ants=4, num_workers=1),
        improver=solvers.SimulatedAnnealing(num_iterations=25),
        stage_1a_time_fraction=0.5,
    )

    stage_1_records = run_benchmark_suite(
        [instance],
        [stage_1_only],
        [11, 22],
        run_config=BenchmarkRunConfig(stage_1_time_limit=2.0, run_stage_2=False),
        output_path=output_path,
    )
    two_stage_records = run_benchmark_suite(
        [instance],
        [hybrid_aco],
        [11],
        run_config=BenchmarkRunConfig(
            stage_1_time_limit=2.0,
            run_stage_2=True,
            room_params=solvers.RoomAssignmentParams(slot_time_limit=2.0, num_workers=1),
        ),
        output_path=output_path,
    )

    assert len(stage_1_records) == 2
    assert len(two_stage_records) == 1

    for record in stage_1_records:
        assert record.stage_1["is_found"] is True
        assert record.stage_2 is None
        assert record.room_params is None
        assert record.budget["run_stage_2"] is False
        assert record.budget["enforce_single_thread"] is True
        assert record.dataset_metadata == dict(instance.dataset_metadata)
        assert record.baseline is None

    two_stage_record = two_stage_records[0]
    assert two_stage_record.stage_1["is_found"] is True
    assert two_stage_record.stage_2 is not None
    assert two_stage_record.stage_2["is_found"] is True
    assert two_stage_record.stage_2["non_empty_slot_count"] > 0
    assert (
        two_stage_record.stage_2["optimal_slot_count"]
        + two_stage_record.stage_2["suboptimal_slot_count"]
        == two_stage_record.stage_2["non_empty_slot_count"]
    )
    assert two_stage_record.stage_2["max_slot_elapsed_seconds"] >= 0.0
    assert two_stage_record.stage_2["total_objective_gap"] >= 0.0
    assert two_stage_record.stage_2["max_slot_relative_gap"] >= 0.0
    assert two_stage_record.room_params is not None
    assert two_stage_record.room_params["num_workers"] == 1
    assert two_stage_record.algorithm["stage_1a_time_fraction"] == pytest.approx(0.5)

    # Append-only JSONL should contain all 3 records and round-trip cleanly.
    loaded = BenchmarkStore(output_path).load()
    assert loaded == [*stage_1_records, *two_stage_records]

    # Mutating to_dict() must not mutate the frozen record.
    detached = two_stage_record.to_dict()
    detached["stage_1"]["is_found"] = False
    assert two_stage_record.stage_1["is_found"] is True


def test_uet_instance_persists_dataset_metadata_and_baseline(tmp_path: Path):
    dataset = load_uet_dataset("UET_242_1")
    baseline = evaluate_official_baseline(dataset)
    instance = BenchmarkInstance.from_uet_dataset(dataset, baseline=baseline)
    output_path = tmp_path / "uet_run.jsonl"

    record = run_benchmark_run(
        instance,
        AlgorithmConfig(name="DSATUR", constructor=solvers.DsaturConstruction()),
        base_seed=42,
        run_config=BenchmarkRunConfig(stage_1_time_limit=2.0, run_stage_2=False),
        output_path=output_path,
    )

    assert record.instance_name == "UET_242_1"
    assert record.dataset_metadata == dataset.metadata.to_dict()
    assert record.baseline == baseline.to_dict()
    assert BenchmarkStore(output_path).load() == [record]


def test_repeated_runs_with_same_seed_are_deterministic():
    instance, _planted = _make_small_fixture_bundle(seed=19)
    algorithm = AlgorithmConfig(
        name="DSATUR+LS",
        constructor=solvers.DsaturConstruction(),
        improver=solvers.LocalSearch(max_improvements=5, patience=20),
    )
    run_config = BenchmarkRunConfig(stage_1_time_limit=5.0, run_stage_2=True)

    first = run_benchmark_run(instance, algorithm, base_seed=99, run_config=run_config)
    second = run_benchmark_run(instance, algorithm, base_seed=99, run_config=run_config)

    assert first.stage_1["schedule"] == second.stage_1["schedule"]
    assert first.stage_1["penalty"] == pytest.approx(second.stage_1["penalty"])
    assert first.stage_1["iterations"] == second.stage_1["iterations"]
    assert first.stage_2 is not None
    assert second.stage_2 is not None
    assert first.stage_2["room_count"] == second.stage_2["room_count"]
    assert first.stage_2["extra_campuses"] == second.stage_2["extra_campuses"]
    assert first.stage_2["unused_capacity"] == second.stage_2["unused_capacity"]


def test_hybrid_stage_1a_time_fraction_forwards_through_solve_slots_seam(
    monkeypatch: pytest.MonkeyPatch,
):
    instance, planted = _make_small_fixture_bundle(seed=5)
    planted_penalty = solvers.evaluate_schedule(instance.problem, planted)
    captured: dict[str, Any] = {}

    def fake_construct_slots(
        problem: solvers.ProblemData,
        constructor: Any,
        evaluation_params: solvers.EvaluationParams,
        *,
        budget: solvers.SearchBudget,
        base_seed: int = 42,
        callback: Any = None,
    ) -> solvers.SlotResult:
        del problem, constructor, evaluation_params, callback
        captured["stage_1a_time_limit"] = budget.time_limit
        captured["stage_1a_seed"] = base_seed
        return solvers.SlotResult(
            schedule=planted,
            penalty=planted_penalty,
            elapsed_seconds=1.5,
            iterations=10,
            is_stopped_early=False,
            history=[solvers.ProgressPoint(elapsed_seconds=1.0, penalty=planted_penalty)],
        )

    def fake_improve_slots(
        problem: solvers.ProblemData,
        schedule: list[int],
        improver: Any,
        evaluation_params: solvers.EvaluationParams,
        *,
        budget: solvers.SearchBudget,
        base_seed: int = 42,
        callback: Any = None,
    ) -> solvers.SlotResult:
        del problem, improver, evaluation_params, callback
        captured["stage_1b_time_limit"] = budget.time_limit
        captured["stage_1b_seed"] = base_seed
        return solvers.SlotResult(
            schedule=schedule,
            penalty=planted_penalty,
            elapsed_seconds=0.5,
            iterations=20,
            is_stopped_early=False,
            history=[],
        )

    monkeypatch.setattr(pipeline, "construct_slots", fake_construct_slots)
    monkeypatch.setattr(pipeline, "improve_slots", fake_improve_slots)

    algorithm = AlgorithmConfig(
        name="ACO+TS",
        constructor=solvers.AntColonyOptimization(num_iterations=10, num_workers=1),
        improver=solvers.TabuSearch(num_iterations=20),
        stage_1a_time_fraction=0.4,
    )
    record = run_benchmark_run(
        instance,
        algorithm,
        base_seed=7,
        run_config=BenchmarkRunConfig(stage_1_time_limit=10.0, run_stage_2=False),
    )

    assert captured["stage_1a_time_limit"] == pytest.approx(4.0)
    assert captured["stage_1b_time_limit"] == pytest.approx(8.5)
    assert captured["stage_1a_seed"] == 7
    assert captured["stage_1b_seed"] == 7
    assert record.stage_1["elapsed_seconds"] == pytest.approx(2.0)
    assert record.stage_1["iterations"] == 30


def test_infeasible_stage_1_records_stage_2_none_and_persists_strict_json(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    instance, _planted = _make_small_fixture_bundle()
    output_path = tmp_path / "infeasible.jsonl"

    def fake_infeasible_construct(*args: Any, **kwargs: Any) -> solvers.SlotResult:
        return solvers.SlotResult()

    monkeypatch.setattr(pipeline, "construct_slots", fake_infeasible_construct)

    record = run_benchmark_run(
        instance,
        AlgorithmConfig(name="DSATUR", constructor=solvers.DsaturConstruction()),
        base_seed=1,
        run_config=BenchmarkRunConfig(stage_1_time_limit=1.0, run_stage_2=True),
        output_path=output_path,
    )

    assert record.stage_1["is_found"] is False
    assert record.stage_1["penalty"] is None
    assert record.stage_2 is None
    assert BenchmarkStore(output_path).load() == [record]


def test_invalid_schedule_and_penalty_mismatch_abort_without_writing_jsonl(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    instance, planted = _make_small_fixture_bundle(seed=5)
    invalid_path = tmp_path / "invalid.jsonl"
    mismatch_path = tmp_path / "mismatch.jsonl"

    def fake_invalid_schedule(*args: Any, **kwargs: Any) -> solvers.SlotResult:
        return solvers.SlotResult(
            schedule=[0] * instance.problem.exams.count,
            penalty=0.0,
            elapsed_seconds=0.1,
            iterations=1,
            is_stopped_early=False,
            history=[],
        )

    monkeypatch.setattr(pipeline, "construct_slots", fake_invalid_schedule)
    with pytest.raises(ValueError, match=r"(?i)conflict|exceeds|capacity|room|slot"):
        run_benchmark_run(
            instance,
            AlgorithmConfig(name="DSATUR", constructor=solvers.DsaturConstruction()),
            base_seed=1,
            run_config=BenchmarkRunConfig(stage_1_time_limit=1.0, run_stage_2=False),
            output_path=invalid_path,
        )
    assert not invalid_path.exists()

    def fake_penalty_mismatch(*args: Any, **kwargs: Any) -> solvers.SlotResult:
        return solvers.SlotResult(
            schedule=planted,
            penalty=999999.0,
            elapsed_seconds=0.1,
            iterations=1,
            is_stopped_early=False,
            history=[],
        )

    monkeypatch.setattr(pipeline, "construct_slots", fake_penalty_mismatch)
    with pytest.raises(RuntimeError, match="Stage-1 penalty mismatch"):
        run_benchmark_run(
            instance,
            AlgorithmConfig(name="DSATUR", constructor=solvers.DsaturConstruction()),
            base_seed=1,
            run_config=BenchmarkRunConfig(stage_1_time_limit=1.0, run_stage_2=False),
            output_path=mismatch_path,
        )
    assert not mismatch_path.exists()

    # High-load-enabled run passes Stage-1 feasibility + penalty verification cleanly.
    high_load_evaluation = solvers.EvaluationParams(
        high_load_penalty_weight=100.0,
        high_load_threshold=0.5,
    )
    monkeypatch.undo()
    high_load_record = run_benchmark_run(
        instance,
        AlgorithmConfig(name="DSATUR", constructor=solvers.DsaturConstruction()),
        base_seed=2,
        run_config=BenchmarkRunConfig(
            stage_1_time_limit=1.0,
            run_stage_2=False,
            evaluation_params=high_load_evaluation,
        ),
    )
    assert high_load_record.stage_1["is_found"] is True
    assert high_load_record.stage_1["penalty"] == pytest.approx(
        solvers.evaluate_schedule(
            instance.problem,
            high_load_record.stage_1["schedule"],
            high_load_evaluation,
        )
    )


def test_single_thread_policy_and_parameter_validation(tmp_path: Path):
    instance, _planted = _make_small_fixture_bundle()

    parallel_aco = AlgorithmConfig(
        name="ACO_4W",
        constructor=solvers.AntColonyOptimization(num_iterations=2, num_ants=4, num_workers=4),
    )
    with pytest.raises(ValueError, match="enforce_single_thread=True"):
        run_benchmark_run(
            instance,
            parallel_aco,
            run_config=BenchmarkRunConfig(stage_1_time_limit=1.0, run_stage_2=False),
        )

    # Explicit parallel scaling override is permitted.
    parallel_record = run_benchmark_run(
        instance,
        parallel_aco,
        run_config=BenchmarkRunConfig(
            stage_1_time_limit=1.0,
            run_stage_2=False,
            enforce_single_thread=False,
        ),
    )
    assert parallel_record.budget["enforce_single_thread"] is False

    with pytest.raises(ValueError, match="room_params.num_workers"):
        run_benchmark_run(
            instance,
            AlgorithmConfig(name="DSATUR", constructor=solvers.DsaturConstruction()),
            run_config=BenchmarkRunConfig(
                stage_1_time_limit=1.0,
                run_stage_2=True,
                room_params=solvers.RoomAssignmentParams(num_workers=2),
            ),
        )

    with pytest.raises(ValueError, match="stage_1_time_limit"):
        run_benchmark_run(
            instance,
            AlgorithmConfig(name="DSATUR", constructor=solvers.DsaturConstruction()),
            run_config=BenchmarkRunConfig(stage_1_time_limit=0.0, run_stage_2=False),
        )

    with pytest.raises(ValueError, match="algorithm.constructor"):
        run_benchmark_run(
            instance,
            AlgorithmConfig(name="MISSING_CONSTRUCTOR", constructor=cast(Any, None)),
            run_config=BenchmarkRunConfig(stage_1_time_limit=1.0, run_stage_2=False),
        )

    with pytest.raises(ValueError, match="algorithm.constructor"):
        run_benchmark_suite(
            [instance],
            [AlgorithmConfig(name="MISSING_CONSTRUCTOR", constructor=cast(Any, None))],
            [1],
            run_config=BenchmarkRunConfig(stage_1_time_limit=1.0, run_stage_2=False),
        )

    with pytest.raises(ValueError, match="SearchBudget.time_limit"):
        run_benchmark_run(
            instance,
            AlgorithmConfig(
                name="DSATUR+TS_UNBOUNDED",
                constructor=solvers.DsaturConstruction(),
                improver=solvers.TabuSearch(num_iterations=None),
            ),
            run_config=BenchmarkRunConfig(stage_1_time_limit=None, run_stage_2=False),
        )

    with pytest.raises(ValueError, match="DSATUR.max_retries=None"):
        run_benchmark_run(
            instance,
            AlgorithmConfig(
                name="DSATUR_UNBOUNDED",
                constructor=solvers.DsaturConstruction(max_retries=None),
            ),
            run_config=BenchmarkRunConfig(stage_1_time_limit=None, run_stage_2=False),
        )

    with pytest.raises(ValueError, match="LS.patience=None"):
        run_benchmark_run(
            instance,
            AlgorithmConfig(
                name="DSATUR+LS_UNBOUNDED_PATIENCE",
                constructor=solvers.DsaturConstruction(),
                improver=solvers.LocalSearch(max_improvements=10, patience=None),
            ),
            run_config=BenchmarkRunConfig(stage_1_time_limit=None, run_stage_2=False),
        )

    # LocalSearch with max_improvements=0 never searches, so patience=None is permitted.
    zero_improvement_record = run_benchmark_run(
        instance,
        AlgorithmConfig(
            name="DSATUR+LS_ZERO",
            constructor=solvers.DsaturConstruction(),
            improver=solvers.LocalSearch(max_improvements=0, patience=None),
        ),
        run_config=BenchmarkRunConfig(stage_1_time_limit=None, run_stage_2=False),
    )
    assert zero_improvement_record.stage_1["is_found"] is True

    with pytest.raises(ValueError, match="stage_1a_time_fraction requires a finite"):
        run_benchmark_run(
            instance,
            AlgorithmConfig(
                name="ACO+TS_NO_LIMIT",
                constructor=solvers.AntColonyOptimization(num_iterations=5, num_workers=1),
                improver=solvers.TabuSearch(num_iterations=5),
                stage_1a_time_fraction=0.5,
            ),
            run_config=BenchmarkRunConfig(stage_1_time_limit=None, run_stage_2=False),
        )

    with pytest.raises(ValueError, match="stage_1a_time_fraction"):
        run_benchmark_run(
            instance,
            AlgorithmConfig(
                name="ACO_BAD_SPLIT",
                constructor=solvers.AntColonyOptimization(num_iterations=2, num_workers=1),
                stage_1a_time_fraction=0.5,
            ),
            run_config=BenchmarkRunConfig(stage_1_time_limit=1.0, run_stage_2=False),
        )

    with pytest.raises(ValueError, match="base_seed"):
        run_benchmark_run(
            instance,
            AlgorithmConfig(name="DSATUR", constructor=solvers.DsaturConstruction()),
            base_seed=True,
            run_config=BenchmarkRunConfig(stage_1_time_limit=1.0, run_stage_2=False),
        )

    with pytest.raises(ValueError, match="instances must not be empty"):
        run_benchmark_suite(
            [],
            [AlgorithmConfig(name="DSATUR", constructor=solvers.DsaturConstruction())],
            [1],
        )

    bad_jsonl = tmp_path / "bad.jsonl"
    bad_jsonl.write_text(json.dumps({"instance_name": "incomplete"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required fields"):
        BenchmarkStore(bad_jsonl).load()

    # Direct BenchmarkStore instance can be passed to run_benchmark_run and rejects ambiguity.
    direct_store = BenchmarkStore(tmp_path / "direct_store.jsonl")
    direct_record = run_benchmark_run(
        instance,
        AlgorithmConfig(name="DSATUR", constructor=solvers.DsaturConstruction()),
        base_seed=9,
        run_config=BenchmarkRunConfig(stage_1_time_limit=1.0, run_stage_2=False),
        store=direct_store,
    )
    assert direct_store.load() == [direct_record]

    with pytest.raises(ValueError, match="either output_path or store"):
        run_benchmark_run(
            instance,
            AlgorithmConfig(name="DSATUR", constructor=solvers.DsaturConstruction()),
            base_seed=10,
            run_config=BenchmarkRunConfig(stage_1_time_limit=1.0, run_stage_2=False),
            output_path=tmp_path / "ambiguous.jsonl",
            store=direct_store,
        )


def test_run_benchmark_suite_emits_progress_events_on_fresh_run(tmp_path: Path):
    instance, _planted = _make_small_fixture_bundle(seed=21)
    output_path = tmp_path / "fresh_events.jsonl"
    algorithms = [
        AlgorithmConfig(name="DSATUR", constructor=solvers.DsaturConstruction()),
        AlgorithmConfig(
            name="DSATUR+LS",
            constructor=solvers.DsaturConstruction(),
            improver=solvers.LocalSearch(max_improvements=3, patience=10),
        ),
    ]
    events: list[BenchmarkSuiteEvent] = []

    records = run_benchmark_suite(
        [instance],
        algorithms,
        [10, 20],
        run_config=BenchmarkRunConfig(stage_1_time_limit=1.0, run_stage_2=False),
        output_path=output_path,
        progress_callback=events.append,
    )

    assert len(records) == 4
    assert isinstance(events[0], SuitePreparedEvent)
    assert events[0].total_planned == 4
    assert events[0].total_pending == 4
    assert events[0].skipped_count == 0
    assert events[0].resume_state.existing_record_count == 0
    assert events[0].resume_state.repaired_truncated_tail is False

    middle_events = events[1:-1]
    assert len(middle_events) == 8
    for index, record in enumerate(records):
        started = middle_events[2 * index]
        completed = middle_events[2 * index + 1]
        assert isinstance(started, RunStartedEvent)
        assert isinstance(completed, RunCompletedEvent)
        assert started.run_index == index + 1
        assert started.total_pending == 4
        assert started.instance_name == record.instance_name
        assert started.algorithm_name == record.algorithm["name"]
        assert started.base_seed == record.base_seed
        assert completed.run_index == index + 1
        assert completed.total_pending == 4
        assert completed.record == record

    assert isinstance(events[-1], SuiteCompletedEvent)
    assert events[-1].completed_count == 4
    assert events[-1].total_planned == 4
    assert events[-1].skipped_count == 0
    assert events[-1].elapsed_seconds >= 0.0


def test_run_benchmark_suite_resume_skips_completed_and_handles_no_op(tmp_path: Path):
    instance, _planted = _make_small_fixture_bundle(seed=23)
    output_path = tmp_path / "resume_suite.jsonl"
    dsatur = AlgorithmConfig(name="DSATUR", constructor=solvers.DsaturConstruction())
    hybrid = AlgorithmConfig(
        name="ACO+TS",
        constructor=solvers.AntColonyOptimization(num_iterations=3, num_ants=4, num_workers=1),
        improver=solvers.TabuSearch(num_iterations=10),
        stage_1a_time_fraction=0.5,
    )
    run_config = BenchmarkRunConfig(stage_1_time_limit=1.0, run_stage_2=False)

    initial_records = run_benchmark_suite(
        [instance],
        [dsatur],
        [1],
        run_config=run_config,
        output_path=output_path,
    )
    assert len(initial_records) == 1

    resumed_events: list[BenchmarkSuiteEvent] = []
    resumed_records = run_benchmark_suite(
        [instance],
        [dsatur, hybrid],
        [1, 2],
        run_config=run_config,
        output_path=output_path,
        resume=True,
        progress_callback=resumed_events.append,
    )

    assert len(resumed_records) == 3
    assert isinstance(resumed_events[0], SuitePreparedEvent)
    assert resumed_events[0].total_planned == 4
    assert resumed_events[0].total_pending == 3
    assert resumed_events[0].skipped_count == 1
    assert resumed_events[0].resume_state.existing_record_count == 1
    assert resumed_events[0].resume_state.repaired_truncated_tail is False
    assert isinstance(resumed_events[-1], SuiteCompletedEvent)
    assert resumed_events[-1].completed_count == 3
    assert resumed_events[-1].skipped_count == 1

    all_records = BenchmarkStore(output_path).load()
    assert len(all_records) == 4
    assert all_records[0] == initial_records[0]
    actual_keys = {
        (record.instance_name, record.algorithm["name"], record.base_seed) for record in all_records
    }
    assert actual_keys == {
        ("fixture_small", "DSATUR", 1),
        ("fixture_small", "DSATUR", 2),
        ("fixture_small", "ACO+TS", 1),
        ("fixture_small", "ACO+TS", 2),
    }

    no_op_events: list[BenchmarkSuiteEvent] = []
    no_op_records = run_benchmark_suite(
        [instance],
        [dsatur, hybrid],
        [1, 2],
        run_config=run_config,
        output_path=output_path,
        resume=True,
        progress_callback=no_op_events.append,
    )
    assert no_op_records == []
    assert len(no_op_events) == 2
    assert isinstance(no_op_events[0], SuitePreparedEvent)
    assert no_op_events[0].total_pending == 0
    assert no_op_events[0].skipped_count == 4
    assert isinstance(no_op_events[1], SuiteCompletedEvent)
    assert no_op_events[1].completed_count == 0
    assert no_op_events[1].elapsed_seconds == 0.0


def test_run_benchmark_suite_resume_repairs_crash_tail(tmp_path: Path):
    instance, _planted = _make_small_fixture_bundle(seed=29)
    output_path = tmp_path / "crash_tail.jsonl"
    algorithms = [
        AlgorithmConfig(name="DSATUR", constructor=solvers.DsaturConstruction()),
        AlgorithmConfig(
            name="DSATUR+LS",
            constructor=solvers.DsaturConstruction(),
            improver=solvers.LocalSearch(max_improvements=3, patience=10),
        ),
    ]
    run_config = BenchmarkRunConfig(stage_1_time_limit=1.0, run_stage_2=False)

    initial_records = run_benchmark_suite(
        [instance],
        [algorithms[0]],
        [1],
        run_config=run_config,
        output_path=output_path,
    )
    with output_path.open("a", encoding="utf-8") as handle:
        handle.write('{"instance_name": "fixture_small", "partial": ')

    events: list[BenchmarkSuiteEvent] = []
    resumed_records = run_benchmark_suite(
        [instance],
        algorithms,
        [1, 2],
        run_config=run_config,
        output_path=output_path,
        resume=True,
        progress_callback=events.append,
    )

    assert len(resumed_records) == 3
    assert isinstance(events[0], SuitePreparedEvent)
    assert events[0].resume_state.repaired_truncated_tail is True
    assert events[0].resume_state.existing_record_count == 1
    assert events[0].skipped_count == 1
    assert BenchmarkStore(output_path).load() == [*initial_records, *resumed_records]


def test_run_benchmark_suite_resume_rejects_two_way_config_mismatches(tmp_path: Path):
    instance, _planted = _make_small_fixture_bundle(seed=31)
    dsatur = AlgorithmConfig(name="DSATUR", constructor=solvers.DsaturConstruction())
    hybrid_half = AlgorithmConfig(
        name="ACO+TS",
        constructor=solvers.AntColonyOptimization(num_iterations=3, num_ants=4, num_workers=1),
        improver=solvers.TabuSearch(num_iterations=10),
        stage_1a_time_fraction=0.5,
    )
    hybrid_unsplit = AlgorithmConfig(
        name="ACO+TS",
        constructor=solvers.AntColonyOptimization(num_iterations=3, num_ants=4, num_workers=1),
        improver=solvers.TabuSearch(num_iterations=10),
        stage_1a_time_fraction=None,
    )
    hybrid_other_split = AlgorithmConfig(
        name="ACO+TS",
        constructor=solvers.AntColonyOptimization(num_iterations=3, num_ants=4, num_workers=1),
        improver=solvers.TabuSearch(num_iterations=10),
        stage_1a_time_fraction=0.35,
    )

    # 1. stage_1_time_limit & run_stage_2 two-way rejection
    stage1_only_path = tmp_path / "stage1_only.jsonl"
    run_benchmark_suite(
        [instance],
        [dsatur],
        [1],
        run_config=BenchmarkRunConfig(stage_1_time_limit=1.0, run_stage_2=False),
        output_path=stage1_only_path,
    )
    with pytest.raises(ValueError, match="stage_1_time_limit"):
        run_benchmark_suite(
            [instance],
            [dsatur],
            [1, 2],
            run_config=BenchmarkRunConfig(stage_1_time_limit=2.0, run_stage_2=False),
            output_path=stage1_only_path,
            resume=True,
        )
    with pytest.raises(ValueError, match="run_stage_2"):
        run_benchmark_suite(
            [instance],
            [dsatur],
            [1, 2],
            run_config=BenchmarkRunConfig(stage_1_time_limit=1.0, run_stage_2=True),
            output_path=stage1_only_path,
            resume=True,
        )

    longer_limit_path = tmp_path / "longer_limit.jsonl"
    run_benchmark_suite(
        [instance],
        [dsatur],
        [1],
        run_config=BenchmarkRunConfig(stage_1_time_limit=2.0, run_stage_2=False),
        output_path=longer_limit_path,
    )
    with pytest.raises(ValueError, match="stage_1_time_limit"):
        run_benchmark_suite(
            [instance],
            [dsatur],
            [1, 2],
            run_config=BenchmarkRunConfig(stage_1_time_limit=1.0, run_stage_2=False),
            output_path=longer_limit_path,
            resume=True,
        )

    stage2_path = tmp_path / "stage2.jsonl"
    run_benchmark_suite(
        [instance],
        [dsatur],
        [1],
        run_config=BenchmarkRunConfig(stage_1_time_limit=1.0, run_stage_2=True),
        output_path=stage2_path,
    )
    with pytest.raises(ValueError, match="run_stage_2"):
        run_benchmark_suite(
            [instance],
            [dsatur],
            [1, 2],
            run_config=BenchmarkRunConfig(stage_1_time_limit=1.0, run_stage_2=False),
            output_path=stage2_path,
            resume=True,
        )

    # 2. stage_1a_time_fraction two-way rejection (0.5 <-> None and 0.5 -> 0.35)
    split_path = tmp_path / "split.jsonl"
    run_benchmark_suite(
        [instance],
        [hybrid_half],
        [1],
        run_config=BenchmarkRunConfig(stage_1_time_limit=1.0, run_stage_2=False),
        output_path=split_path,
    )
    with pytest.raises(ValueError, match="stage_1a_time_fraction"):
        run_benchmark_suite(
            [instance],
            [hybrid_unsplit],
            [1, 2],
            run_config=BenchmarkRunConfig(stage_1_time_limit=1.0, run_stage_2=False),
            output_path=split_path,
            resume=True,
        )
    with pytest.raises(ValueError, match="stage_1a_time_fraction"):
        run_benchmark_suite(
            [instance],
            [hybrid_other_split],
            [1, 2],
            run_config=BenchmarkRunConfig(stage_1_time_limit=1.0, run_stage_2=False),
            output_path=split_path,
            resume=True,
        )

    unsplit_path = tmp_path / "unsplit.jsonl"
    run_benchmark_suite(
        [instance],
        [hybrid_unsplit],
        [1],
        run_config=BenchmarkRunConfig(stage_1_time_limit=1.0, run_stage_2=False),
        output_path=unsplit_path,
    )
    with pytest.raises(ValueError, match="stage_1a_time_fraction"):
        run_benchmark_suite(
            [instance],
            [hybrid_half],
            [1, 2],
            run_config=BenchmarkRunConfig(stage_1_time_limit=1.0, run_stage_2=False),
            output_path=unsplit_path,
            resume=True,
        )

    # 3. evaluation_params two-way rejection (None <-> 4.5)
    evaluation_default_path = tmp_path / "evaluation_default.jsonl"
    run_benchmark_suite(
        [instance],
        [dsatur],
        [1],
        run_config=BenchmarkRunConfig(stage_1_time_limit=1.0, run_stage_2=False),
        output_path=evaluation_default_path,
    )
    with pytest.raises(ValueError, match="max_penalty_days"):
        run_benchmark_suite(
            [instance],
            [dsatur],
            [1, 2],
            run_config=BenchmarkRunConfig(
                stage_1_time_limit=1.0,
                run_stage_2=False,
                evaluation_params=solvers.EvaluationParams(max_penalty_days=4.5),
            ),
            output_path=evaluation_default_path,
            resume=True,
        )

    evaluation_cutoff_path = tmp_path / "evaluation_cutoff.jsonl"
    run_benchmark_suite(
        [instance],
        [dsatur],
        [1],
        run_config=BenchmarkRunConfig(
            stage_1_time_limit=1.0,
            run_stage_2=False,
            evaluation_params=solvers.EvaluationParams(max_penalty_days=4.5),
        ),
        output_path=evaluation_cutoff_path,
    )
    with pytest.raises(ValueError, match="max_penalty_days"):
        run_benchmark_suite(
            [instance],
            [dsatur],
            [1, 2],
            run_config=BenchmarkRunConfig(stage_1_time_limit=1.0, run_stage_2=False),
            output_path=evaluation_cutoff_path,
            resume=True,
        )


def test_run_benchmark_suite_validates_resume_destination_and_bool_time_limit():
    instance, _planted = _make_small_fixture_bundle(seed=37)
    dsatur = AlgorithmConfig(name="DSATUR", constructor=solvers.DsaturConstruction())

    with pytest.raises(ValueError, match="resume=True requires output_path or store"):
        run_benchmark_suite([instance], [dsatur], [1], resume=True)

    with pytest.raises(ValueError, match="stage_1_time_limit"):
        run_benchmark_run(
            instance,
            dsatur,
            run_config=BenchmarkRunConfig(stage_1_time_limit=True, run_stage_2=False),
        )


def test_run_benchmark_suite_resume_rejects_missing_mismatched_and_unexpected_keys(
    tmp_path: Path,
):
    instance, _planted = _make_small_fixture_bundle(seed=41)
    dsatur = AlgorithmConfig(name="DSATUR", constructor=solvers.DsaturConstruction())
    run_config = BenchmarkRunConfig(stage_1_time_limit=1.0, run_stage_2=False)

    base_record = run_benchmark_run(
        instance,
        dsatur,
        base_seed=1,
        run_config=run_config,
    )

    # 1. Missing evaluation_params keys or mismatched high_load_threshold are rejected strictly.
    missing_key_path = tmp_path / "missing_key.jsonl"
    missing_key_payload = base_record.to_dict()
    missing_key_payload["evaluation_params"].pop("penalty_decay_base")
    missing_key_path.write_text(json.dumps(missing_key_payload) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing evaluation_params key 'penalty_decay_base'"):
        run_benchmark_suite(
            [instance],
            [dsatur],
            [1, 2],
            run_config=run_config,
            output_path=missing_key_path,
            resume=True,
        )

    inactive_threshold_path = tmp_path / "inactive_threshold.jsonl"
    inactive_threshold_payload = base_record.to_dict()
    inactive_threshold_payload["evaluation_params"]["high_load_threshold"] = 0.5
    inactive_threshold_path.write_text(
        json.dumps(inactive_threshold_payload) + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="high_load_threshold"):
        run_benchmark_suite(
            [instance],
            [dsatur],
            [1, 2],
            run_config=run_config,
            output_path=inactive_threshold_path,
            resume=True,
        )

    # 2. Active high_load_threshold mismatch is rejected; bool vs int budget mismatch is rejected.
    active_path = tmp_path / "active_threshold.jsonl"
    active_payload = base_record.to_dict()
    active_payload["evaluation_params"] = {
        "penalty_decay_base": 2.0,
        "max_penalty_days": None,
        "high_load_penalty_weight": 500.0,
        "high_load_threshold": 0.75,
    }
    active_path.write_text(json.dumps(active_payload) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="high_load_threshold"):
        run_benchmark_suite(
            [instance],
            [dsatur],
            [1, 2],
            run_config=BenchmarkRunConfig(
                stage_1_time_limit=1.0,
                run_stage_2=False,
                evaluation_params=solvers.EvaluationParams(
                    high_load_penalty_weight=500.0,
                    high_load_threshold=0.8,
                ),
            ),
            output_path=active_path,
            resume=True,
        )

    bool_int_path = tmp_path / "bool_int.jsonl"
    bool_int_payload = base_record.to_dict()
    bool_int_payload["budget"]["run_stage_2"] = 0
    bool_int_path.write_text(json.dumps(bool_int_payload) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="run_stage_2"):
        run_benchmark_suite(
            [instance],
            [dsatur],
            [1, 2],
            run_config=run_config,
            output_path=bool_int_path,
            resume=True,
        )

    # 3. Malformed non-numeric weight raises ValueError (never TypeError).
    malformed_path = tmp_path / "malformed_weight.jsonl"
    malformed_payload = base_record.to_dict()
    malformed_payload["evaluation_params"]["high_load_penalty_weight"] = "not_a_number"
    malformed_path.write_text(json.dumps(malformed_payload) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="high_load_penalty_weight"):
        run_benchmark_suite(
            [instance],
            [dsatur],
            [1, 2],
            run_config=run_config,
            output_path=malformed_path,
            resume=True,
        )

    # 4. Unexpected/obsolete budget or evaluation_params keys are rejected.
    obsolete_budget_path = tmp_path / "obsolete_budget.jsonl"
    obsolete_budget_payload = base_record.to_dict()
    obsolete_budget_payload["budget"]["legacy_timeout"] = None
    obsolete_budget_path.write_text(json.dumps(obsolete_budget_payload) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unexpected budget key 'legacy_timeout'"):
        run_benchmark_suite(
            [instance],
            [dsatur],
            [1, 2],
            run_config=run_config,
            output_path=obsolete_budget_path,
            resume=True,
        )

    obsolete_evaluation_path = tmp_path / "obsolete_evaluation.jsonl"
    obsolete_evaluation_payload = base_record.to_dict()
    obsolete_evaluation_payload["evaluation_params"]["renamed_weight"] = 1.0
    obsolete_evaluation_path.write_text(
        json.dumps(obsolete_evaluation_payload) + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="unexpected evaluation_params key 'renamed_weight'"):
        run_benchmark_suite(
            [instance],
            [dsatur],
            [1, 2],
            run_config=run_config,
            output_path=obsolete_evaluation_path,
            resume=True,
        )


def test_run_benchmark_suite_resume_rejects_room_params_mismatches(tmp_path: Path):
    instance, _planted = _make_small_fixture_bundle(seed=43)
    dsatur = AlgorithmConfig(name="DSATUR", constructor=solvers.DsaturConstruction())

    base_room_config = BenchmarkRunConfig(
        stage_1_time_limit=1.0,
        run_stage_2=True,
        room_params=solvers.RoomAssignmentParams(slot_time_limit=0.5, num_workers=1),
        enforce_single_thread=False,
    )
    room_limit_path = tmp_path / "room_limit.jsonl"
    run_benchmark_suite(
        [instance],
        [dsatur],
        [1],
        run_config=base_room_config,
        output_path=room_limit_path,
    )
    with pytest.raises(ValueError, match="slot_time_limit"):
        run_benchmark_suite(
            [instance],
            [dsatur],
            [1, 2],
            run_config=BenchmarkRunConfig(
                stage_1_time_limit=1.0,
                run_stage_2=True,
                room_params=solvers.RoomAssignmentParams(slot_time_limit=1.5, num_workers=1),
                enforce_single_thread=False,
            ),
            output_path=room_limit_path,
            resume=True,
        )
    with pytest.raises(ValueError, match="num_workers"):
        run_benchmark_suite(
            [instance],
            [dsatur],
            [1, 2],
            run_config=BenchmarkRunConfig(
                stage_1_time_limit=1.0,
                run_stage_2=True,
                room_params=solvers.RoomAssignmentParams(slot_time_limit=0.5, num_workers=2),
                enforce_single_thread=False,
            ),
            output_path=room_limit_path,
            resume=True,
        )

    missing_key_path = tmp_path / "missing_room_key.jsonl"
    missing_payload = BenchmarkStore(room_limit_path).load()[0].to_dict()
    assert missing_payload["room_params"] is not None
    missing_payload["room_params"].pop("slot_time_limit")
    missing_key_path.write_text(json.dumps(missing_payload) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing room_params key 'slot_time_limit'"):
        run_benchmark_suite(
            [instance],
            [dsatur],
            [1, 2],
            run_config=base_room_config,
            output_path=missing_key_path,
            resume=True,
        )

    unexpected_key_path = tmp_path / "unexpected_room_key.jsonl"
    unexpected_payload = BenchmarkStore(room_limit_path).load()[0].to_dict()
    assert unexpected_payload["room_params"] is not None
    unexpected_payload["room_params"]["legacy_workers"] = 4
    unexpected_key_path.write_text(json.dumps(unexpected_payload) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unexpected room_params key 'legacy_workers'"):
        run_benchmark_suite(
            [instance],
            [dsatur],
            [1, 2],
            run_config=base_room_config,
            output_path=unexpected_key_path,
            resume=True,
        )

    null_room_params_path = tmp_path / "null_room_params.jsonl"
    null_payload = BenchmarkStore(room_limit_path).load()[0].to_dict()
    null_payload["room_params"] = None
    null_room_params_path.write_text(json.dumps(null_payload) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="room_params"):
        run_benchmark_suite(
            [instance],
            [dsatur],
            [1, 2],
            run_config=base_room_config,
            output_path=null_room_params_path,
            resume=True,
        )


def test_run_benchmark_suite_resume_rejects_algorithm_param_drift_and_allows_subset(
    tmp_path: Path,
):
    instance, _planted = _make_small_fixture_bundle(seed=47)
    dsatur = AlgorithmConfig(
        name="DSATUR",
        constructor=solvers.DsaturConstruction(max_retries=2),
    )
    dsatur_tabu = AlgorithmConfig(
        name="DSATUR+TS",
        constructor=solvers.DsaturConstruction(max_retries=2),
        improver=solvers.TabuSearch(num_iterations=10, min_tenure=7, max_tenure=15),
    )
    run_config = BenchmarkRunConfig(stage_1_time_limit=1.0, run_stage_2=False)

    suite_path = tmp_path / "suite_drift.jsonl"
    initial_records = run_benchmark_suite(
        [instance],
        [dsatur, dsatur_tabu],
        [1],
        run_config=run_config,
        output_path=suite_path,
    )
    assert len(initial_records) == 2

    # 1. Resuming a compatible strict subset skips completed runs for DSATUR cleanly.
    resumed_subset = run_benchmark_suite(
        [instance],
        [dsatur],
        [1, 2],
        run_config=run_config,
        output_path=suite_path,
        resume=True,
    )
    assert len(resumed_subset) == 1
    assert resumed_subset[0].algorithm["name"] == "DSATUR"
    assert resumed_subset[0].base_seed == 2

    # 2. Constructor or improver parameter drift under the same algorithm name is rejected.
    with pytest.raises(ValueError, match=r"algorithm\.constructor\.params\.max_retries"):
        run_benchmark_suite(
            [instance],
            [
                AlgorithmConfig(
                    name="DSATUR",
                    constructor=solvers.DsaturConstruction(max_retries=5),
                )
            ],
            [1, 2],
            run_config=run_config,
            output_path=suite_path,
            resume=True,
        )

    with pytest.raises(ValueError, match=r"algorithm\.improver\.params\.min_tenure"):
        run_benchmark_suite(
            [instance],
            [
                AlgorithmConfig(
                    name="DSATUR+TS",
                    constructor=solvers.DsaturConstruction(max_retries=2),
                    improver=solvers.TabuSearch(num_iterations=10, min_tenure=9, max_tenure=15),
                )
            ],
            [1, 2],
            run_config=run_config,
            output_path=suite_path,
            resume=True,
        )

    with pytest.raises(ValueError, match=r"algorithm\.improver"):
        run_benchmark_suite(
            [instance],
            [
                AlgorithmConfig(
                    name="DSATUR",
                    constructor=solvers.DsaturConstruction(max_retries=2),
                    improver=solvers.TabuSearch(num_iterations=10),
                )
            ],
            [1, 2],
            run_config=run_config,
            output_path=suite_path,
            resume=True,
        )

    # 3. Missing, unexpected, and bool-vs-int nested algorithm param keys are rejected.
    dsatur_only_record = initial_records[0].to_dict()
    tabu_only_record = initial_records[1].to_dict()

    missing_nested_path = tmp_path / "missing_nested_algo.jsonl"
    missing_nested_payload = copy.deepcopy(dsatur_only_record)
    missing_nested_payload["algorithm"]["constructor"]["params"].pop("max_retries")
    missing_nested_path.write_text(json.dumps(missing_nested_payload) + "\n", encoding="utf-8")
    with pytest.raises(
        ValueError,
        match=r"missing algorithm key 'algorithm\.constructor\.params\.max_retries'",
    ):
        run_benchmark_suite(
            [instance],
            [dsatur],
            [1, 2],
            run_config=run_config,
            output_path=missing_nested_path,
            resume=True,
        )

    unexpected_nested_path = tmp_path / "unexpected_nested_algo.jsonl"
    unexpected_nested_payload = copy.deepcopy(dsatur_only_record)
    unexpected_nested_payload["algorithm"]["constructor"]["params"]["legacy_flag"] = False
    unexpected_nested_path.write_text(
        json.dumps(unexpected_nested_payload) + "\n", encoding="utf-8"
    )
    with pytest.raises(
        ValueError,
        match=r"unexpected algorithm key 'algorithm\.constructor\.params\.legacy_flag'",
    ):
        run_benchmark_suite(
            [instance],
            [dsatur],
            [1, 2],
            run_config=run_config,
            output_path=unexpected_nested_path,
            resume=True,
        )

    bool_nested_path = tmp_path / "bool_nested_algo.jsonl"
    bool_nested_payload = copy.deepcopy(tabu_only_record)
    bool_nested_payload["algorithm"]["improver"]["params"]["min_tenure"] = True
    bool_nested_path.write_text(json.dumps(bool_nested_payload) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"algorithm\.improver\.params\.min_tenure"):
        run_benchmark_suite(
            [instance],
            [dsatur_tabu],
            [1, 2],
            run_config=run_config,
            output_path=bool_nested_path,
            resume=True,
        )


def test_select_standard_algorithms_deduplicates_and_validates():
    selected = select_standard_algorithms(
        ["ACO+TS", "DSATUR", "ACO+TS"],
        stage_1a_time_fraction=0.35,
        time_budgeted=True,
    )
    assert [algorithm.name for algorithm in selected] == ["ACO+TS", "DSATUR"]
    assert selected[0].stage_1a_time_fraction == pytest.approx(0.35)
    assert selected[1].stage_1a_time_fraction is None

    with pytest.raises(ValueError, match="at least one algorithm name"):
        select_standard_algorithms([])

    with pytest.raises(ValueError, match="Unknown algorithm name"):
        select_standard_algorithms(["NOT_A_REAL_ALGO"])


def test_build_and_select_kempe_ablation_algorithms():
    algorithms = build_kempe_ablation_algorithms(time_budgeted=True)
    assert tuple(algorithm.name for algorithm in algorithms) == KEMPE_ABLATION_ALGORITHM_NAMES
    assert len(algorithms) == 4

    by_name = {algorithm.name: algorithm for algorithm in algorithms}
    expected_specifications = [
        ("DSATUR+LS (no Kempe)", solvers.LocalSearch, KEMPE_ABLATION_NO_KEMPE_WEIGHTS),
        ("DSATUR+LS (with Kempe)", solvers.LocalSearch, KEMPE_ABLATION_WITH_KEMPE_WEIGHTS),
        ("DSATUR+SA (no Kempe)", solvers.SimulatedAnnealing, KEMPE_ABLATION_NO_KEMPE_WEIGHTS),
        ("DSATUR+SA (with Kempe)", solvers.SimulatedAnnealing, KEMPE_ABLATION_WITH_KEMPE_WEIGHTS),
    ]
    for name, improver_type, expected_weights in expected_specifications:
        algorithm = by_name[name]
        assert isinstance(algorithm.constructor, solvers.DsaturConstruction)
        assert algorithm.improver is not None
        assert isinstance(algorithm.improver, improver_type)
        assert algorithm.stage_1a_time_fraction is None
        assert (
            algorithm.improver.weight_1_move,
            algorithm.improver.weight_2_swap,
            algorithm.improver.weight_kempe,
        ) == pytest.approx(expected_weights)

    selected = select_kempe_ablation_algorithms(
        ["DSATUR+LS (no Kempe)", "DSATUR+SA (with Kempe)", "DSATUR+LS (no Kempe)"],
        time_budgeted=True,
    )
    assert [algorithm.name for algorithm in selected] == [
        "DSATUR+LS (no Kempe)",
        "DSATUR+SA (with Kempe)",
    ]

    with pytest.raises(ValueError, match="at least one algorithm"):
        select_kempe_ablation_algorithms([])
    with pytest.raises(ValueError, match="Unknown algorithm"):
        select_kempe_ablation_algorithms(["DSATUR+LS"])


def test_runner_enforce_single_thread_rejects_multithreaded_memetic_aco(tmp_path: Path):
    instance, _planted = _make_small_fixture_bundle(seed=17)
    memetic_parallel = AlgorithmConfig(
        name="ACO-LS-Memetic",
        constructor=solvers.AntColonyOptimization(
            num_iterations=2,
            num_ants=2,
            num_workers=2,
            intensifier=solvers.LocalSearch(max_improvements=5, patience=10),
        ),
    )
    with pytest.raises(ValueError, match="enforce_single_thread=True"):
        run_benchmark_suite(
            [instance],
            [memetic_parallel],
            [42],
            run_config=BenchmarkRunConfig(
                stage_1_time_limit=0.05,
                run_stage_2=False,
                enforce_single_thread=True,
            ),
            output_path=tmp_path / "memetic_parallel.jsonl",
        )


def test_toronto_instance_runs_stage_1_and_persists_metadata(tmp_path: Path):
    toronto_dataset = load_toronto_dataset("tre92")
    instance = BenchmarkInstance.from_toronto_dataset(toronto_dataset)
    output_path = tmp_path / "toronto_runner.jsonl"
    record = run_benchmark_run(
        instance,
        select_standard_algorithms(["DSATUR"])[0],
        base_seed=42,
        run_config=BenchmarkRunConfig(
            stage_1_time_limit=1.0,
            run_stage_2=False,
            evaluation_params=toronto_evaluation_params(),
        ),
        output_path=output_path,
    )
    assert record.instance_name == "tre92"
    assert record.stage_1["is_found"] is True
    assert record.stage_2 is None
    assert record.dataset_metadata["num_students"] == 4360
    assert record.dataset_metadata["num_slots"] == 35
    assert record.dataset_metadata["slot_capacity"] == 655
    assert BenchmarkStore(output_path).load() == [record]
