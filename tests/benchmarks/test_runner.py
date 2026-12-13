"""Tests for the Stage-1 & Stage-2 multi-seed benchmark execution engine and JSONL store."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import solvers
from benchmarks.runner import (
    DEFAULT_RESULTS_DIRECTORY,
    AlgorithmConfig,
    BenchmarkInstance,
    BenchmarkRunConfig,
    BenchmarkSuiteEvent,
    RunCompletedEvent,
    RunStartedEvent,
    SuiteCompletedEvent,
    SuitePreparedEvent,
    build_standard_algorithms,
    run_benchmark_run,
    run_benchmark_suite,
)
from benchmarks.store import BenchmarkStore
from benchmarks.synthetic import SyntheticGeneratorConfig, generate_synthetic_instance
from benchmarks.uet_dataset import evaluate_official_baseline, load_uet_dataset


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
    ]
    for algorithm in algorithms:
        if isinstance(algorithm.constructor, solvers.AntColonyOptimization):
            assert algorithm.constructor.num_workers == 1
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
        assert record.stage_1["found"] is True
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
        assert record.stage_1["found"] is True
        assert record.stage_2 is None
        assert record.room_params is None
        assert record.budget["run_stage_2"] is False
        assert record.budget["enforce_single_thread"] is True
        assert record.dataset_metadata == dict(instance.dataset_metadata)
        assert record.baseline is None

    two_stage_record = two_stage_records[0]
    assert two_stage_record.stage_1["found"] is True
    assert two_stage_record.stage_2 is not None
    assert two_stage_record.stage_2["found"] is True
    assert two_stage_record.room_params is not None
    assert two_stage_record.room_params["num_workers"] == 1
    assert two_stage_record.algorithm["stage_1a_time_fraction"] == pytest.approx(0.5)

    # Append-only JSONL should contain all 3 records and round-trip cleanly.
    loaded = BenchmarkStore(output_path).load()
    assert loaded == [*stage_1_records, *two_stage_records]

    # Mutating to_dict() must not mutate the frozen record.
    detached = two_stage_record.to_dict()
    detached["stage_1"]["found"] = False
    assert two_stage_record.stage_1["found"] is True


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
    assert first.stage_2["extra_locations"] == second.stage_2["extra_locations"]
    assert first.stage_2["unused_capacity"] == second.stage_2["unused_capacity"]


def test_hybrid_stage_1a_time_fraction_forwards_through_solve_slots_seam(
    monkeypatch: pytest.MonkeyPatch,
):
    instance, planted = _make_small_fixture_bundle(seed=5)
    planted_penalty = solvers.evaluate_schedule(instance.problem, planted)
    captured: dict[str, Any] = {}

    def fake_solve_slots(
        problem: solvers.ProblemData,
        constructor: Any,
        evaluation_params: solvers.EvaluationParams,
        *,
        improver: Any = None,
        budget: solvers.SearchBudget | None = None,
        stage_1a_time_fraction: float | None = None,
        base_seed: int = 42,
    ) -> solvers.SlotResult:
        del problem, constructor, evaluation_params, improver
        captured["time_limit"] = budget.time_limit if budget is not None else None
        captured["stage_1a_time_fraction"] = stage_1a_time_fraction
        captured["base_seed"] = base_seed
        return solvers.SlotResult(
            schedule=planted,
            penalty=planted_penalty,
            elapsed_seconds=2.0,
            iterations=30,
            stopped_early=False,
            history=[solvers.ProgressPoint(elapsed_seconds=1.0, penalty=planted_penalty)],
        )

    monkeypatch.setattr(solvers, "solve_slots", fake_solve_slots)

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

    assert captured["time_limit"] == pytest.approx(10.0)
    assert captured["stage_1a_time_fraction"] == pytest.approx(0.4)
    assert captured["base_seed"] == 7
    assert record.stage_1["elapsed_seconds"] == pytest.approx(2.0)
    assert record.stage_1["iterations"] == 30


def test_infeasible_stage_1_records_stage_2_none_and_persists_strict_json(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    instance, _planted = _make_small_fixture_bundle()
    output_path = tmp_path / "infeasible.jsonl"

    def fake_solve_timetable(*args: Any, **kwargs: Any) -> solvers.TimetableResult:
        return solvers.TimetableResult(slots=solvers.SlotResult(), rooms=None)

    monkeypatch.setattr(solvers, "solve_timetable", fake_solve_timetable)

    record = run_benchmark_run(
        instance,
        AlgorithmConfig(name="DSATUR", constructor=solvers.DsaturConstruction()),
        base_seed=1,
        run_config=BenchmarkRunConfig(stage_1_time_limit=1.0, run_stage_2=True),
        output_path=output_path,
    )

    assert record.stage_1["found"] is False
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
            schedule=[0] * instance.problem.num_exams,
            penalty=0.0,
            elapsed_seconds=0.1,
            iterations=1,
            stopped_early=False,
            history=[],
        )

    monkeypatch.setattr(solvers, "solve_slots", fake_invalid_schedule)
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
            stopped_early=False,
            history=[],
        )

    monkeypatch.setattr(solvers, "solve_slots", fake_penalty_mismatch)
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
    assert high_load_record.stage_1["found"] is True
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

    with pytest.raises(ValueError, match="unbounded iterations"):
        run_benchmark_run(
            instance,
            AlgorithmConfig(
                name="DSATUR+TS_UNBOUNDED",
                constructor=solvers.DsaturConstruction(),
                improver=solvers.TabuSearch(num_iterations=None),
            ),
            run_config=BenchmarkRunConfig(stage_1_time_limit=None, run_stage_2=False),
        )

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
