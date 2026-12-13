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
