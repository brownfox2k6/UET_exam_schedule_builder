"""CLI integration tests for presets, filter flags, and safe --resume support."""

from __future__ import annotations

from pathlib import Path

import pytest

import solvers
from benchmarks.catalog import KEMPE_ABLATION_ALGORITHM_NAMES
from benchmarks.cli import (
    BENCHMARK_PRESETS,
    _format_run_completion,
    build_argument_parser,
    get_benchmark_preset,
    main,
    run_cli,
)
from benchmarks.store import BenchmarkRecord, BenchmarkStore


def test_named_presets_cover_all_required_configurations():
    assert set(BENCHMARK_PRESETS) == {
        "quick",
        "uet-242-1",
        "uet-242-2",
        "synthetic",
        "hybrid",
        "kempe-ablation",
        "high-load-penalty-sensitivity",
        "toronto",
    }

    quick = get_benchmark_preset("quick")
    assert quick.uet_datasets == ("UET_242_1",)
    assert quick.default_time_limit <= 1.0
    assert len(quick.default_seeds) >= 1

    uet_first = get_benchmark_preset("uet-242-1")
    assert uet_first.uet_datasets == ("UET_242_1",)
    assert len(uet_first.default_algorithms) == 13
    assert len(uet_first.default_seeds) == 5

    uet_second = get_benchmark_preset("uet-242-2")
    assert uet_second.uet_datasets == ("UET_242_2",)
    assert len(uet_second.default_algorithms) == 13

    synthetic = get_benchmark_preset("synthetic")
    assert synthetic.synthetic_tiers == ("small", "medium", "large")
    assert len(synthetic.default_algorithms) == 13

    hybrid = get_benchmark_preset("hybrid")
    assert hybrid.uet_datasets == ("UET_242_1", "UET_242_2")
    assert {"ACO", "ACO+LS", "ACO+TS", "ACO+SA", "ACO+LAHC", "ACO+GD"}.issubset(
        set(hybrid.default_algorithms)
    )

    kempe_ablation = get_benchmark_preset("kempe-ablation")
    assert kempe_ablation.uet_datasets == ("UET_242_2",)
    assert kempe_ablation.synthetic_tiers == ()
    assert kempe_ablation.default_algorithms == KEMPE_ABLATION_ALGORITHM_NAMES
    assert len(kempe_ablation.default_seeds) == 10

    toronto = get_benchmark_preset("toronto")
    assert toronto.uet_datasets == ()
    assert toronto.synthetic_tiers == ()
    assert len(toronto.toronto_datasets) == 13
    assert toronto.default_run_stage_2 is False
    assert toronto.default_max_penalty_days == pytest.approx(6.0)
    assert len(toronto.default_algorithms) == 13
    assert len(toronto.default_seeds) == 5


def test_quick_preset_executes_and_writes_valid_jsonl(tmp_path: Path):
    output_path = tmp_path / "quick.jsonl"

    exit_code = main(["--preset", "quick", "--output", str(output_path)])

    assert exit_code == 0
    records = BenchmarkStore(output_path).load()
    quick = get_benchmark_preset("quick")
    assert len(records) == len(quick.default_algorithms) * len(quick.default_seeds)
    assert all(record.instance_name == "UET_242_1" for record in records)
    assert all(record.baseline is not None for record in records)
    assert all(record.stage_2 is not None for record in records)


def test_filter_and_override_flags_are_reflected_in_metadata_and_deduplicate_seeds(
    tmp_path: Path,
):
    output_path = tmp_path / "filtered.jsonl"

    records = run_cli(
        [
            "--preset",
            "uet-242-1",
            "--algorithms",
            "DSATUR,ACO+TS,DSATUR",
            "--seeds",
            "101,202,101",
            "--time-limit",
            "0.2",
            "--stage-1a-fraction",
            "0.35",
            "--skip-stage2",
            "--output",
            str(output_path),
        ]
    )

    assert len(records) == 4
    assert BenchmarkStore(output_path).load() == records
    assert {(record.algorithm["name"], record.base_seed) for record in records} == {
        ("DSATUR", 101),
        ("DSATUR", 202),
        ("ACO+TS", 101),
        ("ACO+TS", 202),
    }
    for record in records:
        assert record.budget["stage_1_time_limit"] == pytest.approx(0.2)
        assert record.budget["run_stage_2"] is False
        assert record.stage_2 is None
        assert record.room_params is None
        if record.algorithm["name"] == "ACO+TS":
            assert record.budget["stage_1a_time_fraction"] == pytest.approx(0.35)
            assert record.algorithm["stage_1a_time_fraction"] == pytest.approx(0.35)


def test_resume_skips_completed_runs_and_repairs_truncated_trailing_line(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
):
    output_path = tmp_path / "resumable.jsonl"

    initial_records = run_cli(
        [
            "--preset",
            "uet-242-1",
            "--algorithms",
            "DSATUR",
            "--seeds",
            "1",
            "--time-limit",
            "0.2",
            "--skip-stage2",
            "--output",
            str(output_path),
        ]
    )
    assert len(initial_records) == 1

    # Simulate a mid-write crash leaving an incomplete trailing JSON line.
    with output_path.open("a", encoding="utf-8") as handle:
        handle.write('{"instance_name": "UET_242_1", "truncated": ')

    resumed_records = run_cli(
        [
            "--preset",
            "uet-242-1",
            "--algorithms",
            "DSATUR",
            "DSATUR+LS",
            "--seeds",
            "1",
            "2",
            "--time-limit",
            "0.2",
            "--skip-stage2",
            "--output",
            str(output_path),
            "--resume",
        ]
    )

    stderr_output = capsys.readouterr().err
    assert "truncated trailing JSONL line" in stderr_output
    # Only the 3 missing runs should execute; (UET_242_1, DSATUR, 1) was skipped.
    assert len(resumed_records) == 3
    all_records = BenchmarkStore(output_path).load()
    assert len(all_records) == 4
    keys = [
        (record.instance_name, record.algorithm["name"], record.base_seed) for record in all_records
    ]
    assert len(set(keys)) == 4
    assert all_records[0] == initial_records[0]

    # Re-running --resume when all runs are complete executes zero runs and adds no duplicates.
    no_op_records = run_cli(
        [
            "--preset",
            "uet-242-1",
            "--algorithms",
            "DSATUR",
            "DSATUR+LS",
            "--seeds",
            "1",
            "2",
            "--time-limit",
            "0.2",
            "--skip-stage2",
            "--output",
            str(output_path),
            "--resume",
        ]
    )
    assert no_op_records == []
    assert len(BenchmarkStore(output_path).load()) == 4


def test_resume_repairs_single_truncated_line_file(tmp_path: Path):
    output_path = tmp_path / "single_truncated.jsonl"
    output_path.write_text('{"incomplete": true', encoding="utf-8")

    records = run_cli(
        [
            "--preset",
            "uet-242-1",
            "--algorithms",
            "DSATUR",
            "--seeds",
            "7",
            "--time-limit",
            "0.2",
            "--skip-stage2",
            "--output",
            str(output_path),
            "--resume",
        ]
    )

    assert len(records) == 1
    assert BenchmarkStore(output_path).load() == records


def test_resume_rejects_mismatched_budget_and_mid_file_corruption(tmp_path: Path):
    output_path = tmp_path / "mismatch.jsonl"
    run_cli(
        [
            "--preset",
            "uet-242-1",
            "--algorithms",
            "DSATUR",
            "--seeds",
            "1",
            "--time-limit",
            "0.2",
            "--skip-stage2",
            "--output",
            str(output_path),
        ]
    )

    with pytest.raises(ValueError, match="stage_1_time_limit"):
        run_cli(
            [
                "--preset",
                "uet-242-1",
                "--algorithms",
                "DSATUR",
                "--seeds",
                "1,2",
                "--time-limit",
                "0.5",
                "--skip-stage2",
                "--output",
                str(output_path),
                "--resume",
            ]
        )

    with pytest.raises(ValueError, match="run_stage_2"):
        run_cli(
            [
                "--preset",
                "uet-242-1",
                "--algorithms",
                "DSATUR",
                "--seeds",
                "1,2",
                "--time-limit",
                "0.2",
                "--output",
                str(output_path),
                "--resume",
            ]
        )

    corrupt_path = tmp_path / "mid_corrupt.jsonl"
    valid_line = output_path.read_text(encoding="utf-8").splitlines()[0]
    corrupt_path.write_text(f"{{corrupt\n{valid_line}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupt non-final JSONL record"):
        run_cli(
            [
                "--preset",
                "uet-242-1",
                "--algorithms",
                "DSATUR",
                "--seeds",
                "1",
                "--time-limit",
                "0.2",
                "--skip-stage2",
                "--output",
                str(corrupt_path),
                "--resume",
            ]
        )


def test_cli_validation_errors_return_nonzero_exit_code(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
):
    exit_code = main(
        [
            "--preset",
            "quick",
            "--algorithms",
            "NOT_A_REAL_ALGO",
            "--output",
            str(tmp_path / "invalid_algorithm.jsonl"),
        ]
    )
    assert exit_code == 2
    assert "Unknown algorithm name" in capsys.readouterr().err

    bad_seed_code = main(
        [
            "--preset",
            "quick",
            "--seeds",
            "abc",
            "--output",
            str(tmp_path / "invalid_seed.jsonl"),
        ]
    )
    assert bad_seed_code == 2
    assert "Invalid seed" in capsys.readouterr().err

    bad_time_code = main(
        [
            "--preset",
            "quick",
            "--time-limit",
            "0",
            "--output",
            str(tmp_path / "invalid_time.jsonl"),
        ]
    )
    assert bad_time_code == 2
    assert "time_limit" in capsys.readouterr().err

    directory_output_code = main(
        [
            "--preset",
            "quick",
            "--output",
            str(tmp_path),
        ]
    )
    assert directory_output_code == 2
    assert "must be a file path" in capsys.readouterr().err

    bad_cutoff_code = main(
        [
            "--preset",
            "quick",
            "--max-penalty-days",
            "0",
            "--output",
            str(tmp_path / "invalid_cutoff.jsonl"),
        ]
    )
    assert bad_cutoff_code == 2
    assert "max_penalty_days" in capsys.readouterr().err

    bad_weight_code = main(
        [
            "--preset",
            "quick",
            "--high-load-weight",
            "-1",
            "--output",
            str(tmp_path / "invalid_weight.jsonl"),
        ]
    )
    assert bad_weight_code == 2
    assert "high_load_penalty_weight" in capsys.readouterr().err

    bad_threshold_code = main(
        [
            "--preset",
            "quick",
            "--high-load-threshold",
            "1.0",
            "--output",
            str(tmp_path / "invalid_threshold.jsonl"),
        ]
    )
    assert bad_threshold_code == 2
    assert "high_load_threshold" in capsys.readouterr().err


def test_cli_max_penalty_days_flag_banner_serialization_and_resume_guard(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
):
    output_path = tmp_path / "clamped.jsonl"

    records = run_cli(
        [
            "--preset",
            "uet-242-1",
            "--algorithms",
            "DSATUR",
            "--seeds",
            "42",
            "--time-limit",
            "0.2",
            "--max-penalty-days",
            "4.5",
            "--skip-stage2",
            "--output",
            str(output_path),
        ]
    )
    stdout = capsys.readouterr().out
    assert "max_penalty_days=4.5" in stdout
    assert len(records) == 1
    assert records[0].evaluation_params["max_penalty_days"] == pytest.approx(4.5)

    with pytest.raises(ValueError, match="max_penalty_days"):
        run_cli(
            [
                "--preset",
                "uet-242-1",
                "--algorithms",
                "DSATUR",
                "--seeds",
                "42,43",
                "--time-limit",
                "0.2",
                "--skip-stage2",
                "--output",
                str(output_path),
                "--resume",
            ]
        )

    with pytest.raises(ValueError, match="max_penalty_days"):
        run_cli(
            [
                "--preset",
                "uet-242-1",
                "--algorithms",
                "DSATUR",
                "--seeds",
                "42,43",
                "--time-limit",
                "0.2",
                "--max-penalty-days",
                "5.0",
                "--skip-stage2",
                "--output",
                str(output_path),
                "--resume",
            ]
        )


def test_cli_prints_progress_summary_and_noop_resume_message(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
):
    output_path = tmp_path / "progress.jsonl"

    run_cli(
        [
            "--preset",
            "uet-242-1",
            "--algorithms",
            "DSATUR,DSATUR+LS",
            "--seeds",
            "42",
            "--time-limit",
            "0.2",
            "--output",
            str(output_path),
        ]
    )
    first_stdout = capsys.readouterr().out
    assert "Preset: uet-242-1" in first_stdout
    assert "runs=2/2 (skipped=0)" in first_stdout
    assert "[1/2] UET_242_1 | DSATUR | seed=42 ... " in first_stdout
    assert "[2/2] UET_242_1 | DSATUR+LS | seed=42 ... " in first_stdout
    assert "penalty=" in first_stdout
    assert "stage2=" in first_stdout
    assert "Completed 2/2 runs in" in first_stdout

    run_cli(
        [
            "--preset",
            "uet-242-1",
            "--algorithms",
            "DSATUR,DSATUR+LS",
            "--seeds",
            "42",
            "--time-limit",
            "0.2",
            "--output",
            str(output_path),
            "--resume",
        ]
    )
    resumed_stdout = capsys.readouterr().out
    assert "runs=0/2 (skipped=2)" in resumed_stdout
    assert "All 2 planned runs are already complete" in resumed_stdout


def test_format_run_completion_handles_infeasible_stage1_and_stage2():
    infeasible_record = BenchmarkRecord(
        git_commit=None,
        timestamp="2026-01-01T00:00:00+00:00",
        instance_name="UET_242_2",
        dataset_metadata={},
        baseline=None,
        algorithm={"name": "DSATUR"},
        evaluation_params={},
        room_params=None,
        base_seed=42,
        budget={},
        stage_1={"is_found": False, "penalty": None, "elapsed_seconds": 0.12},
        stage_2=None,
    )
    assert _format_run_completion(infeasible_record) == "infeasible | stage1=0.12s"

    infeasible_stage2_record = BenchmarkRecord(
        git_commit=None,
        timestamp="2026-01-01T00:00:00+00:00",
        instance_name="UET_242_2",
        dataset_metadata={},
        baseline=None,
        algorithm={"name": "DSATUR"},
        evaluation_params={},
        room_params={},
        base_seed=42,
        budget={},
        stage_1={"is_found": True, "penalty": 100.5, "elapsed_seconds": 0.25},
        stage_2={
            "is_found": False,
            "status": "INFEASIBLE",
            "room_count": None,
            "elapsed_seconds": 0.5,
        },
    )
    assert (
        _format_run_completion(infeasible_stage2_record)
        == "penalty=100.50 | stage1=0.25s | stage2=0.50s (INFEASIBLE)"
    )


def test_cli_high_load_flags_banner_serialization_and_resume_guard(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
):
    output_path = tmp_path / "high_load.jsonl"

    records = run_cli(
        [
            "--preset",
            "uet-242-1",
            "--algorithms",
            "DSATUR",
            "--seeds",
            "42",
            "--time-limit",
            "0.2",
            "--high-load-weight",
            "500",
            "--high-load-threshold",
            "0.75",
            "--skip-stage2",
            "--output",
            str(output_path),
        ]
    )
    stdout = capsys.readouterr().out
    assert "high_load=500@0.75" in stdout
    assert len(records) == 1
    assert records[0].evaluation_params["high_load_penalty_weight"] == pytest.approx(500.0)
    assert records[0].evaluation_params["high_load_threshold"] == pytest.approx(0.75)

    with pytest.raises(ValueError, match="high_load_penalty_weight"):
        run_cli(
            [
                "--preset",
                "uet-242-1",
                "--algorithms",
                "DSATUR",
                "--seeds",
                "42,43",
                "--time-limit",
                "0.2",
                "--skip-stage2",
                "--output",
                str(output_path),
                "--resume",
            ]
        )

    with pytest.raises(ValueError, match="high_load_threshold"):
        run_cli(
            [
                "--preset",
                "uet-242-1",
                "--algorithms",
                "DSATUR",
                "--seeds",
                "42,43",
                "--time-limit",
                "0.2",
                "--high-load-weight",
                "500",
                "--high-load-threshold",
                "0.8",
                "--skip-stage2",
                "--output",
                str(output_path),
                "--resume",
            ]
        )


def test_cli_evaluation_defaults_match_cpp_evaluation_params():
    default_evaluation = solvers.EvaluationParams()
    parsed = build_argument_parser().parse_args([])
    assert parsed.max_penalty_days == default_evaluation.max_penalty_days
    assert parsed.high_load_weight == default_evaluation.high_load_penalty_weight
    assert parsed.high_load_threshold == default_evaluation.high_load_threshold

    with pytest.raises(ValueError, match="must specify at least one algorithm name"):
        run_cli(["--algorithms", " , "])


def test_kempe_ablation_preset_runs_filtered_pair_and_records_operator_weights(tmp_path: Path):
    output_path = tmp_path / "kempe_ablation.jsonl"

    records = run_cli(
        [
            "--preset",
            "kempe-ablation",
            "--algorithms",
            "DSATUR+LS (no Kempe),DSATUR+LS (with Kempe)",
            "--seeds",
            "42",
            "--time-limit",
            "0.1",
            "--skip-stage2",
            "--output",
            str(output_path),
        ]
    )

    assert len(records) == 2
    by_name = {record.algorithm["name"]: record for record in records}
    no_kempe_params = by_name["DSATUR+LS (no Kempe)"].algorithm["improver"]["params"]
    with_kempe_params = by_name["DSATUR+LS (with Kempe)"].algorithm["improver"]["params"]

    assert (
        no_kempe_params["weight_1_move"],
        no_kempe_params["weight_2_swap"],
        no_kempe_params["weight_kempe"],
    ) == pytest.approx((0.5, 0.5, 0.0))
    assert (
        with_kempe_params["weight_1_move"],
        with_kempe_params["weight_2_swap"],
        with_kempe_params["weight_kempe"],
    ) == pytest.approx((0.7, 0.15, 0.15))


def test_cli_slot_time_limit_defaults_to_15s_and_supports_override(tmp_path: Path):
    parser = build_argument_parser()
    defaults = parser.parse_args([])
    assert defaults.slot_time_limit == pytest.approx(15.0)

    output_path = tmp_path / "slot_limit.jsonl"
    records = run_cli(
        [
            "--preset",
            "quick",
            "--algorithms",
            "DSATUR",
            "--seeds",
            "42",
            "--time-limit",
            "0.2",
            "--slot-time-limit",
            "3.5",
            "--output",
            str(output_path),
        ]
    )
    assert len(records) == 1
    assert records[0].room_params is not None
    assert records[0].room_params["slot_time_limit"] == pytest.approx(3.5)
    assert records[0].stage_2 is not None
    assert "non_empty_slot_count" in records[0].stage_2
    assert "total_objective_gap" in records[0].stage_2

    with pytest.raises(ValueError, match="slot_time_limit"):
        run_cli(
            [
                "--preset",
                "quick",
                "--algorithms",
                "DSATUR",
                "--seeds",
                "42,43",
                "--time-limit",
                "0.2",
                "--slot-time-limit",
                "7.0",
                "--output",
                str(output_path),
                "--resume",
            ]
        )


def test_toronto_preset_runs_stage_1_only_with_hard_cutoff_and_resume(tmp_path: Path):
    output_path = tmp_path / "toronto.jsonl"
    first_records = run_cli(
        [
            "--preset",
            "toronto",
            "--instances",
            "hec92",
            "--algorithms",
            "DSATUR",
            "--seeds",
            "42",
            "--time-limit",
            "0.2",
            "--output",
            str(output_path),
        ]
    )
    assert len(first_records) == 1
    record = first_records[0]
    assert record.instance_name == "hec92"
    assert record.baseline is None
    assert record.stage_2 is None
    assert record.room_params is None
    assert record.budget["run_stage_2"] is False
    assert record.evaluation_params["penalty_decay_base"] == pytest.approx(2.0)
    assert record.evaluation_params["max_penalty_days"] == pytest.approx(6.0)
    assert record.evaluation_params["high_load_penalty_weight"] == pytest.approx(0.0)
    assert record.dataset_metadata["num_students"] == 2823
    assert record.dataset_metadata["slot_capacity"] == 650

    resumed_records = run_cli(
        [
            "--preset",
            "toronto",
            "--instances",
            "hec92",
            "--algorithms",
            "DSATUR",
            "--seeds",
            "42,43",
            "--time-limit",
            "0.2",
            "--output",
            str(output_path),
            "--resume",
        ]
    )
    assert len(resumed_records) == 1
    assert resumed_records[0].base_seed == 43
    assert len(BenchmarkStore(output_path).load()) == 2
