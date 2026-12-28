"""Unit tests for Stage-1 penalty decomposition, 1D HLP sensitivity sweep, tables, and plots."""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any

import pytest

import solvers
from benchmarks.catalog import AlgorithmConfig
from benchmarks.cli import BENCHMARK_PRESETS, get_benchmark_preset
from benchmarks.high_load_penalty_sensitivity import (
    HIGH_LOAD_PENALTY_SENSITIVITY_ALGORITHM_NAMES,
    HIGH_LOAD_PENALTY_SENSITIVITY_SEEDS,
    HighLoadPenaltySweepPoint,
    build_high_load_penalty_sensitivity_grid,
    run_high_load_penalty_sensitivity_sweep,
)
from benchmarks.high_load_penalty_table import (
    build_high_load_penalty_sensitivity_table,
    render_high_load_penalty_sensitivity_csv,
    render_high_load_penalty_sensitivity_latex,
    render_high_load_penalty_sensitivity_markdown,
)
from benchmarks.plots import (
    PlotOptions,
    generate_high_load_penalty_sensitivity_plots,
    run_plots_cli,
)
from benchmarks.runner import (
    BenchmarkInstance,
    BenchmarkRunConfig,
    run_benchmark_run,
)
from benchmarks.store import BenchmarkRecord, BenchmarkStore
from benchmarks.table_renderers import LatexTableOptions, render_csv_table, render_markdown_table
from benchmarks.tables import aggregate_benchmark_records, run_tables_cli


def _make_record(
    *,
    instance_name: str = "UET_242_2",
    algorithm_name: str = "DSATUR+SA",
    base_seed: int = 42,
    weight: float = 0.0,
    threshold: float = 0.8,
    proximity_penalty: float | None = 100.0,
    high_load_penalty: float | None = 0.0,
    total_penalty: float | None = None,
    stage_1_found: bool = True,
    stage_2_found: bool = True,
    include_breakdown: bool = True,
) -> BenchmarkRecord:
    resolved_total = (
        total_penalty
        if total_penalty is not None
        else (
            (proximity_penalty + high_load_penalty)
            if (proximity_penalty is not None and high_load_penalty is not None)
            else None
        )
    )
    stage_1: dict[str, Any] = {
        "is_found": stage_1_found,
        "schedule": [0, 1] if stage_1_found else [],
        "penalty": resolved_total if stage_1_found else None,
        "elapsed_seconds": 0.5,
        "iterations": 10,
        "is_stopped_early": False,
        "history": [],
    }
    if include_breakdown:
        stage_1["proximity_penalty"] = proximity_penalty if stage_1_found else None
        stage_1["high_load_penalty"] = high_load_penalty if stage_1_found else None

    return BenchmarkRecord(
        git_commit="abc123",
        timestamp="2026-12-18T00:00:00+00:00",
        instance_name=instance_name,
        dataset_metadata={"dataset": instance_name},
        baseline=None,
        algorithm={"name": algorithm_name, "stage_1a_time_fraction": None},
        evaluation_params={
            "penalty_decay_base": 2.0,
            "max_penalty_days": None,
            "high_load_penalty_weight": weight,
            "high_load_threshold": threshold,
        },
        room_params={"num_workers": 1},
        base_seed=base_seed,
        budget={
            "stage_1_time_limit": 1.0,
            "stage_1a_time_fraction": None,
            "run_stage_2": True,
            "enforce_single_thread": True,
        },
        stage_1=stage_1,
        stage_2={
            "is_found": stage_2_found,
            "status": "OPTIMAL" if stage_2_found else "INFEASIBLE",
            "room_count": 10 if stage_2_found else 0,
            "extra_campuses": 0,
            "unused_capacity": 50 if stage_2_found else 0,
            "elapsed_seconds": 0.1,
        },
    )


def _make_saturated_benchmark_instance() -> BenchmarkInstance:
    rooms = [solvers.Room("R0", 20, "C0"), solvers.Room("R1", 20, "C0")]
    students_0 = [f"a_{index}" for index in range(18)]
    students_1 = ["a_0", *[f"b_{index}" for index in range(1, 18)]]
    students_2 = ["b_1", *[f"c_{index}" for index in range(1, 18)]]
    slots_timestamps = [0, 86400]
    eligible = ["R0", "R1"]
    problem = solvers.ProblemData(
        [
            solvers.Exam(
                "E0", 3, [solvers.ExamSection("S0", students_0, eligible)], slots_timestamps
            ),
            solvers.Exam(
                "E1", 3, [solvers.ExamSection("S1", students_1, eligible)], slots_timestamps
            ),
            solvers.Exam(
                "E2", 3, [solvers.ExamSection("S2", students_2, eligible)], slots_timestamps
            ),
        ],
        rooms,
    )
    return BenchmarkInstance(name="SATURATED_MINI", problem=problem, dataset_metadata={})


def test_high_load_penalty_sensitivity_grid_and_cli_preset_configuration() -> None:
    grid = build_high_load_penalty_sensitivity_grid()
    assert len(grid) == 8
    assert grid == (
        HighLoadPenaltySweepPoint(0.0, 0.8),
        HighLoadPenaltySweepPoint(10.0, 0.8),
        HighLoadPenaltySweepPoint(50.0, 0.8),
        HighLoadPenaltySweepPoint(100.0, 0.8),
        HighLoadPenaltySweepPoint(250.0, 0.8),
        HighLoadPenaltySweepPoint(500.0, 0.8),
        HighLoadPenaltySweepPoint(500.0, 0.7),
        HighLoadPenaltySweepPoint(500.0, 0.9),
    )

    assert "high-load-penalty-sensitivity" in BENCHMARK_PRESETS
    preset = get_benchmark_preset("high-load-penalty-sensitivity")
    assert preset.uet_datasets == ("UET_242_2",)
    assert (
        preset.default_algorithms
        == HIGH_LOAD_PENALTY_SENSITIVITY_ALGORITHM_NAMES
        == (
            "DSATUR",
            "DSATUR+SA",
            "ACO+SA",
        )
    )
    assert preset.default_seeds == HIGH_LOAD_PENALTY_SENSITIVITY_SEEDS == (42, 43, 44, 45, 46)


def test_runner_persists_stage_1_objective_decomposition_round_trip(tmp_path: Path) -> None:
    instance = _make_saturated_benchmark_instance()
    output_path = tmp_path / "hlp_round_trip.jsonl"
    evaluation_params = solvers.EvaluationParams(
        high_load_penalty_weight=500.0,
        high_load_threshold=0.8,
    )
    record = run_benchmark_run(
        instance,
        AlgorithmConfig(name="DSATUR", constructor=solvers.DsaturConstruction()),
        base_seed=42,
        run_config=BenchmarkRunConfig(
            stage_1_time_limit=1.0,
            run_stage_2=False,
            evaluation_params=evaluation_params,
        ),
        output_path=output_path,
    )

    reloaded = BenchmarkStore(output_path).load()
    assert len(reloaded) == 1
    stage_1 = reloaded[0].stage_1
    assert stage_1 == record.stage_1
    assert stage_1["proximity_penalty"] > 0.0
    assert stage_1["high_load_penalty"] > 0.0
    assert (
        abs((stage_1["proximity_penalty"] + stage_1["high_load_penalty"]) - stage_1["penalty"])
        <= 1e-9
    )


def test_high_load_penalty_sensitivity_sweep_executes_and_resumes_cleanly(tmp_path: Path) -> None:
    instance = _make_saturated_benchmark_instance()
    output_path = tmp_path / "hlp_sweep.jsonl"
    algorithms = [AlgorithmConfig(name="DSATUR", constructor=solvers.DsaturConstruction())]
    first_points = (HighLoadPenaltySweepPoint(0.0, 0.8), HighLoadPenaltySweepPoint(500.0, 0.8))
    full_points = (
        HighLoadPenaltySweepPoint(0.0, 0.8),
        HighLoadPenaltySweepPoint(500.0, 0.8),
        HighLoadPenaltySweepPoint(500.0, 0.7),
    )

    first_records = run_high_load_penalty_sensitivity_sweep(
        [instance],
        algorithms,
        [42],
        sweep_points=first_points,
        run_config=BenchmarkRunConfig(stage_1_time_limit=1.0, run_stage_2=False),
        output_path=output_path,
    )
    assert len(first_records) == 2

    resumed_records = run_high_load_penalty_sensitivity_sweep(
        [instance],
        algorithms,
        [42],
        sweep_points=full_points,
        run_config=BenchmarkRunConfig(stage_1_time_limit=1.0, run_stage_2=False),
        output_path=output_path,
        resume=True,
    )
    assert len(resumed_records) == 1
    assert resumed_records[0].evaluation_params["high_load_threshold"] == pytest.approx(0.7)

    all_stored = BenchmarkStore(output_path).load()
    assert len(all_stored) == 3

    with pytest.raises(ValueError, match="Cannot resume"):
        run_high_load_penalty_sensitivity_sweep(
            [instance],
            algorithms,
            [42],
            sweep_points=full_points,
            run_config=BenchmarkRunConfig(stage_1_time_limit=2.0, run_stage_2=False),
            output_path=output_path,
            resume=True,
        )


def test_main_summary_table_separates_proximity_and_high_load_penalties() -> None:
    records = [
        _make_record(
            base_seed=42,
            weight=500.0,
            proximity_penalty=110.0,
            high_load_penalty=15.0,
        ),
        _make_record(
            base_seed=43,
            weight=500.0,
            proximity_penalty=120.0,
            high_load_penalty=5.0,
        ),
    ]
    table = aggregate_benchmark_records(records)
    assert len(table.rows) == 1
    row = table.rows[0]
    assert row.penalty_mean == pytest.approx(125.0)
    assert row.proximity_penalty_mean == pytest.approx(115.0)
    assert row.high_load_penalty_mean == pytest.approx(10.0)

    markdown = render_markdown_table(table, include_baseline=False)
    assert "Prox Mean ± Std" in markdown
    assert "HLP Mean" in markdown
    assert "115.00" in markdown
    assert "10.00" in markdown

    csv_rows = list(csv.DictReader(io.StringIO(render_csv_table(table, include_baseline=False))))
    assert float(csv_rows[0]["proximity_penalty_mean"]) == pytest.approx(115.0)
    assert float(csv_rows[0]["high_load_penalty_mean"]) == pytest.approx(10.0)

    # Legacy HLP>0 records without breakdown fields must not conflate total penalty with F_prox.
    legacy_hlp = _make_record(
        base_seed=44,
        weight=500.0,
        total_penalty=130.0,
        include_breakdown=False,
    )
    legacy_table = aggregate_benchmark_records([legacy_hlp])
    assert legacy_table.rows[0].penalty_mean == pytest.approx(130.0)
    assert legacy_table.rows[0].proximity_penalty_mean is None
    assert legacy_table.rows[0].high_load_penalty_mean is None


def test_high_load_penalty_sensitivity_table_renderers_and_cli_and_plots(tmp_path: Path) -> None:
    records = [
        # Weight sweep at theta=0.8
        _make_record(
            algorithm_name="DSATUR+SA",
            base_seed=42,
            weight=0.0,
            threshold=0.8,
            proximity_penalty=100.0,
            high_load_penalty=0.0,
            stage_2_found=False,
        ),
        _make_record(
            algorithm_name="DSATUR+SA",
            base_seed=43,
            weight=0.0,
            threshold=0.8,
            proximity_penalty=100.0,
            high_load_penalty=0.0,
            stage_2_found=True,
        ),
        _make_record(
            algorithm_name="DSATUR+SA",
            base_seed=42,
            weight=500.0,
            threshold=0.8,
            proximity_penalty=105.0,
            high_load_penalty=12.0,
            stage_2_found=True,
        ),
        _make_record(
            algorithm_name="DSATUR+SA",
            base_seed=43,
            weight=500.0,
            threshold=0.8,
            proximity_penalty=105.0,
            high_load_penalty=8.0,
            stage_2_found=True,
        ),
        # Threshold sweep at w=500
        _make_record(
            algorithm_name="DSATUR+SA",
            base_seed=42,
            weight=500.0,
            threshold=0.7,
            proximity_penalty=110.0,
            high_load_penalty=20.0,
            stage_2_found=True,
        ),
        _make_record(
            algorithm_name="DSATUR+SA",
            base_seed=42,
            weight=500.0,
            threshold=0.9,
            proximity_penalty=102.0,
            high_load_penalty=2.0,
            stage_2_found=False,
        ),
    ]

    table = build_high_load_penalty_sensitivity_table(records)
    assert table.has_multiple_dimensions is True
    weight_rows = [row for row in table.rows if row.sweep_dimension == "weight"]
    threshold_rows = [row for row in table.rows if row.sweep_dimension == "threshold"]
    assert [row.high_load_penalty_weight for row in weight_rows] == [0.0, 500.0]
    assert [row.high_load_threshold for row in threshold_rows] == [0.7, 0.8, 0.9]

    weight_500_row = weight_rows[1]
    assert weight_500_row.proximity_penalty_mean == pytest.approx(105.0)
    assert weight_500_row.high_load_penalty_mean == pytest.approx(10.0)
    assert weight_500_row.total_penalty_mean == pytest.approx(115.0)
    assert weight_500_row.stage_2_feasibility_percent == pytest.approx(100.0)
    assert weight_500_row.proximity_tradeoff_percent_vs_zero == pytest.approx(5.0)

    markdown = render_high_load_penalty_sensitivity_markdown(table)
    assert "Proximity Penalty" in markdown
    assert "High-Load Penalty" in markdown
    assert "+5.00%" in markdown

    csv_rows = list(csv.DictReader(io.StringIO(render_high_load_penalty_sensitivity_csv(table))))
    assert len(csv_rows) == 5

    latex = render_high_load_penalty_sensitivity_latex(
        table,
        options=LatexTableOptions(caption="HLP Sensitivity", label="tab:hlp_sensitivity"),
    )
    assert r"\label{tab:hlp_sensitivity}" in latex
    assert r"Proximity Penalty ($F_{\text{prox}}$)" in latex
    assert r"High-Load Penalty ($F_{\text{hlp}}$)" in latex

    store_path = tmp_path / "hlp_sweep.jsonl"
    store = BenchmarkStore(store_path)
    for record in records:
        store.append(record)

    markdown_output = tmp_path / "hlp.md"
    cli_table = run_tables_cli(
        [
            str(store_path),
            "--high-load-penalty-sensitivity",
            "--markdown-output",
            str(markdown_output),
        ]
    )
    assert cli_table == table
    assert markdown_output.exists()

    figure_directory = tmp_path / "figures"
    written_plots = generate_high_load_penalty_sensitivity_plots(
        records,
        options=PlotOptions(output_directory=figure_directory, formats=("png", "pdf")),
    )
    assert len(written_plots) == 2
    assert all(path.exists() and path.stat().st_size > 0 for path in written_plots)

    cli_plots = run_plots_cli(
        [
            str(store_path),
            "--high-load-penalty-sensitivity",
            "--output-dir",
            str(tmp_path / "cli_figures"),
            "--formats",
            "png",
        ]
    )
    assert len(cli_plots) == 1
    assert cli_plots[0].exists()
