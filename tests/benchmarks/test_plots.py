"""Tests for anytime convergence curve alignment, plotting, and benchmarks.plots CLI."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import benchmarks
from benchmarks.plot_data import (
    TracePoint,
    build_plot_data,
    evaluate_step_trace,
    extract_seed_trace,
)
from benchmarks.plots import (
    PlotOptions,
    generate_plots,
    main,
    render_boxplot_figure,
    render_convergence_figure,
    render_stage_2_figure,
    run_plots_cli,
)
from benchmarks.store import BenchmarkRecord, BenchmarkStore


def _make_record(
    *,
    instance_name: str = "UET_242_1",
    algorithm_name: str = "DSATUR",
    base_seed: int = 42,
    stage_1_found: bool = True,
    stage_1_penalty: float | None = 100.0,
    stage_1_time: float = 1.0,
    history: list[dict[str, float]] | None = None,
    run_stage_2: bool = True,
    stage_2_found: bool | None = True,
    stage_2_status: str = "OPTIMAL",
    room_count: int = 10,
    extra_locations: int = 0,
    unused_capacity: int = 25,
    stage_2_time: float = 0.2,
    baseline: dict[str, Any] | None = None,
    evaluation_params: dict[str, Any] | None = None,
) -> BenchmarkRecord:
    stage_2_payload: dict[str, Any] | None
    if not run_stage_2 or stage_2_found is None:
        stage_2_payload = None
    elif stage_2_found:
        stage_2_payload = {
            "found": True,
            "status": stage_2_status,
            "room_count": room_count,
            "extra_locations": extra_locations,
            "unused_capacity": unused_capacity,
            "elapsed_seconds": stage_2_time,
            "rooms_by_section": [[0]],
        }
    else:
        stage_2_payload = {
            "found": False,
            "status": stage_2_status,
            "room_count": 0,
            "extra_locations": 0,
            "unused_capacity": 0,
            "elapsed_seconds": stage_2_time,
        }

    return BenchmarkRecord(
        git_commit="abc1234",
        timestamp="2026-12-14T00:00:00+00:00",
        instance_name=instance_name,
        dataset_metadata={"dataset": instance_name},
        baseline=baseline,
        algorithm={
            "name": algorithm_name,
            "constructor": {"type": "DsaturConstruction", "params": {"max_retries": 0}},
            "improver": None,
            "stage_1a_time_fraction": None,
        },
        evaluation_params=(
            evaluation_params
            if evaluation_params is not None
            else {
                "penalty_decay_base": 2.0,
                "max_penalty_days": None,
                "high_load_penalty_weight": 0.0,
                "high_load_threshold": 0.8,
            }
        ),
        room_params={"slot_time_limit": 5.0, "num_workers": 1} if run_stage_2 else None,
        base_seed=base_seed,
        budget={
            "stage_1_time_limit": 10.0,
            "stage_1a_time_fraction": None,
            "run_stage_2": run_stage_2,
            "enforce_single_thread": True,
        },
        stage_1={
            "found": stage_1_found,
            "schedule": [0] if stage_1_found else [],
            "penalty": stage_1_penalty,
            "elapsed_seconds": stage_1_time,
            "iterations": 10,
            "stopped_early": False,
            "history": history if history is not None else [],
        },
        stage_2=stage_2_payload,
    )


def test_step_trace_extraction_and_right_continuous_interpolation():
    # Infeasible record yields an empty trace.
    infeasible = _make_record(stage_1_found=False, stage_1_penalty=None, history=[])
    assert extract_seed_trace(infeasible) == ()

    # Duplicate timestamps keep minimum penalty and enforce non-increasing incumbent envelope.
    noisy_record = _make_record(
        stage_1_penalty=75.0,
        stage_1_time=3.0,
        history=[
            {"elapsed_seconds": 0.5, "penalty": 120.0},
            {"elapsed_seconds": 0.5, "penalty": 110.0},
            {"elapsed_seconds": 1.0, "penalty": 115.0},  # worse than 110.0 -> ignored
            {"elapsed_seconds": 2.0, "penalty": 80.0},
        ],
    )
    trace = extract_seed_trace(noisy_record)
    assert trace == (
        TracePoint(elapsed_seconds=0.5, penalty=110.0),
        TracePoint(elapsed_seconds=2.0, penalty=80.0),
        TracePoint(elapsed_seconds=3.0, penalty=75.0),
    )

    evaluated = evaluate_step_trace(trace, [0.0, 0.49, 0.5, 1.5, 2.0, 2.99, 3.0, 5.0])
    assert evaluated == (None, None, 110.0, 110.0, 80.0, 80.0, 75.0, 75.0)


def test_build_plot_data_aligns_differing_first_feasible_times_and_log_grid():
    records = [
        _make_record(
            algorithm_name="DSATUR+TS",
            base_seed=1,
            stage_1_penalty=100.0,
            stage_1_time=3.0,
            history=[
                {"elapsed_seconds": 0.0, "penalty": 120.0},
                {"elapsed_seconds": 2.0, "penalty": 100.0},
            ],
        ),
        _make_record(
            algorithm_name="DSATUR+TS",
            base_seed=2,
            stage_1_penalty=80.0,
            stage_1_time=3.0,
            history=[
                {"elapsed_seconds": 1.0, "penalty": 80.0},
            ],
        ),
        _make_record(
            algorithm_name="ACO",
            base_seed=1,
            stage_1_found=False,
            stage_1_penalty=None,
            stage_1_time=3.0,
            history=[],
        ),
    ]

    linear_instances = build_plot_data(records, log_x=False, grid_size=4)
    assert len(linear_instances) == 1
    instance_data = linear_instances[0]
    assert instance_data.instance_name == "UET_242_1"
    assert [curve.algorithm_name for curve in instance_data.convergence_curves] == [
        "DSATUR+TS",
        "ACO",
    ]

    tabu_curve, aco_curve = instance_data.convergence_curves
    # At t = 0.0: only seed 1 is active (120.0); at t = 1.0: both active (mean=100, std=sqrt(800));
    # at t = 2.0: both active (mean=90, std=sqrt(200)).
    index_at_0 = tabu_curve.times.index(0.0)
    index_at_1 = tabu_curve.times.index(1.0)
    index_at_2 = tabu_curve.times.index(2.0)

    assert tabu_curve.active_feasible_counts[index_at_0] == 1
    assert tabu_curve.means[index_at_0] == pytest.approx(120.0)
    assert tabu_curve.standard_deviations[index_at_0] == pytest.approx(0.0)

    assert tabu_curve.active_feasible_counts[index_at_1] == 2
    assert tabu_curve.means[index_at_1] == pytest.approx(100.0)
    assert tabu_curve.standard_deviations[index_at_1] == pytest.approx(math.sqrt(800.0))

    assert tabu_curve.active_feasible_counts[index_at_2] == 2
    assert tabu_curve.means[index_at_2] == pytest.approx(90.0)
    assert tabu_curve.standard_deviations[index_at_2] == pytest.approx(math.sqrt(200.0))

    assert all(math.isfinite(value) for value in tabu_curve.means)
    assert all(math.isfinite(value) for value in tabu_curve.standard_deviations)
    assert aco_curve.times == ()
    assert aco_curve.means == ()

    # Distributions match final feasible penalties in canonical order.
    assert [group.algorithm_name for group in instance_data.distributions] == ["DSATUR+TS", "ACO"]
    assert instance_data.distributions[0].feasible_penalties == (100.0, 80.0)
    assert instance_data.distributions[1].feasible_penalties == ()

    # Log-scale time grid contains strictly positive timestamps even when history starts at 0.0.
    log_instances = build_plot_data(records, log_x=True, grid_size=10)
    log_tabu = log_instances[0].convergence_curves[0]
    assert log_tabu.times
    assert all(time_value > 0.0 for time_value in log_tabu.times)
    assert log_tabu.means[0] == pytest.approx(120.0)


def _assert_valid_png_and_pdf(png_path: Path, pdf_path: Path) -> None:
    png_bytes = png_path.read_bytes()
    pdf_bytes = pdf_path.read_bytes()
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(png_bytes) > 1000
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 1000


def test_render_and_save_all_figure_types_including_infeasible_and_skipped_stage2(tmp_path: Path):
    baseline = {
        "proximity_penalty": 200.0,
        "high_load_penalty": 100.0,
        "total_penalty": 300.0,
        "stage1_feasible": True,
        "room_count": 20,
        "shared_room_conflicts": 2,
        "extra_locations": 1,
        "unused_capacity": 40,
    }
    records = [
        _make_record(
            instance_name="UET_242_1",
            algorithm_name="DSATUR",
            base_seed=1,
            stage_1_penalty=140.0,
            stage_1_time=1.0,
            history=[{"elapsed_seconds": 0.0, "penalty": 140.0}],
            room_count=16,
            extra_locations=0,
            unused_capacity=30,
            baseline=baseline,
        ),
        _make_record(
            instance_name="UET_242_1",
            algorithm_name="DSATUR+TS",
            base_seed=1,
            stage_1_penalty=110.0,
            stage_1_time=2.0,
            history=[
                {"elapsed_seconds": 0.0, "penalty": 135.0},
                {"elapsed_seconds": 1.0, "penalty": 110.0},
            ],
            room_count=14,
            extra_locations=0,
            unused_capacity=20,
            baseline=baseline,
        ),
        _make_record(
            instance_name="UET_242_1",
            algorithm_name="DSATUR+TS",
            base_seed=2,
            stage_1_penalty=100.0,
            stage_1_time=2.0,
            history=[
                {"elapsed_seconds": 0.5, "penalty": 120.0},
                {"elapsed_seconds": 1.5, "penalty": 100.0},
            ],
            room_count=15,
            extra_locations=1,
            unused_capacity=25,
            baseline=baseline,
        ),
        # Group with 0/N Stage-2 feasibility AND group with 0/N Stage-1 feasibility
        _make_record(
            instance_name="UET_242_1",
            algorithm_name="ACO+TS",
            base_seed=1,
            stage_1_penalty=125.0,
            stage_1_time=2.0,
            history=[{"elapsed_seconds": 0.2, "penalty": 125.0}],
            run_stage_2=True,
            stage_2_found=False,
            stage_2_status="INFEASIBLE",
            baseline=baseline,
        ),
        _make_record(
            instance_name="UET_242_1",
            algorithm_name="ACO+GD",
            base_seed=1,
            stage_1_found=False,
            stage_1_penalty=None,
            stage_1_time=2.0,
            history=[],
            run_stage_2=True,
            stage_2_found=None,
            baseline=baseline,
        ),
    ]

    plot_data = build_plot_data(records, log_x=True)[0]
    convergence_no_baseline = render_convergence_figure(plot_data, log_x=True, show_baseline=False)
    convergence_with_baseline = render_convergence_figure(plot_data, log_x=True, show_baseline=True)
    boxplot_figure = render_boxplot_figure(plot_data, show_baseline=True)
    stage_2_figure = render_stage_2_figure(plot_data)
    assert stage_2_figure is not None

    # --show-baseline toggles horizontal baseline reference lines on convergence & boxplots.
    assert len(convergence_with_baseline.axes[0].get_lines()) > len(
        convergence_no_baseline.axes[0].get_lines()
    )
    assert "Stage-1 Penalty" in convergence_no_baseline.axes[0].get_ylabel()
    assert boxplot_figure.axes[0].get_ylabel() == "Stage-1 Penalty"
    # Boxplot annotates infeasible groups with exact run denominator, not hardcoded "0/N".
    boxplot_texts = [text.get_text() for text in boxplot_figure.axes[0].texts]
    assert "0/1\nInfeasible" in boxplot_texts
    assert all("0/N" not in text for text in boxplot_texts)

    # All 3 panels annotate 0/N Stage-2 infeasible algorithms at 4% of each panel's final ylim.
    for axis in stage_2_figure.axes:
        axis_texts = [text.get_text() for text in axis.texts]
        assert axis_texts.count("0%\nInfeasible") == 2
        infeasible_y_values = [
            text.get_position()[1] for text in axis.texts if text.get_text() == "0%\nInfeasible"
        ]
        _, y_upper = axis.get_ylim()
        assert all(y_value == pytest.approx(0.04 * y_upper) for y_value in infeasible_y_values)

    # Save all 3 figure types in both PNG and PDF formats headlessly.
    figures_directory = tmp_path / "figures"
    written_paths = generate_plots(
        records,
        options=PlotOptions(
            output_directory=figures_directory,
            formats=("png", "pdf"),
            figures=("convergence", "boxplot", "stage2"),
            log_x=True,
            show_baseline=True,
            dpi=150,
            prefix="thesis",
        ),
    )
    assert len(written_paths) == 6
    _assert_valid_png_and_pdf(
        figures_directory / "thesis_UET_242_1_convergence.png",
        figures_directory / "thesis_UET_242_1_convergence.pdf",
    )
    _assert_valid_png_and_pdf(
        figures_directory / "thesis_UET_242_1_boxplot.png",
        figures_directory / "thesis_UET_242_1_boxplot.pdf",
    )
    _assert_valid_png_and_pdf(
        figures_directory / "thesis_UET_242_1_stage2.png",
        figures_directory / "thesis_UET_242_1_stage2.pdf",
    )

    # Stage-2-disabled records skip Stage-2 figures cleanly without error.
    stage_1_only_records = [
        _make_record(
            instance_name="UET_242_1",
            algorithm_name="DSATUR",
            base_seed=1,
            stage_1_penalty=140.0,
            history=[{"elapsed_seconds": 0.0, "penalty": 140.0}],
            run_stage_2=False,
        )
    ]
    stage_1_only_data = build_plot_data(stage_1_only_records)[0]
    assert render_stage_2_figure(stage_1_only_data) is None
    skipped_paths = generate_plots(
        stage_1_only_records,
        options=PlotOptions(
            output_directory=tmp_path / "stage1_only",
            formats=("png",),
            figures=("convergence", "boxplot", "stage2"),
        ),
    )
    assert [path.name for path in skipped_paths] == [
        "UET_242_1_convergence.png",
        "UET_242_1_boxplot.png",
    ]


def test_plots_cli_labeled_inputs_filtering_errors_and_module_entrypoint(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
):
    repo_root = Path(__file__).resolve().parents[2]
    high_load_baseline = {
        "proximity_penalty": 200.0,
        "high_load_penalty": 300.0,
        "total_penalty": 500.0,
        "stage1_feasible": True,
        "room_count": 18,
        "shared_room_conflicts": 4,
        "extra_locations": 2,
        "unused_capacity": 45,
    }
    no_high_load_baseline = {
        "proximity_penalty": 200.0,
        "high_load_penalty": 0.0,
        "total_penalty": 200.0,
        "stage1_feasible": True,
        "room_count": 18,
        "shared_room_conflicts": 4,
        "extra_locations": 2,
        "unused_capacity": 45,
    }

    first_store = BenchmarkStore(tmp_path / "high_load.jsonl")
    second_store = BenchmarkStore(tmp_path / "no_high_load.jsonl")
    for algorithm_name, penalty in (("DSATUR", 450.0), ("DSATUR+TS", 320.0), ("ACO+TS", 340.0)):
        first_store.append(
            _make_record(
                instance_name="UET_242_2",
                algorithm_name=algorithm_name,
                base_seed=1,
                stage_1_penalty=penalty,
                stage_1_time=3.0,
                history=[
                    {"elapsed_seconds": 0.0, "penalty": penalty + 40.0},
                    {"elapsed_seconds": 2.0, "penalty": penalty},
                ],
                room_count=16,
                extra_locations=1,
                unused_capacity=30,
                baseline=high_load_baseline,
                evaluation_params={
                    "penalty_decay_base": 2.0,
                    "max_penalty_days": None,
                    "high_load_penalty_weight": 500.0,
                    "high_load_threshold": 0.8,
                },
            )
        )
    second_store.append(
        _make_record(
            instance_name="UET_242_2",
            algorithm_name="DSATUR+TS",
            base_seed=1,
            stage_1_penalty=180.0,
            stage_1_time=3.0,
            history=[
                {"elapsed_seconds": 0.0, "penalty": 210.0},
                {"elapsed_seconds": 1.5, "penalty": 180.0},
            ],
            stage_2_found=False,
            stage_2_status="INFEASIBLE",
            baseline=no_high_load_baseline,
        )
    )

    output_directory = tmp_path / "cli_plots"
    written = run_plots_cli(
        [
            f"HLP=500={first_store.path}",
            f"HLP=0={second_store.path}",
            "--algorithms",
            "DSATUR+TS,ACO+TS",
            "--output-dir",
            str(output_directory),
            "--formats",
            "png,pdf",
            "--figures",
            "convergence,boxplot,stage2",
            "--log-x",
            "--show-baseline",
            "--dpi",
            "120",
        ]
    )
    assert len(written) == 6
    _assert_valid_png_and_pdf(
        output_directory / "UET_242_2_convergence.png",
        output_directory / "UET_242_2_convergence.pdf",
    )
    _assert_valid_png_and_pdf(
        output_directory / "UET_242_2_boxplot.png",
        output_directory / "UET_242_2_boxplot.pdf",
    )
    _assert_valid_png_and_pdf(
        output_directory / "UET_242_2_stage2.png",
        output_directory / "UET_242_2_stage2.pdf",
    )

    # Validation and missing-file errors return POSIX exit code 2
    assert main([str(tmp_path / "missing.jsonl")]) == 2
    assert "Error:" in capsys.readouterr().err
    assert main([str(first_store.path), "--formats", "svg"]) == 2
    assert "Error:" in capsys.readouterr().err
    assert main([str(first_store.path), "--figures", "unknown"]) == 2
    assert "Error:" in capsys.readouterr().err
    assert main([str(first_store.path), "--dpi", "0"]) == 2
    assert "Error:" in capsys.readouterr().err

    # Package exports include plot APIs and `python -m benchmarks.plots` executes headlessly
    assert {
        "PlotOptions",
        "build_plot_data",
        "generate_plots",
        "render_boxplot_figure",
        "render_convergence_figure",
        "render_stage_2_figure",
    }.issubset(benchmarks.__all__)

    subprocess_directory = tmp_path / "subprocess_plots"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "benchmarks.plots",
            str(first_store.path),
            "--output-dir",
            str(subprocess_directory),
            "--formats",
            "png",
            "--figures",
            "convergence",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert (
        (subprocess_directory / "UET_242_2_convergence.png")
        .read_bytes()
        .startswith(b"\x89PNG\r\n\x1a\n")
    )

    # Verify benchmarks.plots and benchmarks.plot_data run cleanly without compiled `solvers`.
    solver_free = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; sys.modules['solvers'] = None; "
                "from benchmarks.plots import main; "
                f"raise SystemExit(main([{str(first_store.path)!r}, "
                f"'--output-dir', {str(tmp_path / 'solver_free')!r}, "
                "'--formats', 'png', '--figures', 'convergence']))"
            ),
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert solver_free.returncode == 0, solver_free.stderr
    assert (tmp_path / "solver_free" / "UET_242_2_convergence.png").is_file()


def test_labeled_curves_keep_distinct_visual_styles_and_reject_unlabeled_config_mixing():
    labeled_records = [
        (
            "HLP=500",
            _make_record(
                algorithm_name="DSATUR+TS",
                base_seed=1,
                stage_1_penalty=110.0,
                history=[{"elapsed_seconds": 0.1, "penalty": 110.0}],
            ),
        ),
        (
            "HLP=500",
            _make_record(
                algorithm_name="ACO+TS",
                base_seed=1,
                stage_1_penalty=105.0,
                history=[{"elapsed_seconds": 0.1, "penalty": 105.0}],
            ),
        ),
    ]
    labeled_plot_data = build_plot_data(labeled_records)[0]
    convergence_figure = render_convergence_figure(labeled_plot_data)
    plotted_lines = convergence_figure.axes[0].get_lines()
    assert len(plotted_lines) == 2
    assert plotted_lines[0].get_color() != plotted_lines[1].get_color()
    assert plotted_lines[0].get_marker() != plotted_lines[1].get_marker()

    # Unlabeled records differing in budget (e.g. 90s vs 300s) or evaluation_params across disjoint
    # algorithms without a baseline must raise ValueError cleanly.
    short_budget_record = _make_record(algorithm_name="ACO", base_seed=1, stage_1_penalty=120.0)
    long_budget_record = _make_record(algorithm_name="ACO", base_seed=2, stage_1_penalty=110.0)
    long_budget_record.budget["stage_1_time_limit"] = 300.0
    with pytest.raises(ValueError, match="Conflicting budget"):
        build_plot_data([short_budget_record, long_budget_record])

    disjoint_high_load = _make_record(
        algorithm_name="DSATUR",
        base_seed=1,
        stage_1_penalty=200.0,
        evaluation_params={
            "penalty_decay_base": 2.0,
            "max_penalty_days": None,
            "high_load_penalty_weight": 500.0,
            "high_load_threshold": 0.8,
        },
    )
    disjoint_no_high_load = _make_record(algorithm_name="ACO", base_seed=1, stage_1_penalty=150.0)
    with pytest.raises(ValueError, match="Conflicting evaluation_params"):
        build_plot_data([disjoint_high_load, disjoint_no_high_load])

    disjoint_300s = _make_record(algorithm_name="ACO", base_seed=1, stage_1_penalty=140.0)
    disjoint_300s.budget["stage_1_time_limit"] = 300.0
    with pytest.raises(ValueError, match="Conflicting budget"):
        build_plot_data([_make_record(algorithm_name="DSATUR", base_seed=1), disjoint_300s])

    # Single unlabeled suite with DSATUR+TS (stage_1a_time_fraction=None) and ACO+TS (0.3) is valid.
    aco_hybrid_record = _make_record(
        algorithm_name="ACO+TS",
        base_seed=1,
        stage_1_penalty=105.0,
        history=[{"elapsed_seconds": 0.5, "penalty": 105.0}],
    )
    aco_hybrid_record.budget["stage_1a_time_fraction"] = 0.3
    suite_plot_data = build_plot_data(
        [
            _make_record(
                algorithm_name="DSATUR+TS",
                base_seed=1,
                stage_1_penalty=115.0,
                history=[{"elapsed_seconds": 0.2, "penalty": 115.0}],
            ),
            aco_hybrid_record,
        ]
    )
    assert len(suite_plot_data[0].convergence_curves) == 2

    # Short-budget convergence curve stops at its own 90s horizon instead of stretching to 300s.
    record_90s = _make_record(
        algorithm_name="ACO",
        base_seed=1,
        stage_1_penalty=120.0,
        stage_1_time=90.0,
        history=[
            {"elapsed_seconds": 5.0, "penalty": 140.0},
            {"elapsed_seconds": 80.0, "penalty": 120.0},
        ],
    )
    record_90s.budget["stage_1_time_limit"] = 90.0
    record_300s = _make_record(
        algorithm_name="ACO",
        base_seed=1,
        stage_1_penalty=105.0,
        stage_1_time=300.0,
        history=[
            {"elapsed_seconds": 5.0, "penalty": 135.0},
            {"elapsed_seconds": 250.0, "penalty": 105.0},
        ],
    )
    record_300s.budget["stage_1_time_limit"] = 300.0
    for use_log_x in (False, True):
        budget_comparison = build_plot_data(
            [("90s", record_90s), ("300s", record_300s)],
            log_x=use_log_x,
            grid_size=20,
        )[0]
        curve_90s, curve_300s = budget_comparison.convergence_curves
        assert curve_90s.times[-1] == pytest.approx(90.0)
        assert curve_300s.times[-1] == pytest.approx(300.0)


def test_stage2_figure_deduplicates_identical_baselines_and_formats_infeasible_denominator():
    high_load_baseline = {
        "proximity_penalty": 200.0,
        "high_load_penalty": 300.0,
        "total_penalty": 500.0,
        "stage1_feasible": True,
        "room_count": 18,
        "shared_room_conflicts": 4,
        "extra_locations": 2,
        "unused_capacity": 45,
    }
    no_high_load_baseline = {
        "proximity_penalty": 200.0,
        "high_load_penalty": 0.0,
        "total_penalty": 200.0,
        "stage1_feasible": True,
        "room_count": 18,
        "shared_room_conflicts": 4,
        "extra_locations": 2,
        "unused_capacity": 45,
    }
    ablation_records = [
        (
            "HLP=500",
            _make_record(
                instance_name="UET_242_2",
                algorithm_name="DSATUR+TS",
                base_seed=1,
                stage_1_penalty=320.0,
                baseline=high_load_baseline,
                evaluation_params={
                    "penalty_decay_base": 2.0,
                    "max_penalty_days": None,
                    "high_load_penalty_weight": 500.0,
                    "high_load_threshold": 0.8,
                },
            ),
        ),
        (
            "HLP=0",
            _make_record(
                instance_name="UET_242_2",
                algorithm_name="DSATUR+TS",
                base_seed=1,
                stage_1_penalty=180.0,
                baseline=no_high_load_baseline,
            ),
        ),
        (
            "HLP=0",
            _make_record(
                instance_name="UET_242_2",
                algorithm_name="ACO",
                base_seed=1,
                stage_1_found=False,
                stage_1_penalty=None,
                baseline=no_high_load_baseline,
            ),
        ),
        (
            "HLP=0",
            _make_record(
                instance_name="UET_242_2",
                algorithm_name="ACO",
                base_seed=2,
                stage_1_found=False,
                stage_1_penalty=None,
                baseline=no_high_load_baseline,
            ),
        ),
    ]
    ablation_data = build_plot_data(ablation_records)[0]
    stage_2_figure = render_stage_2_figure(ablation_data)
    assert stage_2_figure is not None
    tick_labels = [tick.get_text() for tick in stage_2_figure.axes[-1].get_xticklabels()]
    assert tick_labels.count("Official UET") == 1
    assert not any(label.startswith("Official UET (") for label in tick_labels)

    boxplot_figure = render_boxplot_figure(ablation_data)
    boxplot_texts = [text.get_text() for text in boxplot_figure.axes[0].texts]
    assert "0/2\nInfeasible" in boxplot_texts
