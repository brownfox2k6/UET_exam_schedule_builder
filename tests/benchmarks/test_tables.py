"""Tests for the thesis summary table aggregator and Markdown, CSV, and LaTeX exporters."""

from __future__ import annotations

import csv
import io
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import benchmarks
from benchmarks.catalog import STANDARD_ALGORITHM_NAMES
from benchmarks.store import BenchmarkRecord, BenchmarkStore
from benchmarks.table_renderers import (
    LatexTableOptions,
    escape_latex,
    render_csv_table,
    render_latex_table,
    render_markdown_table,
)
from benchmarks.tables import (
    TableInput,
    aggregate_benchmark_records,
    load_labeled_records,
    main,
    parse_input_specification,
    run_tables_cli,
)


def _make_record(
    *,
    instance_name: str = "UET_242_1",
    algorithm_name: str = "DSATUR",
    base_seed: int = 42,
    stage_1_found: bool = True,
    stage_1_penalty: float | None = 100.0,
    stage_1_time: float = 0.5,
    run_stage_2: bool = True,
    stage_2_found: bool | None = True,
    stage_2_status: str = "OPTIMAL",
    room_count: int = 10,
    extra_campuses: int = 0,
    unused_capacity: int = 25,
    stage_2_time: float = 0.2,
    non_empty_slot_count: int | None = None,
    optimal_slot_count: int | None = None,
    suboptimal_slot_count: int | None = None,
    max_slot_elapsed_seconds: float | None = None,
    total_objective_gap: float | None = None,
    max_slot_relative_gap: float | None = None,
    baseline: dict[str, Any] | None = None,
    evaluation_params: dict[str, Any] | None = None,
) -> BenchmarkRecord:
    stage_2_payload: dict[str, Any] | None
    if not run_stage_2 or stage_2_found is None:
        stage_2_payload = None
    elif stage_2_found:
        stage_2_payload = {
            "is_found": True,
            "status": stage_2_status,
            "room_count": room_count,
            "extra_campuses": extra_campuses,
            "unused_capacity": unused_capacity,
            "elapsed_seconds": stage_2_time,
            "rooms_by_section": [[0]],
        }
        optional_telemetry: dict[str, int | float | None] = {
            "non_empty_slot_count": non_empty_slot_count,
            "optimal_slot_count": optimal_slot_count,
            "suboptimal_slot_count": suboptimal_slot_count,
            "max_slot_elapsed_seconds": max_slot_elapsed_seconds,
            "total_objective_gap": total_objective_gap,
            "max_slot_relative_gap": max_slot_relative_gap,
        }
        stage_2_payload.update(
            {key: value for key, value in optional_telemetry.items() if value is not None}
        )
    else:
        stage_2_payload = {
            "is_found": False,
            "status": stage_2_status,
            "room_count": 0,
            "extra_campuses": 0,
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
            "is_found": stage_1_found,
            "schedule": [0] if stage_1_found else [],
            "penalty": stage_1_penalty,
            "elapsed_seconds": stage_1_time,
            "iterations": 10,
            "is_stopped_early": False,
            "history": [],
        },
        stage_2=stage_2_payload,
    )


def test_parse_input_specification_handles_labeled_and_unlabeled_paths(tmp_path: Path):
    existing_file = tmp_path / "run=with=equals.jsonl"
    existing_file.write_text("", encoding="utf-8")
    equals_target_file = tmp_path / "run_hlp=500.jsonl"
    equals_target_file.write_text("", encoding="utf-8")

    assert parse_input_specification(str(existing_file)) == TableInput(
        path=existing_file, label=None
    )
    assert parse_input_specification(f"HLP=500={equals_target_file}") == TableInput(
        path=equals_target_file, label="HLP=500"
    )
    assert parse_input_specification("results/main.jsonl") == TableInput(
        path=Path("results/main.jsonl"), label=None
    )
    assert parse_input_specification("HLP=500=results/main.jsonl") == TableInput(
        path=Path("results/main.jsonl"), label="HLP=500"
    )
    assert parse_input_specification("f=0.5=results/hybrid.jsonl") == TableInput(
        path=Path("results/hybrid.jsonl"), label="f=0.5"
    )

    for invalid_specification in (
        "",
        "   ",
        "=results/a.jsonl",
        "label=",
        "  =results/a.jsonl",
    ):
        with pytest.raises(ValueError, match="input specification"):
            parse_input_specification(invalid_specification)


def test_aggregate_benchmark_records_math_canonical_order_and_best_highlighting():
    # Intentionally feed records in reverse order of STANDARD_ALGORITHM_NAMES.
    records = [
        _make_record(
            algorithm_name="ACO+GD",
            base_seed=1,
            stage_1_penalty=110.0,
            stage_1_time=1.0,
            room_count=11,
            extra_campuses=1,
            unused_capacity=30,
            stage_2_time=0.4,
            stage_2_status="FEASIBLE",
        ),
        _make_record(
            algorithm_name="ACO+GD",
            base_seed=2,
            stage_1_penalty=130.0,
            stage_1_time=3.0,
            room_count=13,
            extra_campuses=3,
            unused_capacity=50,
            stage_2_time=0.6,
            stage_2_status="OPTIMAL",
        ),
        _make_record(
            algorithm_name="DSATUR",
            base_seed=1,
            stage_1_penalty=140.0,
            stage_1_time=0.2,
            room_count=12,
            extra_campuses=0,
            unused_capacity=20,
            stage_2_time=0.1,
        ),
        _make_record(
            algorithm_name="DSATUR+TS",
            base_seed=1,
            stage_1_penalty=100.0,
            stage_1_time=1.0,
            room_count=10,
            extra_campuses=0,
            unused_capacity=10,
            stage_2_time=0.2,
        ),
        _make_record(
            algorithm_name="DSATUR+TS",
            base_seed=2,
            stage_1_penalty=104.0,
            stage_1_time=2.0,
            room_count=10,
            extra_campuses=2,
            unused_capacity=14,
            stage_2_time=0.4,
        ),
        _make_record(
            algorithm_name="DSATUR+TS",
            base_seed=3,
            stage_1_penalty=126.0,
            stage_1_time=3.0,
            room_count=11,
            extra_campuses=1,
            unused_capacity=18,
            stage_2_time=0.6,
        ),
    ]

    table = aggregate_benchmark_records(records)
    assert table.has_series_labels is False
    assert table.baselines == ()
    assert [row.algorithm_name for row in table.rows] == [
        "DSATUR",
        "DSATUR+TS",
        "ACO+GD",
    ]

    # Check canonical order matches STANDARD_ALGORITHM_NAMES relative order.
    indices = [STANDARD_ALGORITHM_NAMES.index(row.algorithm_name) for row in table.rows]
    assert indices == sorted(indices)

    dsatur_row, tabu_row, hybrid_row = table.rows

    # Single feasible run has sample standard deviation == 0.0.
    assert dsatur_row.total_runs == 1
    assert dsatur_row.stage_1_feasible_runs == 1
    assert dsatur_row.penalty_standard_deviation == 0.0
    assert dsatur_row.is_best_penalty is False
    assert dsatur_row.is_best_mean is False

    # Tabu: penalties [100, 104, 126] -> best=100, mean=110, median=104, sample std=sqrt(196)=14.0
    assert tabu_row.total_runs == 3
    assert tabu_row.stage_1_feasible_runs == 3
    assert tabu_row.penalty_best == pytest.approx(100.0)
    assert tabu_row.penalty_mean == pytest.approx(110.0)
    assert tabu_row.penalty_median == pytest.approx(104.0)
    assert tabu_row.penalty_standard_deviation == pytest.approx(14.0)
    assert tabu_row.stage_2_feasible_runs == 3
    assert tabu_row.stage_2_optimal_runs == 3
    assert tabu_row.room_count_mean == pytest.approx(31.0 / 3.0)
    assert tabu_row.extra_campuses_mean == pytest.approx(1.0)
    assert tabu_row.unused_capacity_mean == pytest.approx(14.0)
    assert tabu_row.stage_1_time_mean == pytest.approx(2.0)
    assert tabu_row.stage_2_time_mean == pytest.approx(0.4)
    assert dsatur_row.mean_gap_percent == pytest.approx(0.0)
    assert dsatur_row.best_gap_percent == pytest.approx(0.0)
    assert dsatur_row.room_count_gap_percent == pytest.approx(0.0)
    assert dsatur_row.extra_campuses_gap_percent is None
    assert dsatur_row.unused_capacity_gap_percent == pytest.approx(0.0)
    assert tabu_row.mean_gap_percent == pytest.approx((110.0 - 140.0) / 140.0 * 100.0)
    assert tabu_row.best_gap_percent == pytest.approx((100.0 - 140.0) / 140.0 * 100.0)
    assert tabu_row.room_count_gap_percent == pytest.approx(((31.0 / 3.0) - 12.0) / 12.0 * 100.0)
    assert tabu_row.extra_campuses_gap_percent is None
    assert tabu_row.unused_capacity_gap_percent == pytest.approx((14.0 - 20.0) / 20.0 * 100.0)
    assert tabu_row.is_best_penalty is True
    assert tabu_row.is_best_mean is True

    # ACO+GD: penalties [110, 130] -> best=110, mean=120
    assert hybrid_row.stage_2_optimal_runs == 1
    assert hybrid_row.is_best_penalty is False
    assert hybrid_row.is_best_mean is False


def test_aggregate_preserves_canonical_order_for_all_standard_algorithms():
    reversed_records = [
        _make_record(
            algorithm_name=algorithm_name,
            base_seed=1,
            stage_1_penalty=float(100 + index),
        )
        for index, algorithm_name in reversed(list(enumerate(STANDARD_ALGORITHM_NAMES)))
    ]

    table = aggregate_benchmark_records(reversed_records)
    assert tuple(row.algorithm_name for row in table.rows) == STANDARD_ALGORITHM_NAMES
    assert len(table.rows) == 13


def test_aggregate_handles_partial_and_zero_feasible_and_skipped_stage2():
    records = [
        # 1/2 Stage-1 feasible, 0/2 Stage-2 feasible (Stage-2 attempted once and failed)
        _make_record(
            algorithm_name="DSATUR",
            base_seed=1,
            stage_1_found=False,
            stage_1_penalty=None,
            stage_1_time=0.5,
            run_stage_2=True,
            stage_2_found=None,
        ),
        _make_record(
            algorithm_name="DSATUR",
            base_seed=2,
            stage_1_found=True,
            stage_1_penalty=200.0,
            stage_1_time=0.7,
            run_stage_2=True,
            stage_2_found=False,
            stage_2_status="INFEASIBLE",
            stage_2_time=0.3,
        ),
        # 0/2 Stage-1 feasible
        _make_record(
            algorithm_name="ACO",
            base_seed=1,
            stage_1_found=False,
            stage_1_penalty=None,
            stage_1_time=1.0,
            run_stage_2=True,
            stage_2_found=None,
        ),
        _make_record(
            algorithm_name="ACO",
            base_seed=2,
            stage_1_found=False,
            stage_1_penalty=None,
            stage_1_time=3.0,
            run_stage_2=True,
            stage_2_found=None,
        ),
    ]
    # Stage-2 disabled (--skip-stage2) and zero-baseline guard
    skipped_stage_2_record = _make_record(
        algorithm_name="DSATUR+LS",
        base_seed=1,
        stage_1_found=True,
        stage_1_penalty=180.0,
        stage_1_time=0.4,
        run_stage_2=False,
        baseline={
            "proximity_penalty": 0.0,
            "high_load_penalty": 0.0,
            "total_penalty": 0.0,
            "stage1_feasible": True,
            "room_count": None,
            "shared_room_conflicts": None,
            "extra_campuses": None,
            "unused_capacity": None,
        },
    )

    table = aggregate_benchmark_records(records)
    dsatur_row, ant_colony_row = table.rows
    skipped_table = aggregate_benchmark_records([skipped_stage_2_record])
    local_search_row = skipped_table.rows[0]

    with pytest.raises(ValueError, match="Conflicting budget"):
        aggregate_benchmark_records([records[0], skipped_stage_2_record])

    assert dsatur_row.total_runs == 2
    assert dsatur_row.stage_1_feasible_runs == 1
    assert dsatur_row.penalty_best == pytest.approx(200.0)
    assert dsatur_row.penalty_mean == pytest.approx(200.0)
    assert dsatur_row.penalty_standard_deviation == pytest.approx(0.0)
    assert dsatur_row.stage_2_enabled is True
    assert dsatur_row.stage_2_feasible_runs == 0
    assert dsatur_row.room_count_mean is None
    assert dsatur_row.extra_campuses_mean is None
    assert dsatur_row.unused_capacity_mean is None
    assert dsatur_row.stage_2_time_mean == pytest.approx(0.3)

    assert local_search_row.stage_2_enabled is False
    assert local_search_row.stage_2_feasible_runs == 0
    assert local_search_row.room_count_mean is None
    assert local_search_row.stage_2_time_mean is None
    # Zero baseline total_penalty safely leaves relative gaps as None (no ZeroDivisionError).
    assert local_search_row.baseline_total_penalty == pytest.approx(0.0)
    assert local_search_row.mean_gap_percent is None
    assert local_search_row.best_gap_percent is None

    assert ant_colony_row.total_runs == 2
    assert ant_colony_row.stage_1_feasible_runs == 0
    assert ant_colony_row.penalty_best is None
    assert ant_colony_row.penalty_mean is None
    assert ant_colony_row.penalty_standard_deviation is None
    assert ant_colony_row.penalty_median is None
    assert ant_colony_row.stage_1_time_mean == pytest.approx(2.0)
    assert ant_colony_row.stage_2_time_mean is None


def test_labeled_ablation_uses_matching_objective_baseline_and_highlights_per_objective(
    tmp_path: Path,
):
    high_load_params = {
        "penalty_decay_base": 2.0,
        "max_penalty_days": None,
        "high_load_penalty_weight": 500.0,
        "high_load_threshold": 0.8,
    }
    no_high_load_params = {
        "penalty_decay_base": 2.0,
        "max_penalty_days": None,
        "high_load_penalty_weight": 0.0,
        "high_load_threshold": 0.8,
    }
    high_load_baseline = {
        "proximity_penalty": 2000.0,
        "high_load_penalty": 3000.0,
        "total_penalty": 5000.0,
        "stage1_feasible": True,
        "room_count": 137,
        "shared_room_conflicts": 6,
        "extra_campuses": 2,
        "unused_capacity": 1192,
    }
    no_high_load_baseline = {
        "proximity_penalty": 2000.0,
        "high_load_penalty": 0.0,
        "total_penalty": 2000.0,
        "stage1_feasible": True,
        "room_count": 137,
        "shared_room_conflicts": 6,
        "extra_campuses": 2,
        "unused_capacity": 1192,
    }

    high_load_store = BenchmarkStore(tmp_path / "hlp.jsonl")
    high_load_store.append(
        _make_record(
            instance_name="UET_242_2",
            algorithm_name="DSATUR",
            base_seed=1,
            stage_1_penalty=4800.0,  # Distinct from Official UET total_penalty=5000
            baseline=high_load_baseline,
            evaluation_params=high_load_params,
        )
    )
    high_load_store.append(
        _make_record(
            instance_name="UET_242_2",
            algorithm_name="DSATUR+TS",
            base_seed=1,
            stage_1_penalty=3840.0,  # 20% below DSATUR=4800 (not Official UET=5000)
            baseline=high_load_baseline,
            evaluation_params=high_load_params,
        )
    )
    high_load_store.append(
        _make_record(
            instance_name="UET_242_2",
            algorithm_name="ACO+TS",
            base_seed=1,
            stage_1_penalty=4320.0,  # 10% below DSATUR=4800
            baseline=high_load_baseline,
            evaluation_params=high_load_params,
        )
    )

    no_high_load_store = BenchmarkStore(tmp_path / "no_hlp.jsonl")
    no_high_load_store.append(
        _make_record(
            instance_name="UET_242_2",
            algorithm_name="DSATUR+TS",
            base_seed=1,
            stage_1_penalty=1500.0,  # No DSATUR in this series -> gaps stay None
            stage_2_found=False,
            stage_2_status="INFEASIBLE",
            baseline=no_high_load_baseline,
            evaluation_params=no_high_load_params,
        )
    )

    labeled_records = load_labeled_records(
        [f"HLP=500={high_load_store.path}", f"HLP=0={no_high_load_store.path}"]
    )
    table = aggregate_benchmark_records(labeled_records)

    assert table.has_series_labels is True
    assert [(row.series_label, row.algorithm_name) for row in table.rows] == [
        ("HLP=500", "DSATUR"),
        ("HLP=500", "DSATUR+TS"),
        ("HLP=500", "ACO+TS"),
        ("HLP=0", "DSATUR+TS"),
    ]
    assert len(table.baselines) == 2

    high_load_dsatur, high_load_tabu, high_load_hybrid, no_high_load_tabu = table.rows
    assert high_load_dsatur.mean_gap_percent == pytest.approx(0.0)
    assert high_load_tabu.mean_gap_percent == pytest.approx(-20.0)
    assert high_load_tabu.best_gap_percent == pytest.approx(-20.0)
    assert high_load_tabu.is_best_mean is True
    assert high_load_hybrid.mean_gap_percent == pytest.approx(-10.0)
    assert high_load_hybrid.is_best_mean is False

    # HLP=0 series omits DSATUR, so gaps remain None even though Official UET baseline is present.
    assert no_high_load_tabu.mean_gap_percent is None
    assert no_high_load_tabu.best_gap_percent is None
    assert no_high_load_tabu.is_best_mean is True
    assert no_high_load_tabu.stage_2_feasible_runs == 0
    assert no_high_load_tabu.room_count_mean is None
    assert no_high_load_tabu.room_count_gap_percent is None
    assert no_high_load_tabu.unused_capacity_gap_percent is None


def test_exporters_markdown_csv_and_latex_booktabs():
    # Official UET auditing reference intentionally uses different values from DSATUR so tests
    # verify that Gap vs. DSATUR (%) never uses Official UET as a denominator.
    baseline = {
        "proximity_penalty": 240.0,
        "high_load_penalty": 60.0,
        "total_penalty": 300.0,
        "stage1_feasible": True,
        "room_count": 25,
        "shared_room_conflicts": 2,
        "extra_campuses": 3,
        "unused_capacity": 80,
    }
    records = [
        _make_record(
            instance_name="UET_242_1",
            algorithm_name="DSATUR",
            base_seed=1,
            stage_1_penalty=250.0,
            stage_1_time=0.2,
            run_stage_2=True,
            stage_2_found=True,
            room_count=20,
            extra_campuses=1,
            unused_capacity=40,
            stage_2_time=0.1,
            baseline=baseline,
        ),
        _make_record(
            instance_name="UET_242_1",
            algorithm_name="DSATUR+TS",
            base_seed=1,
            stage_1_penalty=200.0,
            stage_1_time=1.0,
            run_stage_2=True,
            stage_2_found=True,
            room_count=15,
            extra_campuses=0,
            unused_capacity=30,
            stage_2_time=0.2,
            baseline=baseline,
        ),
        _make_record(
            instance_name="UET_242_1",
            algorithm_name="ACO+TS",
            base_seed=1,
            stage_1_penalty=275.0,
            stage_1_time=1.5,
            run_stage_2=True,
            stage_2_found=False,
            stage_2_status="INFEASIBLE",
            stage_2_time=0.3,
            baseline=baseline,
        ),
    ]
    table = aggregate_benchmark_records(records)
    assert table.baselines[0].extra_campuses == 3
    assert table.rows[0].mean_gap_percent == pytest.approx(0.0)
    assert table.rows[0].room_count_gap_percent == pytest.approx(0.0)
    assert table.rows[1].mean_gap_percent == pytest.approx(-20.0)
    assert table.rows[1].room_count_gap_percent == pytest.approx(-25.0)
    assert table.rows[1].extra_campuses_gap_percent == pytest.approx(-100.0)
    assert table.rows[1].unused_capacity_gap_percent == pytest.approx(-25.0)
    assert table.rows[2].mean_gap_percent == pytest.approx(10.0)
    assert table.rows[2].room_count_gap_percent is None
    assert table.rows[2].extra_campuses_gap_percent is None
    assert table.rows[2].unused_capacity_gap_percent is None

    assert escape_latex("UET_242_1 100% + TS #1 & $a") == (r"UET\_242\_1 100\% {+} TS \#1 \& \$a")
    assert escape_latex(r"a\b~^_{}") == (
        r"a\textbackslash{}b\textasciitilde{}\textasciicircum{}\_\{\}"
    )

    # Markdown output and shared alignment check (Instance, Algorithm left; S1 Feas..S2 Time right)
    markdown = render_markdown_table(table)
    markdown_lines = markdown.splitlines()
    markdown_alignments = [cell.strip() for cell in markdown_lines[1].strip("|").split("|")]
    assert markdown_alignments == [":---", ":---"] + ["---:"] * 16
    assert "| Gap vs. DSATUR (%) |" in markdown_lines[0]
    assert "| Official UET (Audit) |" in markdown
    assert "| DSATUR+TS |" in markdown
    assert "**200.00**" in markdown
    assert "**200.00 ± 0.00**" in markdown
    assert "| 0.00% |" in markdown
    assert "| -20.00% |" in markdown
    assert "| +10.00% |" in markdown
    assert "15.0 (-25.00%)" in markdown
    assert "0.00 (-100.00%)" in markdown
    assert "30.0 (-25.00%)" in markdown
    assert "| 0/1 | 0/1 | — | — | — |" in markdown
    assert "No (2 shared)" in markdown
    assert "hard-constraint violations" in markdown
    assert "excluded from Gap vs. DSATUR (%) denominators" in markdown
    # Official UET auditing row must never show a % gap value.
    audit_markdown_cells = [cell.strip() for cell in markdown_lines[2].strip("|").split("|")]
    assert audit_markdown_cells[8] == "—"
    assert "nan" not in markdown.lower()

    markdown_no_baseline = render_markdown_table(table, include_baseline=False)
    assert "Official UET" not in markdown_no_baseline
    assert "auditing reference" not in markdown_no_baseline

    # CSV output
    csv_text = render_csv_table(table)
    parsed_rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(parsed_rows) == 4
    assert parsed_rows[0]["row_type"] == "baseline"
    assert parsed_rows[0]["algorithm"] == "Official UET (Audit)"
    assert parsed_rows[0]["baseline_total_penalty"] == "300.0"
    assert parsed_rows[0]["mean_gap_percent"] == ""
    assert parsed_rows[0]["best_gap_percent"] == ""
    assert parsed_rows[0]["room_count_gap_percent"] == ""
    assert parsed_rows[0]["extra_campuses_gap_percent"] == ""
    assert parsed_rows[0]["unused_capacity_gap_percent"] == ""
    assert parsed_rows[0]["stage_2_feasible_runs"] == "0"
    assert parsed_rows[1]["algorithm"] == "DSATUR"
    assert parsed_rows[1]["mean_gap_percent"] == "0.0"
    assert parsed_rows[2]["algorithm"] == "DSATUR+TS"
    assert parsed_rows[2]["mean_gap_percent"] == "-20.0"
    assert parsed_rows[2]["room_count_gap_percent"] == "-25.0"
    assert parsed_rows[2]["extra_campuses_gap_percent"] == "-100.0"
    assert parsed_rows[2]["unused_capacity_gap_percent"] == "-25.0"
    assert parsed_rows[2]["is_best_mean"] == "True"
    assert parsed_rows[3]["algorithm"] == "ACO+TS"
    assert parsed_rows[3]["mean_gap_percent"] == "10.0"
    assert parsed_rows[3]["room_count_mean"] == ""
    assert parsed_rows[3]["room_count_gap_percent"] == ""
    assert parsed_rows[3]["extra_campuses_gap_percent"] == ""
    assert "nan" not in csv_text.lower()

    csv_no_baseline = render_csv_table(table, include_baseline=False)
    assert len(list(csv.DictReader(io.StringIO(csv_no_baseline)))) == 3

    # LaTeX booktabs output and matching alignment spec (`ll` + 16 `r`s)
    latex = render_latex_table(
        table,
        options=LatexTableOptions(
            caption="Comparison on UET_242_1 (100% feasible)",
            label="tab:uet_242_1",
        ),
    )
    assert r"\begin{tabular}{llrrrrrrrrrrrrrrrr}" in latex
    assert r"\toprule" in latex
    assert r"\midrule" in latex
    assert r"\bottomrule" in latex
    assert r"\end{tabular}" in latex
    assert r"\caption{Comparison on UET\_242\_1 (100\% feasible)}" in latex
    assert r"\label{tab:uet_242_1}" in latex
    assert r"UET\_242\_1" in latex
    assert r"DSATUR{+}TS" in latex
    assert r"Gap vs. DSATUR (\%)" in latex
    assert r"\textbf{200.00}" in latex
    assert r"\textbf{200.00 $\pm$ 0.00}" in latex
    assert r"0.00\%" in latex
    assert r"-20.00\%" in latex
    assert r"{+}10.00\%" in latex
    assert r"15.0 (-25.00\%)" in latex
    assert "Official UET (Audit)" in latex
    assert "hard-constraint violations" in latex
    assert "---" in latex
    assert "nan" not in latex.lower()

    # Zero DSATUR penalty safely produces empty CSV gap cells and missing dash in Markdown/LaTeX.
    zero_table = aggregate_benchmark_records(
        [
            _make_record(
                algorithm_name="DSATUR",
                stage_1_penalty=0.0,
                room_count=0,
                extra_campuses=0,
                unused_capacity=0,
            ),
            _make_record(
                algorithm_name="DSATUR+TS",
                stage_1_penalty=10.0,
                room_count=10,
                extra_campuses=1,
                unused_capacity=20,
            ),
        ]
    )
    zero_csv_rows = list(csv.DictReader(io.StringIO(render_csv_table(zero_table))))
    assert zero_csv_rows[0]["mean_gap_percent"] == ""
    assert zero_csv_rows[0]["best_gap_percent"] == ""
    assert zero_csv_rows[1]["mean_gap_percent"] == ""
    assert zero_csv_rows[1]["room_count_gap_percent"] == ""
    assert zero_csv_rows[1]["extra_campuses_gap_percent"] == ""
    assert zero_csv_rows[1]["unused_capacity_gap_percent"] == ""
    zero_markdown_dsatur_cells = [
        cell.strip()
        for cell in render_markdown_table(zero_table).splitlines()[2].strip("|").split("|")
    ]
    assert zero_markdown_dsatur_cells[8] == "—"
    assert "& --- &" in render_latex_table(zero_table)

    # Partial baseline without shared_room_conflicts stays consistent across Markdown/LaTeX/CSV.
    partial_baseline = {
        "proximity_penalty": 200.0,
        "high_load_penalty": 0.0,
        "total_penalty": 200.0,
        "stage1_feasible": True,
        "room_count": 12,
        "shared_room_conflicts": None,
        "extra_campuses": 1,
        "unused_capacity": 0,
    }
    partial_table = aggregate_benchmark_records(
        [
            _make_record(
                algorithm_name="DSATUR",
                stage_1_penalty=180.0,
                unused_capacity=0,
                baseline=partial_baseline,
            )
        ]
    )
    assert partial_table.baselines[0].stage_2_feasible is None
    assert partial_table.rows[0].unused_capacity_gap_percent is None
    partial_markdown_lines = render_markdown_table(partial_table).splitlines()
    partial_baseline_cells = [
        cell.strip() for cell in partial_markdown_lines[2].strip("|").split("|")
    ]
    assert partial_baseline_cells[8] == "—"
    assert partial_baseline_cells[9] == "—"
    assert "hard-constraint violations" not in render_markdown_table(partial_table)
    partial_csv_baseline = list(csv.DictReader(io.StringIO(render_csv_table(partial_table))))[0]
    assert partial_csv_baseline["stage_2_feasible_runs"] == ""
    assert partial_csv_baseline["stage_2_feasible_rate"] == ""
    assert partial_csv_baseline["mean_gap_percent"] == ""
    assert partial_csv_baseline["unused_capacity_gap_percent"] == ""

    # Labeled multi-series Markdown and LaTeX include Series column with matching alignment.
    labeled_table = aggregate_benchmark_records([("f=0.2", records[0]), ("f=0.5", records[1])])
    assert len(labeled_table.baselines) == 1
    labeled_markdown = render_markdown_table(labeled_table)
    labeled_alignments = [
        cell.strip() for cell in labeled_markdown.splitlines()[1].strip("|").split("|")
    ]
    assert labeled_alignments == [":---", ":---", ":---"] + ["---:"] * 16
    assert "| Series |" in labeled_markdown
    assert "| f=0.2 |" in labeled_markdown
    assert "| f=0.5 |" in labeled_markdown
    assert "Official UET" in labeled_markdown
    labeled_latex = render_latex_table(labeled_table)
    assert "Series" in labeled_latex
    assert r"\begin{tabular}{lllrrrrrrrrrrrrrrrr}" in labeled_latex


def test_tables_cli_exports_files_filters_algorithms_and_runs_as_module(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
):
    repo_root = Path(__file__).resolve().parents[2]
    first_store = BenchmarkStore(tmp_path / "hlp.jsonl")
    second_store = BenchmarkStore(tmp_path / "no_hlp.jsonl")

    for algorithm_name, penalty in (
        ("ACO", 300.0),
        ("DSATUR", 250.0),
        ("DSATUR+TS", 200.0),
    ):
        first_store.append(
            _make_record(
                instance_name="UET_242_2",
                algorithm_name=algorithm_name,
                base_seed=1,
                stage_1_penalty=penalty,
            )
        )
    second_store.append(
        _make_record(
            instance_name="UET_242_2",
            algorithm_name="DSATUR+TS",
            base_seed=1,
            stage_1_penalty=180.0,
        )
    )

    output_directory = tmp_path / "exports"
    exit_code = main(
        [
            f"HLP=500={first_store.path}",
            f"HLP=0={second_store.path}",
            "--algorithms",
            "DSATUR+TS,DSATUR",
            "--output-dir",
            str(output_directory),
            "--stem",
            "ablation",
            "--no-baseline",
            "--caption",
            "Ablation Summary",
            "--label",
            "tab:ablation",
        ]
    )
    assert exit_code == 0

    markdown_file = output_directory / "ablation.md"
    csv_file = output_directory / "ablation.csv"
    latex_file = output_directory / "ablation.tex"
    assert markdown_file.is_file()
    assert csv_file.is_file()
    assert latex_file.is_file()

    markdown_text = markdown_file.read_text(encoding="utf-8")
    assert "| DSATUR |" in markdown_text
    assert "| DSATUR+TS |" in markdown_text
    assert "| ACO |" not in markdown_text
    assert "Official UET" not in markdown_text

    csv_rows = list(csv.DictReader(io.StringIO(csv_file.read_text(encoding="utf-8"))))
    assert [(row["series"], row["algorithm"]) for row in csv_rows] == [
        ("HLP=500", "DSATUR"),
        ("HLP=500", "DSATUR+TS"),
        ("HLP=0", "DSATUR+TS"),
    ]

    latex_text = latex_file.read_text(encoding="utf-8")
    assert r"\caption{Ablation Summary}" in latex_text
    assert r"\label{tab:ablation}" in latex_text

    # Single-file stdout export and explicit path flags
    capsys.readouterr()
    assert main([str(first_store.path), "--format", "csv"]) == 0
    stdout_csv = capsys.readouterr().out
    assert "DSATUR+TS" in stdout_csv

    table = run_tables_cli(
        [
            str(first_store.path),
            "--markdown-output",
            str(tmp_path / "custom" / "table.md"),
        ]
    )
    assert [row.algorithm_name for row in table.rows] == ["DSATUR", "DSATUR+TS", "ACO"]
    assert (tmp_path / "custom" / "table.md").is_file()

    # Validation and missing-file errors return POSIX exit code 2
    assert main([str(tmp_path / "missing.jsonl")]) == 2
    assert "Error:" in capsys.readouterr().err
    assert main([str(first_store.path), "--algorithms", "NOT_AN_ALGO"]) == 2
    assert "Error:" in capsys.readouterr().err

    # Package exports and `python -m benchmarks.tables` entry point
    assert {
        "BenchmarkSummaryTable",
        "render_csv_table",
        "render_latex_table",
        "render_markdown_table",
    }.issubset(benchmarks.__all__)

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "benchmarks.tables",
            str(first_store.path),
            "--format",
            "latex",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert r"\toprule" in completed.stdout
    assert r"\bottomrule" in completed.stdout

    # Verify benchmarks.tables runs cleanly even when the C++ `solvers` extension is unavailable.
    without_solvers = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; sys.modules['solvers'] = None; "
                "from benchmarks.tables import main; "
                f"raise SystemExit(main([{str(first_store.path)!r}, '--format', 'markdown']))"
            ),
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert without_solvers.returncode == 0, without_solvers.stderr
    assert "| DSATUR+TS |" in without_solvers.stdout


def test_benchmarks_package_lazy_exports_stay_in_sync():
    solver_free_modules = {
        "benchmarks.catalog",
        "benchmarks.plot_data",
        "benchmarks.plots",
        "benchmarks.resume",
        "benchmarks.store",
        "benchmarks.table_renderers",
        "benchmarks.tables",
    }
    assert set(benchmarks.__all__) == set(benchmarks._LAZY_EXPORTS)
    for export_name in benchmarks.__all__:
        module_path, _attribute = benchmarks._LAZY_EXPORTS[export_name]
        if module_path in solver_free_modules:
            assert getattr(benchmarks, export_name) is not None
    assert set(benchmarks.__all__).issubset(set(dir(benchmarks)))


def test_stage_2_slot_telemetry_aggregation_and_legacy_fallback():
    records = [
        _make_record(
            instance_name="UET_242_2",
            algorithm_name="DSATUR+SA",
            base_seed=42,
            stage_1_penalty=200.0,
            run_stage_2=True,
            stage_2_found=True,
            stage_2_status="OPTIMAL",
            room_count=700,
            extra_campuses=5,
            unused_capacity=120,
            non_empty_slot_count=40,
            optimal_slot_count=40,
            suboptimal_slot_count=0,
            max_slot_elapsed_seconds=1.2,
            total_objective_gap=0.0,
            max_slot_relative_gap=0.0,
        ),
        _make_record(
            instance_name="UET_242_2",
            algorithm_name="DSATUR+SA",
            base_seed=43,
            stage_1_penalty=202.0,
            run_stage_2=True,
            stage_2_found=True,
            stage_2_status="FEASIBLE",
            room_count=702,
            extra_campuses=6,
            unused_capacity=130,
            non_empty_slot_count=40,
            optimal_slot_count=36,
            suboptimal_slot_count=4,
            max_slot_elapsed_seconds=15.0,
            total_objective_gap=24.0,
            max_slot_relative_gap=0.025,
        ),
    ]
    table = aggregate_benchmark_records(records)
    row = table.rows[0]
    assert row.stage_2_optimal_runs == 1
    assert row.stage_2_slot_optimal_rate_percent == pytest.approx(95.0)
    assert row.stage_2_feasible_slot_count_mean == pytest.approx(2.0)
    assert row.stage_2_total_objective_gap_mean == pytest.approx(12.0)
    assert row.stage_2_max_slot_relative_gap_max == pytest.approx(0.025)

    markdown = render_markdown_table(table)
    assert "S2 Slot Opt (%)" in markdown
    assert "S2 Gap" in markdown
    assert "95.0%" in markdown
    assert "12.00" in markdown

    latex = render_latex_table(table)
    assert r"S2 Slot Opt (\%)" in latex
    assert "S2 Gap" in latex
    assert r"95.0\%" in latex
    assert "12.00" in latex

    csv_rows = list(csv.DictReader(io.StringIO(render_csv_table(table))))
    assert len(csv_rows) == 1
    assert float(csv_rows[0]["stage_2_slot_optimal_rate_percent"]) == pytest.approx(95.0)
    assert float(csv_rows[0]["stage_2_feasible_slot_count_mean"]) == pytest.approx(2.0)
    assert float(csv_rows[0]["stage_2_total_objective_gap_mean"]) == pytest.approx(12.0)
    assert float(csv_rows[0]["stage_2_max_slot_relative_gap_max"]) == pytest.approx(0.025)

    # Legacy records without per-slot telemetry gracefully render missing cells.
    legacy_table = aggregate_benchmark_records(
        [
            _make_record(
                instance_name="UET_242_2",
                algorithm_name="DSATUR",
                base_seed=42,
                stage_1_penalty=210.0,
                run_stage_2=True,
                stage_2_found=True,
                room_count=705,
            )
        ]
    )
    legacy_row = legacy_table.rows[0]
    assert legacy_row.stage_2_slot_optimal_rate_percent is None
    assert legacy_row.stage_2_feasible_slot_count_mean is None
    assert legacy_row.stage_2_total_objective_gap_mean is None
    assert legacy_row.stage_2_max_slot_relative_gap_max is None
    legacy_csv = list(csv.DictReader(io.StringIO(render_csv_table(legacy_table))))[0]
    assert legacy_csv["stage_2_slot_optimal_rate_percent"] == ""
    assert legacy_csv["stage_2_total_objective_gap_mean"] == ""


def test_toronto_table_aggregates_raw_and_normalized_penalties_and_exports_all_formats(
    tmp_path: Path,
):
    from benchmarks.toronto_table import (
        TorontoSummaryTable,
        build_toronto_summary_table,
        render_toronto_csv,
        render_toronto_latex,
        render_toronto_markdown,
    )

    toronto_evaluation = {
        "penalty_decay_base": 2.0,
        "max_penalty_days": 6.0,
        "high_load_penalty_weight": 0.0,
        "high_load_threshold": 0.8,
    }
    records = [
        BenchmarkRecord(
            git_commit="abc1234",
            timestamp="2026-12-18T00:00:00+00:00",
            instance_name="hec92",
            dataset_metadata={"dataset": "hec92", "num_students": 1600},
            baseline=None,
            algorithm={
                "name": "DSATUR",
                "constructor": {"type": "DsaturConstruction", "params": {"max_retries": 0}},
                "improver": None,
                "stage_1a_time_fraction": None,
            },
            evaluation_params=toronto_evaluation,
            room_params=None,
            base_seed=42,
            budget={
                "stage_1_time_limit": 30.0,
                "stage_1a_time_fraction": None,
                "run_stage_2": False,
                "enforce_single_thread": True,
            },
            stage_1={
                "is_found": True,
                "penalty": 2000.0,
                "proximity_penalty": 2000.0,
                "high_load_penalty": 0.0,
                "elapsed_seconds": 0.1,
            },
            stage_2=None,
        ),
        BenchmarkRecord(
            git_commit="abc1234",
            timestamp="2026-12-18T00:00:01+00:00",
            instance_name="hec92",
            dataset_metadata={"dataset": "hec92", "num_students": 1600},
            baseline=None,
            algorithm={
                "name": "DSATUR+SA",
                "constructor": {"type": "DsaturConstruction", "params": {"max_retries": 0}},
                "improver": {"type": "SimulatedAnnealing", "params": {}},
                "stage_1a_time_fraction": None,
            },
            evaluation_params=toronto_evaluation,
            room_params=None,
            base_seed=42,
            budget={
                "stage_1_time_limit": 30.0,
                "stage_1a_time_fraction": None,
                "run_stage_2": False,
                "enforce_single_thread": True,
            },
            stage_1={
                "is_found": True,
                "penalty": 1000.0,
                "proximity_penalty": 1000.0,
                "high_load_penalty": 0.0,
                "elapsed_seconds": 30.0,
            },
            stage_2=None,
        ),
        BenchmarkRecord(
            git_commit="abc1234",
            timestamp="2026-12-18T00:00:02+00:00",
            instance_name="hec92",
            dataset_metadata={"dataset": "hec92", "num_students": 1600},
            baseline=None,
            algorithm={
                "name": "DSATUR+SA",
                "constructor": {"type": "DsaturConstruction", "params": {"max_retries": 0}},
                "improver": {"type": "SimulatedAnnealing", "params": {}},
                "stage_1a_time_fraction": None,
            },
            evaluation_params=toronto_evaluation,
            room_params=None,
            base_seed=43,
            budget={
                "stage_1_time_limit": 30.0,
                "stage_1a_time_fraction": None,
                "run_stage_2": False,
                "enforce_single_thread": True,
            },
            stage_1={
                "is_found": True,
                "penalty": 1200.0,
                "proximity_penalty": 1200.0,
                "high_load_penalty": 0.0,
                "elapsed_seconds": 30.0,
            },
            stage_2=None,
        ),
    ]

    table = build_toronto_summary_table(records)
    assert isinstance(table, TorontoSummaryTable)
    assert len(table.rows) == 2

    dsatur_row, sa_row = table.rows
    # 16 * 2000 / 1600 = 20.0; 16 * 1000 / 1600 = 10.0; 16 * 1200 / 1600 = 12.0 -> mean 11.0
    assert dsatur_row.algorithm_name == "DSATUR"
    assert dsatur_row.toronto_penalty_best == pytest.approx(20.0)
    assert dsatur_row.toronto_penalty_mean == pytest.approx(20.0)
    assert dsatur_row.mean_gap_percent == pytest.approx(0.0)
    assert dsatur_row.is_best_toronto_best is False

    assert sa_row.algorithm_name == "DSATUR+SA"
    assert sa_row.stage_1_feasible_runs == 2
    assert sa_row.total_runs == 2
    assert sa_row.raw_penalty_best == pytest.approx(1000.0)
    assert sa_row.raw_penalty_mean == pytest.approx(1100.0)
    assert sa_row.toronto_penalty_best == pytest.approx(10.0)
    assert sa_row.toronto_penalty_mean == pytest.approx(11.0)
    assert sa_row.mean_gap_percent == pytest.approx(-45.0)
    assert sa_row.is_best_toronto_best is True
    assert sa_row.is_best_toronto_mean is True

    markdown = render_toronto_markdown(table)
    assert "| Instance | Algorithm | S1 Feas | Raw Best |" in markdown
    assert "**10.00**" in markdown
    assert "-45.00%" in markdown

    latex = render_toronto_latex(table)
    assert r"\begin{table}" in latex
    assert r"\toprule" in latex
    assert r"\textbf{10.00}" in latex

    parsed_csv = list(csv.DictReader(io.StringIO(render_toronto_csv(table))))
    assert len(parsed_csv) == 2
    assert float(parsed_csv[1]["toronto_penalty_best"]) == pytest.approx(10.0)
    assert float(parsed_csv[1]["raw_penalty_best"]) == pytest.approx(1000.0)

    jsonl_path = tmp_path / "toronto.jsonl"
    store = BenchmarkStore(jsonl_path)
    for record in records:
        store.append(record)
    output_directory = tmp_path / "tables"
    cli_table = run_tables_cli(
        [
            str(jsonl_path),
            "--toronto",
            "--output-dir",
            str(output_directory),
            "--stem",
            "toronto_summary",
        ]
    )
    assert isinstance(cli_table, TorontoSummaryTable)
    assert (output_directory / "toronto_summary.md").is_file()
    assert (output_directory / "toronto_summary.csv").is_file()
    assert (output_directory / "toronto_summary.tex").is_file()


def test_toronto_table_rejects_non_toronto_evaluation_params():
    from benchmarks.toronto_table import build_toronto_summary_table

    bad_record = _make_record(
        instance_name="hec92",
        run_stage_2=False,
        evaluation_params={
            "penalty_decay_base": 2.0,
            "max_penalty_days": None,
            "high_load_penalty_weight": 0.0,
            "high_load_threshold": 0.8,
        },
    )
    with pytest.raises(ValueError, match="max_penalty_days=6"):
        build_toronto_summary_table([bad_record])
