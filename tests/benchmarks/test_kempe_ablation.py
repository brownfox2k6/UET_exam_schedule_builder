"""Unit and CLI tests for the paired Kempe-chain ablation analysis and Wilcoxon test."""

from __future__ import annotations

import csv
import io
from pathlib import Path

import pytest

from benchmarks.kempe_ablation import (
    KempeAblationTable,
    build_kempe_ablation_table,
    render_kempe_ablation_csv,
    render_kempe_ablation_latex,
    render_kempe_ablation_markdown,
    wilcoxon_signed_rank_test,
)
from benchmarks.store import BenchmarkRecord, BenchmarkStore
from benchmarks.table_renderers import LatexTableOptions
from benchmarks.tables import main as tables_main
from benchmarks.tables import run_tables_cli


def _make_record(
    *,
    instance_name: str,
    algorithm_name: str,
    base_seed: int,
    penalty: float | None,
    found: bool = True,
) -> BenchmarkRecord:
    return BenchmarkRecord(
        git_commit="abc1234",
        timestamp="2026-12-18T00:00:00+00:00",
        instance_name=instance_name,
        dataset_metadata={"num_exams": 100, "num_rooms": 45, "num_slots": 55},
        baseline=None,
        algorithm={
            "name": algorithm_name,
            "constructor": {"type": "DsaturConstruction", "params": {}},
            "improver": {"type": "LocalSearch", "params": {}},
            "stage_1a_time_fraction": None,
        },
        evaluation_params={
            "penalty_decay_base": 2.0,
            "max_penalty_days": None,
            "high_load_penalty_weight": 0.0,
            "high_load_threshold": 0.8,
        },
        room_params=None,
        base_seed=base_seed,
        budget={
            "stage_1_time_limit": 30.0,
            "run_stage_2": True,
            "stage_1a_time_fraction": None,
        },
        stage_1={
            "is_found": found,
            "penalty": penalty,
            "elapsed_seconds": 30.0,
            "iterations": 1000,
            "is_stopped_early": True,
            "history": [],
        },
        stage_2=None,
    )


def test_wilcoxon_signed_rank_exact_p_values_match_known_textbook_values():
    # n = 10 strictly negative differences: W = 0, exact two-sided p = 2 / 2^10 = 0.001953125.
    baseline_10 = [100.0 + index for index in range(10)]
    treatment_10 = [value - (index + 1) for index, value in enumerate(baseline_10)]
    result_10 = wilcoxon_signed_rank_test(baseline_10, treatment_10)
    assert result_10.nonzero_pairs == 10
    assert result_10.statistic == pytest.approx(0.0)
    assert result_10.p_value == pytest.approx(2.0 / 1024.0)

    # n = 10 with smallest-magnitude difference positive and 9 negative: W = 1, p = 4 / 1024.
    treatment_rank_sum_one = list(treatment_10)
    treatment_rank_sum_one[0] = baseline_10[0] + 1.0
    result_rank_sum_one = wilcoxon_signed_rank_test(baseline_10, treatment_rank_sum_one)
    assert result_rank_sum_one.statistic == pytest.approx(1.0)
    assert result_rank_sum_one.p_value == pytest.approx(4.0 / 1024.0)

    # n = 5 strictly negative differences: W = 0, exact p = 2 / 32 = 0.0625 (> 0.05).
    result_5 = wilcoxon_signed_rank_test(
        [10.0, 20.0, 30.0, 40.0, 50.0],
        [9.0, 18.0, 27.0, 36.0, 45.0],
    )
    assert result_5.p_value == pytest.approx(2.0 / 32.0)

    # n = 6 strictly negative differences: W = 0, exact p = 2 / 64 = 0.03125 (< 0.05).
    result_6 = wilcoxon_signed_rank_test(
        [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
        [9.0, 18.0, 27.0, 36.0, 45.0, 54.0],
    )
    assert result_6.p_value == pytest.approx(2.0 / 64.0)


def test_wilcoxon_signed_rank_handles_zeros_ties_large_n_and_invalid_inputs():
    # Identical pairs produce p = 1.0 and nonzero_pairs = 0.
    identical = wilcoxon_signed_rank_test([5.0, 6.0, 7.0], [5.0, 6.0, 7.0])
    assert identical.nonzero_pairs == 0
    assert identical.statistic == pytest.approx(0.0)
    assert identical.p_value == pytest.approx(1.0)

    # Ties and zero differences drop zeros and use SciPy's tie-adjusted approximation.
    tied = wilcoxon_signed_rank_test(
        [10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0],
        [10.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0],
    )
    assert tied.nonzero_pairs == 6
    assert tied.statistic == pytest.approx(0.0)
    assert 0.0 < tied.p_value < 0.05

    # Normal approximation path for n > 20.
    baseline_25 = [100.0] * 25
    treatment_25 = [90.0 - index * 0.1 for index in range(25)]
    large = wilcoxon_signed_rank_test(baseline_25, treatment_25)
    assert large.nonzero_pairs == 25
    assert large.statistic == pytest.approx(0.0)
    assert large.p_value < 0.001

    with pytest.raises(ValueError, match="equal-length"):
        wilcoxon_signed_rank_test([1.0, 2.0], [1.0])
    with pytest.raises(ValueError, match="at least one"):
        wilcoxon_signed_rank_test([], [])
    with pytest.raises(ValueError, match="finite"):
        wilcoxon_signed_rank_test([float("nan")], [1.0])


def test_build_kempe_ablation_table_pairs_by_seed_and_renders_all_formats(tmp_path: Path):
    records: list[BenchmarkRecord] = []
    for seed in range(42, 52):
        offset = float(seed - 42)
        # DSATUR+LS: with Kempe consistently improves penalty across all 10 seeds (significant).
        records.append(
            _make_record(
                instance_name="UET_242_2",
                algorithm_name="DSATUR+LS (no Kempe)",
                base_seed=seed,
                penalty=9800.0 + offset * 10.0,
            )
        )
        records.append(
            _make_record(
                instance_name="UET_242_2",
                algorithm_name="DSATUR+LS (with Kempe)",
                base_seed=seed,
                penalty=9100.0 + offset * 9.0,
            )
        )
        # DSATUR+SA: mixed small fluctuations around 8400 (not significant).
        delta = 5.0 if seed % 2 == 0 else -5.0
        records.append(
            _make_record(
                instance_name="UET_242_2",
                algorithm_name="DSATUR+SA (no Kempe)",
                base_seed=seed,
                penalty=8400.0 + offset,
            )
        )
        records.append(
            _make_record(
                instance_name="UET_242_2",
                algorithm_name="DSATUR+SA (with Kempe)",
                base_seed=seed,
                penalty=8400.0 + offset + delta,
            )
        )

    # Extra unpaired seed and infeasible record should be ignored cleanly.
    records.append(
        _make_record(
            instance_name="UET_242_2",
            algorithm_name="DSATUR+LS (no Kempe)",
            base_seed=999,
            penalty=9999.0,
        )
    )
    records.append(
        _make_record(
            instance_name="UET_242_2",
            algorithm_name="DSATUR+LS (with Kempe)",
            base_seed=999,
            penalty=None,
            found=False,
        )
    )

    table = build_kempe_ablation_table(records)
    assert len(table.rows) == 2

    local_search_row, simulated_annealing_row = table.rows
    assert local_search_row.instance_name == "UET_242_2"
    assert local_search_row.algorithm_name == "DSATUR+LS"
    assert local_search_row.paired_seeds == 10
    assert local_search_row.delta_percent is not None
    assert local_search_row.delta_percent < 0.0
    assert local_search_row.wilcoxon_statistic == pytest.approx(0.0)
    assert local_search_row.p_value == pytest.approx(2.0 / 1024.0)
    assert local_search_row.is_significant is True

    assert simulated_annealing_row.algorithm_name == "DSATUR+SA"
    assert simulated_annealing_row.paired_seeds == 10
    assert simulated_annealing_row.is_significant is False

    markdown = render_kempe_ablation_markdown(table)
    assert "DSATUR+LS" in markdown
    assert "DSATUR+SA" in markdown
    assert "0.0020" in markdown
    assert "| Yes |" in markdown
    assert "| No |" in markdown

    csv_text = render_kempe_ablation_csv(table)
    csv_rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(csv_rows) == 2
    assert csv_rows[0]["algorithm_name"] == "DSATUR+LS"
    assert csv_rows[0]["is_significant"] == "true"
    assert csv_rows[1]["algorithm_name"] == "DSATUR+SA"
    assert csv_rows[1]["is_significant"] == "false"

    latex = render_kempe_ablation_latex(
        table,
        options=LatexTableOptions(caption="Kempe-chain ablation", label="tab:kempe-ablation"),
    )
    assert r"\toprule" in latex
    assert r"\label{tab:kempe-ablation}" in latex
    assert r"\textbf{0.0020}" in latex

    # End-to-end tables CLI invocation with --kempe-ablation.
    jsonl_path = tmp_path / "kempe_ablation.jsonl"
    store = BenchmarkStore(jsonl_path)
    for record in records:
        store.append(record)

    output_directory = tmp_path / "exports"
    cli_table = run_tables_cli(
        [
            "--kempe-ablation",
            str(jsonl_path),
            "--output-dir",
            str(output_directory),
            "--stem",
            "kempe_ablation",
            "--caption",
            "Kempe-chain ablation on UET_242_2",
            "--label",
            "tab:kempe-ablation",
        ]
    )
    assert isinstance(cli_table, KempeAblationTable)
    assert (output_directory / "kempe_ablation.md").is_file()
    assert (output_directory / "kempe_ablation.csv").is_file()
    assert (output_directory / "kempe_ablation.tex").is_file()
    assert tables_main(["--kempe-ablation", str(jsonl_path)]) == 0
