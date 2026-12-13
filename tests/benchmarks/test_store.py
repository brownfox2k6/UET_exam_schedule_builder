"""Unit tests for the append-only JSONL BenchmarkStore, tail repair, and strict parsing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from benchmarks.store import BenchmarkRecord, BenchmarkStore

_DEFAULT_EVALUATION_PARAMS: dict[str, Any] = {
    "penalty_decay_base": 2.0,
    "max_penalty_days": None,
    "high_load_penalty_weight": 0.0,
    "high_load_threshold": 0.8,
}


def _make_record(
    *,
    instance_name: str = "UET_242_1",
    algorithm_name: str = "DSATUR",
    base_seed: int = 42,
    budget: dict[str, Any] | None = None,
    evaluation_params: dict[str, Any] | None = None,
) -> BenchmarkRecord:
    return BenchmarkRecord(
        git_commit="abc1234",
        timestamp="2026-12-13T00:00:00+00:00",
        instance_name=instance_name,
        dataset_metadata={"dataset": instance_name},
        baseline=None,
        algorithm={"name": algorithm_name, "constructor": {"type": "DsaturConstruction"}},
        evaluation_params=(
            dict(evaluation_params)
            if evaluation_params is not None
            else dict(_DEFAULT_EVALUATION_PARAMS)
        ),
        room_params=None,
        base_seed=base_seed,
        budget=(
            dict(budget)
            if budget is not None
            else {
                "stage_1_time_limit": 10.0,
                "stage_1a_time_fraction": None,
                "run_stage_2": False,
                "enforce_single_thread": True,
            }
        ),
        stage_1={"found": True, "penalty": 12.5, "elapsed_seconds": 0.1},
        stage_2=None,
    )


def test_store_append_and_load_round_trip(tmp_path: Path):
    output_path = tmp_path / "nested" / "runs.jsonl"
    store = BenchmarkStore(output_path)
    first = _make_record(base_seed=1)
    second = _make_record(algorithm_name="ACO+SA", base_seed=2)

    store.append(first)
    store.append(second)

    assert store.load() == [first, second]


def test_store_rejects_directory_path(tmp_path: Path):
    with pytest.raises(ValueError, match="must be a file path"):
        BenchmarkStore(tmp_path)


def test_load_and_repair_tail_handles_missing_and_empty_files(tmp_path: Path):
    missing_store = BenchmarkStore(tmp_path / "missing.jsonl")
    missing_result = missing_store.load_and_repair_tail()
    assert missing_result.records == ()
    assert missing_result.line_numbers == ()
    assert missing_result.repaired_truncated_tail is False

    empty_path = tmp_path / "empty.jsonl"
    empty_path.write_text("   \n\n", encoding="utf-8")
    empty_result = BenchmarkStore(empty_path).load_and_repair_tail()
    assert empty_result.records == ()
    assert empty_result.line_numbers == ()
    assert empty_result.repaired_truncated_tail is False


def test_load_and_repair_tail_atomically_repairs_truncated_tail_and_missing_newline(tmp_path: Path):
    output_path = tmp_path / "crash.jsonl"
    store = BenchmarkStore(output_path)
    record = _make_record(base_seed=7)
    store.append(record)
    with output_path.open("a", encoding="utf-8") as handle:
        handle.write('{"instance_name": "UET_242_1", "partial": ')

    repair_result = store.load_and_repair_tail()
    assert repair_result.repaired_truncated_tail is True
    assert repair_result.records == (record,)
    assert repair_result.line_numbers == (1,)
    assert store.load() == [record]
    assert output_path.read_text(encoding="utf-8").endswith("\n")

    # A valid file missing its final newline is normalized so future appends stay valid JSONL.
    no_newline_path = tmp_path / "no_newline.jsonl"
    no_newline_path.write_text(json.dumps(record.to_dict()), encoding="utf-8")
    normalized_result = BenchmarkStore(no_newline_path).load_and_repair_tail()
    assert normalized_result.repaired_truncated_tail is False
    assert normalized_result.records == (record,)
    assert normalized_result.line_numbers == (1,)
    assert no_newline_path.read_text(encoding="utf-8").endswith("\n")


def test_load_and_repair_tail_rejects_mid_file_corruption_and_tracks_line_numbers(tmp_path: Path):
    output_path = tmp_path / "mid_corrupt.jsonl"
    valid_line = json.dumps(_make_record().to_dict())
    output_path.write_text(f"{{corrupt\n{valid_line}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Corrupt non-final JSONL record"):
        BenchmarkStore(output_path).load_and_repair_tail()

    # Blank lines are skipped while preserving accurate 1-based source line numbers.
    spaced_path = tmp_path / "spaced.jsonl"
    first = _make_record(base_seed=1)
    second = _make_record(base_seed=2)
    spaced_path.write_text(
        f"\n{json.dumps(first.to_dict())}\n\n{json.dumps(second.to_dict())}\n",
        encoding="utf-8",
    )
    spaced_result = BenchmarkStore(spaced_path).load_and_repair_tail()
    assert spaced_result.records == (first, second)
    assert spaced_result.line_numbers == (2, 4)


def test_store_rejects_non_finite_values_and_corrupt_load_inputs(tmp_path: Path):
    output_path = tmp_path / "invalid.jsonl"
    store = BenchmarkStore(output_path)

    nan_record = _make_record()
    nan_record.stage_1["penalty"] = float("nan")
    with pytest.raises(ValueError, match="Out of range float values"):
        store.append(nan_record)

    bad_json_path = tmp_path / "bad_json.jsonl"
    bad_json_path.write_text("{not valid json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSON"):
        BenchmarkStore(bad_json_path).load()

    non_object_path = tmp_path / "non_object.jsonl"
    non_object_path.write_text("[1, 2, 3]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Expected JSON object"):
        BenchmarkStore(non_object_path).load()

    missing_fields_path = tmp_path / "missing_fields.jsonl"
    missing_fields_path.write_text('{"instance_name": "UET_242_1"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="missing required fields"):
        BenchmarkStore(missing_fields_path).load()

    bool_seed_payload = _make_record().to_dict()
    bool_seed_payload["base_seed"] = True
    bool_seed_path = tmp_path / "bool_seed.jsonl"
    bool_seed_path.write_text(json.dumps(bool_seed_payload) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="base_seed must be an integer"):
        BenchmarkStore(bool_seed_path).load()
