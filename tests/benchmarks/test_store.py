"""Unit tests for the append-only JSONL BenchmarkStore, tail repair, and --resume checks."""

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


def test_prepare_resume_handles_missing_and_empty_files(tmp_path: Path):
    expected_budget = {
        "stage_1_time_limit": 10.0,
        "run_stage_2": False,
        "enforce_single_thread": True,
        "stage_1a_time_fraction": None,
    }
    missing_store = BenchmarkStore(tmp_path / "missing.jsonl")
    missing_state = missing_store.prepare_resume(
        expected_budget=expected_budget,
        expected_evaluation_params=_DEFAULT_EVALUATION_PARAMS,
        default_evaluation_params=_DEFAULT_EVALUATION_PARAMS,
    )
    assert missing_state.completed_keys == frozenset()
    assert missing_state.existing_record_count == 0
    assert missing_state.repaired_truncated_tail is False

    empty_path = tmp_path / "empty.jsonl"
    empty_path.write_text("   \n\n", encoding="utf-8")
    empty_state = BenchmarkStore(empty_path).prepare_resume(
        expected_budget=expected_budget,
        expected_evaluation_params=_DEFAULT_EVALUATION_PARAMS,
        default_evaluation_params=_DEFAULT_EVALUATION_PARAMS,
    )
    assert empty_state.completed_keys == frozenset()
    assert empty_state.existing_record_count == 0
    assert empty_state.repaired_truncated_tail is False


def test_prepare_resume_atomically_repairs_truncated_tail_and_missing_newline(tmp_path: Path):
    output_path = tmp_path / "crash.jsonl"
    store = BenchmarkStore(output_path)
    record = _make_record(base_seed=7)
    store.append(record)
    with output_path.open("a", encoding="utf-8") as handle:
        handle.write('{"instance_name": "UET_242_1", "partial": ')

    expected_budget = {
        "stage_1_time_limit": 10.0,
        "run_stage_2": False,
        "enforce_single_thread": True,
        "stage_1a_time_fraction": None,
    }
    resume_state = store.prepare_resume(
        expected_budget=expected_budget,
        expected_evaluation_params=_DEFAULT_EVALUATION_PARAMS,
        default_evaluation_params=_DEFAULT_EVALUATION_PARAMS,
    )
    assert resume_state.repaired_truncated_tail is True
    assert resume_state.existing_record_count == 1
    assert resume_state.completed_keys == frozenset({("UET_242_1", "DSATUR", 7)})
    assert store.load() == [record]
    assert output_path.read_text(encoding="utf-8").endswith("\n")

    # A valid file missing its final newline is normalized so future appends stay valid JSONL.
    no_newline_path = tmp_path / "no_newline.jsonl"
    no_newline_path.write_text(json.dumps(record.to_dict()), encoding="utf-8")
    normalized_state = BenchmarkStore(no_newline_path).prepare_resume(
        expected_budget=expected_budget,
        expected_evaluation_params=_DEFAULT_EVALUATION_PARAMS,
        default_evaluation_params=_DEFAULT_EVALUATION_PARAMS,
    )
    assert normalized_state.repaired_truncated_tail is False
    assert no_newline_path.read_text(encoding="utf-8").endswith("\n")


def test_prepare_resume_rejects_mid_file_corruption(tmp_path: Path):
    output_path = tmp_path / "mid_corrupt.jsonl"
    valid_line = json.dumps(_make_record().to_dict())
    output_path.write_text(f"{{corrupt\n{valid_line}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Corrupt non-final JSONL record"):
        BenchmarkStore(output_path).prepare_resume(
            expected_budget={"stage_1_time_limit": 10.0},
            expected_evaluation_params=_DEFAULT_EVALUATION_PARAMS,
            default_evaluation_params=_DEFAULT_EVALUATION_PARAMS,
        )


def test_prepare_resume_structural_checks_cover_future_fields_and_legacy_records(tmp_path: Path):
    output_path = tmp_path / "structural.jsonl"
    store = BenchmarkStore(output_path)

    # Legacy record omitting penalty_decay_base and using a different inactive high_load_threshold.
    legacy_evaluation_params = {
        "max_penalty_days": None,
        "high_load_penalty_weight": 0.0,
        "high_load_threshold": 0.5,
    }
    store.append(_make_record(evaluation_params=legacy_evaluation_params))

    expected_budget = {
        "stage_1_time_limit": 10.0,
        "run_stage_2": False,
        "enforce_single_thread": True,
        "stage_1a_time_fraction": None,
    }
    state = store.prepare_resume(
        expected_budget=expected_budget,
        expected_evaluation_params=_DEFAULT_EVALUATION_PARAMS,
        default_evaluation_params=_DEFAULT_EVALUATION_PARAMS,
    )
    assert state.existing_record_count == 1

    # Adding any new key to expected_evaluation_params is checked automatically without code edits.
    extended_defaults = {**_DEFAULT_EVALUATION_PARAMS, "new_objective_weight": 0.0}
    extended_active = {**_DEFAULT_EVALUATION_PARAMS, "new_objective_weight": 2.5}
    with pytest.raises(ValueError, match="new_objective_weight"):
        store.prepare_resume(
            expected_budget=expected_budget,
            expected_evaluation_params=extended_active,
            default_evaluation_params=extended_defaults,
        )

    # Boolean vs integer budget fields must not silently match (e.g., True vs 1).
    with pytest.raises(ValueError, match="run_stage_2"):
        store.prepare_resume(
            expected_budget={**expected_budget, "run_stage_2": 0},
            expected_evaluation_params=_DEFAULT_EVALUATION_PARAMS,
            default_evaluation_params=_DEFAULT_EVALUATION_PARAMS,
        )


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


def test_prepare_resume_enforces_active_high_load_threshold_hybrid_fraction_and_malformed_weight(
    tmp_path: Path,
):
    output_path = tmp_path / "hybrid_high_load.jsonl"
    store = BenchmarkStore(output_path)
    active_evaluation_params = {
        **_DEFAULT_EVALUATION_PARAMS,
        "high_load_penalty_weight": 500.0,
        "high_load_threshold": 0.75,
    }
    hybrid_budget = {
        "stage_1_time_limit": 10.0,
        "stage_1a_time_fraction": 0.5,
        "run_stage_2": False,
        "enforce_single_thread": True,
    }
    store.append(
        _make_record(
            algorithm_name="ACO+SA",
            budget=hybrid_budget,
            evaluation_params=active_evaluation_params,
        )
    )

    with pytest.raises(ValueError, match="high_load_threshold"):
        store.prepare_resume(
            expected_budget=hybrid_budget,
            expected_evaluation_params={**active_evaluation_params, "high_load_threshold": 0.8},
            default_evaluation_params=_DEFAULT_EVALUATION_PARAMS,
        )

    with pytest.raises(ValueError, match="stage_1a_time_fraction"):
        store.prepare_resume(
            expected_budget={**hybrid_budget, "stage_1a_time_fraction": 0.35},
            expected_evaluation_params=active_evaluation_params,
            default_evaluation_params=_DEFAULT_EVALUATION_PARAMS,
        )

    # Malformed non-numeric weight in existing JSONL raises ValueError (never TypeError).
    malformed_path = tmp_path / "malformed_weight.jsonl"
    malformed_store = BenchmarkStore(malformed_path)
    malformed_store.append(
        _make_record(
            budget=hybrid_budget,
            evaluation_params={
                **_DEFAULT_EVALUATION_PARAMS,
                "high_load_penalty_weight": "not_a_number",
            },
        )
    )
    with pytest.raises(ValueError, match="high_load_penalty_weight"):
        malformed_store.prepare_resume(
            expected_budget=hybrid_budget,
            expected_evaluation_params=_DEFAULT_EVALUATION_PARAMS,
            default_evaluation_params=_DEFAULT_EVALUATION_PARAMS,
        )


def test_prepare_resume_rejects_unexpected_obsolete_or_renamed_keys_in_existing_records(
    tmp_path: Path,
):
    expected_budget = {
        "stage_1_time_limit": 10.0,
        "stage_1a_time_fraction": 0.5,
        "run_stage_2": False,
        "enforce_single_thread": True,
    }

    # Unexpected/obsolete key in record.budget (including None value) must be rejected.
    obsolete_budget_store = BenchmarkStore(tmp_path / "obsolete_budget.jsonl")
    obsolete_budget_store.append(_make_record(budget={**expected_budget, "legacy_timeout": None}))
    with pytest.raises(ValueError, match="unexpected budget key 'legacy_timeout'"):
        obsolete_budget_store.prepare_resume(
            expected_budget=expected_budget,
            expected_evaluation_params=_DEFAULT_EVALUATION_PARAMS,
            default_evaluation_params=_DEFAULT_EVALUATION_PARAMS,
        )

    # Unexpected/renamed key in record.evaluation_params must be rejected.
    obsolete_evaluation_store = BenchmarkStore(tmp_path / "obsolete_evaluation.jsonl")
    obsolete_evaluation_store.append(
        _make_record(
            budget=expected_budget,
            evaluation_params={**_DEFAULT_EVALUATION_PARAMS, "renamed_weight": 1.0},
        )
    )
    with pytest.raises(ValueError, match="unexpected evaluation_params key 'renamed_weight'"):
        obsolete_evaluation_store.prepare_resume(
            expected_budget=expected_budget,
            expected_evaluation_params=_DEFAULT_EVALUATION_PARAMS,
            default_evaluation_params=_DEFAULT_EVALUATION_PARAMS,
        )


def test_prepare_resume_enforces_two_way_stage_1a_fraction_and_callable_budget(tmp_path: Path):
    base_budget = {
        "stage_1_time_limit": 10.0,
        "stage_1a_time_fraction": None,
        "run_stage_2": False,
        "enforce_single_thread": True,
    }
    hybrid_budget = {**base_budget, "stage_1a_time_fraction": 0.5}

    non_hybrid_store = BenchmarkStore(tmp_path / "non_hybrid.jsonl")
    non_hybrid_store.append(_make_record(algorithm_name="DSATUR", budget=base_budget))
    with pytest.raises(ValueError, match="stage_1a_time_fraction"):
        non_hybrid_store.prepare_resume(
            expected_budget=hybrid_budget,
            expected_evaluation_params=_DEFAULT_EVALUATION_PARAMS,
            default_evaluation_params=_DEFAULT_EVALUATION_PARAMS,
        )

    hybrid_store = BenchmarkStore(tmp_path / "hybrid.jsonl")
    hybrid_store.append(_make_record(algorithm_name="ACO+SA", budget=hybrid_budget))
    with pytest.raises(ValueError, match="stage_1a_time_fraction"):
        hybrid_store.prepare_resume(
            expected_budget=base_budget,
            expected_evaluation_params=_DEFAULT_EVALUATION_PARAMS,
            default_evaluation_params=_DEFAULT_EVALUATION_PARAMS,
        )

    mixed_store = BenchmarkStore(tmp_path / "mixed.jsonl")
    mixed_store.append(_make_record(algorithm_name="DSATUR", base_seed=1, budget=base_budget))
    mixed_store.append(_make_record(algorithm_name="ACO+SA", base_seed=2, budget=hybrid_budget))

    state = mixed_store.prepare_resume(
        expected_budget=lambda record: (
            hybrid_budget if record.algorithm["name"] == "ACO+SA" else base_budget
        ),
        expected_evaluation_params=_DEFAULT_EVALUATION_PARAMS,
        default_evaluation_params=_DEFAULT_EVALUATION_PARAMS,
    )
    assert state.existing_record_count == 2
    assert state.completed_keys == frozenset(
        {("UET_242_1", "DSATUR", 1), ("UET_242_1", "ACO+SA", 2)}
    )

    with pytest.raises(ValueError, match="stage_1a_time_fraction"):
        mixed_store.prepare_resume(
            expected_budget=lambda record: (
                {**base_budget, "stage_1a_time_fraction": 0.35}
                if record.algorithm["name"] == "ACO+SA"
                else base_budget
            ),
            expected_evaluation_params=_DEFAULT_EVALUATION_PARAMS,
            default_evaluation_params=_DEFAULT_EVALUATION_PARAMS,
        )
