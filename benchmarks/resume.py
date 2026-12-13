"""Resume compatibility verification and key recovery for JSONL benchmark stores."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import solvers
from benchmarks.catalog import AlgorithmConfig
from benchmarks.store import BenchmarkStore, StoredBenchmarkRecord

RunKey = tuple[str, str, int]


@dataclass(frozen=True, slots=True)
class ResumeState:
    """Summary of completed runs recovered from an existing JSONL output file."""

    completed_keys: frozenset[RunKey]
    existing_record_count: int
    repaired_truncated_tail: bool


class _BudgetPolicy(Protocol):
    def to_budget_dict(self, *, stage_1a_time_fraction: float | None = None) -> dict[str, Any]: ...


def _is_positive_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and float(value) > 0.0


def _values_match(left: Any, right: Any) -> bool:
    if left is None or right is None:
        return left is right
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left is right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return math.isclose(float(left), float(right), rel_tol=1e-9, abs_tol=1e-9)
    return bool(left == right)


def _require_matching_field(
    entry: StoredBenchmarkRecord,
    field_name: str,
    existing_value: Any,
    current_value: Any,
    *,
    output_path: Path,
) -> None:
    if not _values_match(existing_value, current_value):
        raise ValueError(
            f"Cannot resume {output_path}: record at line {entry.line_number} used "
            f"{field_name}={existing_value!r}, but current run uses {current_value!r}"
        )


def _verify_mapping_matches(
    entry: StoredBenchmarkRecord,
    *,
    section_name: str,
    existing_values: Mapping[str, Any],
    expected_values: Mapping[str, Any],
    output_path: Path,
) -> None:
    for field_name in sorted(set(expected_values.keys()) | set(existing_values.keys())):
        if field_name not in expected_values:
            raise ValueError(
                f"Cannot resume {output_path}: record at line {entry.line_number} has unexpected "
                f"{section_name} key {field_name!r}={existing_values[field_name]!r}"
            )
        _require_matching_field(
            entry,
            field_name,
            existing_values.get(field_name),
            expected_values[field_name],
            output_path=output_path,
        )


def _normalize_existing_evaluation_params(
    existing_evaluation_params: Mapping[str, Any],
    *,
    expected_evaluation_params: Mapping[str, Any],
    default_evaluation_params: Mapping[str, Any],
) -> dict[str, Any]:
    normalized = dict(existing_evaluation_params)
    active_weight = expected_evaluation_params.get("high_load_penalty_weight", 0.0)
    existing_weight = existing_evaluation_params.get(
        "high_load_penalty_weight",
        default_evaluation_params.get("high_load_penalty_weight", 0.0),
    )
    high_load_active = _is_positive_number(active_weight) or _is_positive_number(existing_weight)
    for field_name, expected_value in expected_evaluation_params.items():
        if field_name == "penalty_decay_base" and field_name not in normalized:
            normalized[field_name] = expected_value
        elif field_name == "high_load_threshold" and not high_load_active:
            normalized[field_name] = expected_value
        elif field_name not in normalized:
            normalized[field_name] = default_evaluation_params.get(field_name)
    return normalized


def _verify_entry_resume_compatibility(
    entry: StoredBenchmarkRecord,
    *,
    expected_budget: Mapping[str, Any],
    expected_evaluation_params: Mapping[str, Any],
    default_evaluation_params: Mapping[str, Any],
    output_path: Path,
) -> None:
    record = entry.record
    _verify_mapping_matches(
        entry,
        section_name="budget",
        existing_values=record.budget,
        expected_values=expected_budget,
        output_path=output_path,
    )
    normalized_evaluation_params = _normalize_existing_evaluation_params(
        record.evaluation_params,
        expected_evaluation_params=expected_evaluation_params,
        default_evaluation_params=default_evaluation_params,
    )
    _verify_mapping_matches(
        entry,
        section_name="evaluation_params",
        existing_values=normalized_evaluation_params,
        expected_values=expected_evaluation_params,
        output_path=output_path,
    )


def prepare_resume_state(
    store: BenchmarkStore,
    *,
    algorithms: Sequence[AlgorithmConfig],
    budget_policy: _BudgetPolicy,
    evaluation_params: solvers.EvaluationParams,
) -> ResumeState:
    """Repair any crashed trailing JSONL line, verify compatibility, and collect completed keys."""
    repair_result = store.load_and_repair_tail()
    algorithms_by_name = {algorithm.name: algorithm for algorithm in algorithms}
    expected_evaluation_params = evaluation_params.to_dict()
    default_evaluation_params = solvers.EvaluationParams().to_dict()

    completed_keys: set[RunKey] = set()
    for entry in repair_result.entries:
        record = entry.record
        algorithm_name = record.algorithm.get("name")
        if not isinstance(algorithm_name, str):
            raise ValueError(f"Existing record in {store.path} is missing algorithm.name")
        matching_algorithm = algorithms_by_name.get(algorithm_name)
        expected_fraction = (
            matching_algorithm.stage_1a_time_fraction
            if matching_algorithm is not None
            else record.algorithm.get("stage_1a_time_fraction")
        )
        expected_budget = budget_policy.to_budget_dict(stage_1a_time_fraction=expected_fraction)
        _verify_entry_resume_compatibility(
            entry,
            expected_budget=expected_budget,
            expected_evaluation_params=expected_evaluation_params,
            default_evaluation_params=default_evaluation_params,
            output_path=store.path,
        )
        completed_keys.add((record.instance_name, algorithm_name, record.base_seed))

    return ResumeState(
        completed_keys=frozenset(completed_keys),
        existing_record_count=len(repair_result.entries),
        repaired_truncated_tail=repair_result.repaired_truncated_tail,
    )


__all__ = [
    "ResumeState",
    "RunKey",
    "prepare_resume_state",
]
