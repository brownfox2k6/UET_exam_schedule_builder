"""Resume compatibility verification and key recovery for JSONL benchmark stores."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from benchmarks.store import BenchmarkStore, StoredBenchmarkRecord

RunKey = tuple[str, str, int]


@dataclass(frozen=True, slots=True)
class ResumeState:
    """Summary of completed runs recovered from an existing JSONL output file."""

    completed_keys: frozenset[RunKey]
    existing_record_count: int
    repaired_truncated_tail: bool


@dataclass(frozen=True, slots=True)
class ExpectedResumeConfig:
    """Snapshotted run-level and per-algorithm config expected when resuming a suite."""

    base_budget: Mapping[str, Any]
    evaluation_params: Mapping[str, Any]
    room_params: Mapping[str, Any] | None
    algorithms_by_name: Mapping[str, Mapping[str, Any]]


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
    field_prefix: str = "",
) -> None:
    for field_name in sorted(set(expected_values.keys()) | set(existing_values.keys())):
        qualified_name = f"{field_prefix}.{field_name}" if field_prefix else field_name
        if field_name not in expected_values:
            raise ValueError(
                f"Cannot resume {output_path}: record at line {entry.line_number} has unexpected "
                f"{section_name} key {qualified_name!r}={existing_values[field_name]!r}"
            )
        if field_name not in existing_values:
            raise ValueError(
                f"Cannot resume {output_path}: record at line {entry.line_number} is missing "
                f"{section_name} key {qualified_name!r}"
            )
        existing_value = existing_values[field_name]
        expected_value = expected_values[field_name]
        if isinstance(existing_value, Mapping) and isinstance(expected_value, Mapping):
            _verify_mapping_matches(
                entry,
                section_name=section_name,
                existing_values=existing_value,
                expected_values=expected_value,
                output_path=output_path,
                field_prefix=qualified_name,
            )
        else:
            _require_matching_field(
                entry,
                qualified_name,
                existing_value,
                expected_value,
                output_path=output_path,
            )


def _verify_optional_mapping_matches(
    entry: StoredBenchmarkRecord,
    *,
    section_name: str,
    existing_values: Mapping[str, Any] | None,
    expected_values: Mapping[str, Any] | None,
    output_path: Path,
) -> None:
    if existing_values is None or expected_values is None:
        _require_matching_field(
            entry,
            section_name,
            existing_values,
            expected_values,
            output_path=output_path,
        )
        return
    _verify_mapping_matches(
        entry,
        section_name=section_name,
        existing_values=existing_values,
        expected_values=expected_values,
        output_path=output_path,
    )


def _verify_entry_resume_compatibility(
    entry: StoredBenchmarkRecord,
    *,
    expected_budget: Mapping[str, Any],
    expected_evaluation_params: Mapping[str, Any],
    expected_room_params: Mapping[str, Any] | None,
    expected_algorithm: Mapping[str, Any] | None,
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
    _verify_mapping_matches(
        entry,
        section_name="evaluation_params",
        existing_values=record.evaluation_params,
        expected_values=expected_evaluation_params,
        output_path=output_path,
    )
    _verify_optional_mapping_matches(
        entry,
        section_name="room_params",
        existing_values=record.room_params,
        expected_values=expected_room_params,
        output_path=output_path,
    )
    if expected_algorithm is not None:
        _verify_mapping_matches(
            entry,
            section_name="algorithm",
            existing_values=record.algorithm,
            expected_values=expected_algorithm,
            output_path=output_path,
            field_prefix="algorithm",
        )


def prepare_resume_state(
    store: BenchmarkStore,
    *,
    expected: ExpectedResumeConfig,
) -> ResumeState:
    """Repair any crashed trailing JSONL line, verify compatibility, and collect completed keys."""
    repair_result = store.load_and_repair_tail()

    completed_keys: set[RunKey] = set()
    for entry in repair_result.entries:
        record = entry.record
        algorithm_name = record.algorithm.get("name")
        if not isinstance(algorithm_name, str):
            raise ValueError(f"Existing record in {store.path} is missing algorithm.name")
        expected_algorithm = expected.algorithms_by_name.get(algorithm_name)
        expected_fraction = (
            expected_algorithm["stage_1a_time_fraction"]
            if expected_algorithm is not None
            else record.algorithm.get("stage_1a_time_fraction")
        )
        expected_budget = {
            **expected.base_budget,
            "stage_1a_time_fraction": expected_fraction,
        }
        _verify_entry_resume_compatibility(
            entry,
            expected_budget=expected_budget,
            expected_evaluation_params=expected.evaluation_params,
            expected_room_params=expected.room_params,
            expected_algorithm=expected_algorithm,
            output_path=store.path,
        )
        completed_keys.add((record.instance_name, algorithm_name, record.base_seed))

    return ResumeState(
        completed_keys=frozenset(completed_keys),
        existing_record_count=len(repair_result.entries),
        repaired_truncated_tail=repair_result.repaired_truncated_tail,
    )


__all__ = [
    "ExpectedResumeConfig",
    "ResumeState",
    "RunKey",
    "prepare_resume_state",
]
