"""Append-only JSONL benchmark result store with crash-tail repair and --resume checks."""

from __future__ import annotations

import copy
import json
import math
import os
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_RESULTS_DIRECTORY = Path("results")
RunKey = tuple[str, str, int]

_REQUIRED_RECORD_FIELDS = frozenset(
    {
        "git_commit",
        "timestamp",
        "instance_name",
        "dataset_metadata",
        "baseline",
        "algorithm",
        "evaluation_params",
        "room_params",
        "base_seed",
        "budget",
        "stage_1",
        "stage_2",
    }
)


def validate_seed(seed: Any) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"base_seed must be an integer, got {seed!r}")
    return seed


def _require_mapping_field(
    payload: Mapping[str, Any],
    field_name: str,
    *,
    allow_none: bool = False,
) -> dict[str, Any] | None:
    value = payload[field_name]
    if value is None and allow_none:
        return None
    if not isinstance(value, Mapping):
        raise ValueError(f"{field_name} must be a JSON object, got {type(value).__name__}")
    return copy.deepcopy(dict(value))


def _require_string_field(
    payload: Mapping[str, Any],
    field_name: str,
    *,
    allow_none: bool = False,
) -> str | None:
    value = payload[field_name]
    if value is None and allow_none:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string, got {type(value).__name__}")
    return value


@dataclass(frozen=True, slots=True)
class BenchmarkRecord:
    """One persisted JSONL record for a completed (instance, algorithm, seed) run."""

    git_commit: str | None
    timestamp: str
    instance_name: str
    dataset_metadata: dict[str, Any]
    baseline: dict[str, Any] | None
    algorithm: dict[str, Any]
    evaluation_params: dict[str, Any]
    room_params: dict[str, Any] | None
    base_seed: int
    budget: dict[str, Any]
    stage_1: dict[str, Any]
    stage_2: dict[str, Any] | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize this benchmark record into a detached JSON-compatible dictionary."""
        return {
            "git_commit": self.git_commit,
            "timestamp": self.timestamp,
            "instance_name": self.instance_name,
            "dataset_metadata": copy.deepcopy(self.dataset_metadata),
            "baseline": copy.deepcopy(self.baseline),
            "algorithm": copy.deepcopy(self.algorithm),
            "evaluation_params": copy.deepcopy(self.evaluation_params),
            "room_params": copy.deepcopy(self.room_params),
            "base_seed": self.base_seed,
            "budget": copy.deepcopy(self.budget),
            "stage_1": copy.deepcopy(self.stage_1),
            "stage_2": copy.deepcopy(self.stage_2),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> BenchmarkRecord:
        """Reconstruct and validate a BenchmarkRecord from a parsed JSON dictionary."""
        missing_fields = sorted(_REQUIRED_RECORD_FIELDS - set(payload.keys()))
        if missing_fields:
            raise ValueError(f"BenchmarkRecord payload missing required fields: {missing_fields}")
        base_seed = validate_seed(payload["base_seed"])
        git_commit = _require_string_field(payload, "git_commit", allow_none=True)
        timestamp = _require_string_field(payload, "timestamp")
        instance_name = _require_string_field(payload, "instance_name")
        dataset_metadata = _require_mapping_field(payload, "dataset_metadata")
        baseline = _require_mapping_field(payload, "baseline", allow_none=True)
        algorithm = _require_mapping_field(payload, "algorithm")
        evaluation_params = _require_mapping_field(payload, "evaluation_params")
        room_params = _require_mapping_field(payload, "room_params", allow_none=True)
        budget = _require_mapping_field(payload, "budget")
        stage_1 = _require_mapping_field(payload, "stage_1")
        stage_2 = _require_mapping_field(payload, "stage_2", allow_none=True)
        assert timestamp is not None
        assert instance_name is not None
        assert dataset_metadata is not None
        assert algorithm is not None
        assert evaluation_params is not None
        assert budget is not None
        assert stage_1 is not None
        return cls(
            git_commit=git_commit,
            timestamp=timestamp,
            instance_name=instance_name,
            dataset_metadata=dataset_metadata,
            baseline=baseline,
            algorithm=algorithm,
            evaluation_params=evaluation_params,
            room_params=room_params,
            base_seed=base_seed,
            budget=budget,
            stage_1=stage_1,
            stage_2=stage_2,
        )


@dataclass(frozen=True, slots=True)
class ResumeState:
    """Summary of completed runs recovered from an existing JSONL output file."""

    completed_keys: frozenset[RunKey]
    existing_record_count: int
    repaired_truncated_tail: bool


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temp_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    temp_path = Path(temp_name)
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise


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
    field_name: str,
    existing_value: Any,
    current_value: Any,
    *,
    line_number: int,
    output_path: Path,
) -> None:
    if not _values_match(existing_value, current_value):
        raise ValueError(
            f"Cannot resume {output_path}: record at line {line_number} used "
            f"{field_name}={existing_value!r}, but current run uses {current_value!r}"
        )


def _parse_record_line(
    stripped_line: str,
    *,
    output_path: Path,
    line_number: int,
) -> BenchmarkRecord:
    try:
        parsed = json.loads(stripped_line)
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON at {output_path}:{line_number}: {error}") from error
    if not isinstance(parsed, Mapping):
        raise ValueError(f"Expected JSON object at {output_path}:{line_number}")
    return BenchmarkRecord.from_dict(parsed)


def _verify_resume_compatibility(
    record: BenchmarkRecord,
    *,
    expected_budget: Mapping[str, Any] | Callable[[BenchmarkRecord], Mapping[str, Any]],
    expected_evaluation_params: Mapping[str, Any],
    default_evaluation_params: Mapping[str, Any],
    line_number: int,
    output_path: Path,
) -> None:
    resolved_expected_budget = (
        expected_budget(record) if callable(expected_budget) else expected_budget
    )
    for field_name in sorted(set(resolved_expected_budget.keys()) | set(record.budget.keys())):
        if field_name not in resolved_expected_budget:
            raise ValueError(
                f"Cannot resume {output_path}: record at line {line_number} has unexpected "
                f"budget key {field_name!r}={record.budget[field_name]!r}"
            )
        current_value = resolved_expected_budget[field_name]
        existing_value = record.budget.get(field_name)
        _require_matching_field(
            field_name,
            existing_value,
            current_value,
            line_number=line_number,
            output_path=output_path,
        )

    existing_evaluation_params = record.evaluation_params
    active_weight = expected_evaluation_params.get("high_load_penalty_weight", 0.0)
    existing_weight = existing_evaluation_params.get(
        "high_load_penalty_weight",
        default_evaluation_params.get("high_load_penalty_weight", 0.0),
    )
    high_load_active = _is_positive_number(active_weight) or _is_positive_number(existing_weight)

    for field_name in sorted(
        set(expected_evaluation_params.keys()) | set(existing_evaluation_params.keys())
    ):
        if field_name not in expected_evaluation_params:
            raise ValueError(
                f"Cannot resume {output_path}: record at line {line_number} has unexpected "
                f"evaluation_params key {field_name!r}={existing_evaluation_params[field_name]!r}"
            )
        current_value = expected_evaluation_params[field_name]
        if field_name == "penalty_decay_base" and field_name not in existing_evaluation_params:
            continue
        if field_name == "high_load_threshold" and not high_load_active:
            continue
        existing_value = existing_evaluation_params.get(
            field_name, default_evaluation_params.get(field_name)
        )
        _require_matching_field(
            field_name,
            existing_value,
            current_value,
            line_number=line_number,
            output_path=output_path,
        )


class BenchmarkStore:
    """Append-only JSONL benchmark store with atomic tail repair and structural resume checks."""

    def __init__(self, path: Path) -> None:
        if path.exists() and path.is_dir():
            raise ValueError(f"BenchmarkStore path must be a file path, got directory {path}")
        self._path = path

    @property
    def path(self) -> Path:
        """Return the underlying JSONL file path."""
        return self._path

    def append(self, record: BenchmarkRecord) -> None:
        """Append one BenchmarkRecord as a strict JSON line and flush immediately."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(record.to_dict(), allow_nan=False)
        with self._path.open("a", encoding="utf-8") as handle:
            handle.write(serialized + "\n")
            handle.flush()

    def load(self) -> list[BenchmarkRecord]:
        """Load and validate all BenchmarkRecord entries from the JSONL file."""
        records: list[BenchmarkRecord] = []
        with self._path.open("r", encoding="utf-8") as handle:
            for line_number, raw_line in enumerate(handle, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                records.append(
                    _parse_record_line(
                        stripped,
                        output_path=self._path,
                        line_number=line_number,
                    )
                )
        return records

    def prepare_resume(
        self,
        *,
        expected_budget: Mapping[str, Any] | Callable[[BenchmarkRecord], Mapping[str, Any]],
        expected_evaluation_params: Mapping[str, Any],
        default_evaluation_params: Mapping[str, Any] | None = None,
    ) -> ResumeState:
        """Validate existing JSONL records for --resume, atomically repairing a truncated tail."""
        if not self._path.exists():
            return ResumeState(
                completed_keys=frozenset(),
                existing_record_count=0,
                repaired_truncated_tail=False,
            )

        raw_text = self._path.read_text(encoding="utf-8")
        raw_lines = raw_text.splitlines(keepends=True)
        non_empty_indices = [index for index, line in enumerate(raw_lines) if line.strip()]
        if not non_empty_indices:
            return ResumeState(
                completed_keys=frozenset(),
                existing_record_count=0,
                repaired_truncated_tail=False,
            )

        defaults = default_evaluation_params if default_evaluation_params is not None else {}
        last_non_empty_index = non_empty_indices[-1]
        valid_records: list[BenchmarkRecord] = []
        valid_lines: list[str] = []
        repaired_truncated_tail = False

        for index, raw_line in enumerate(raw_lines):
            stripped = raw_line.strip()
            if not stripped:
                continue
            line_number = index + 1
            try:
                record = _parse_record_line(
                    stripped,
                    output_path=self._path,
                    line_number=line_number,
                )
            except ValueError as error:
                if index == last_non_empty_index:
                    repaired_truncated_tail = True
                    break
                raise ValueError(
                    f"Corrupt non-final JSONL record at {self._path}:{line_number}: {error}"
                ) from error

            _verify_resume_compatibility(
                record,
                expected_budget=expected_budget,
                expected_evaluation_params=expected_evaluation_params,
                default_evaluation_params=defaults,
                line_number=line_number,
                output_path=self._path,
            )
            valid_records.append(record)
            valid_lines.append(raw_line if raw_line.endswith("\n") else raw_line + "\n")

        if repaired_truncated_tail or (
            valid_lines and not raw_lines[last_non_empty_index].endswith("\n")
        ):
            _atomic_write_text(self._path, "".join(valid_lines))

        completed_keys: set[RunKey] = set()
        for record in valid_records:
            algorithm_name = record.algorithm.get("name")
            if not isinstance(algorithm_name, str):
                raise ValueError(f"Existing record in {self._path} is missing algorithm.name")
            completed_keys.add((record.instance_name, algorithm_name, record.base_seed))

        return ResumeState(
            completed_keys=frozenset(completed_keys),
            existing_record_count=len(valid_records),
            repaired_truncated_tail=repaired_truncated_tail,
        )


__all__ = [
    "DEFAULT_RESULTS_DIRECTORY",
    "BenchmarkRecord",
    "BenchmarkStore",
    "ResumeState",
    "RunKey",
    "validate_seed",
]
