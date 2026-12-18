"""Capacitated Toronto (Carter Version I) benchmark dataset loader and evaluator."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import solvers

DEFAULT_TORONTO_DATASET_DIRECTORY = Path(__file__).resolve().parent / "datasets" / "toronto"
TORONTO_SECONDS_PER_DAY = 86_400
TORONTO_DECAY_BASE = 2.0
TORONTO_MAX_PENALTY_DAYS = 6.0
TORONTO_RAW_TO_CARTER_FACTOR = 16.0
TORONTO_SYNTHETIC_ROOM_CODE = "TORONTO_SLOT"
TORONTO_SYNTHETIC_CAMPUS_CODE = "TORONTO"
_CARTER_GAP_WEIGHTS: Mapping[int, float] = MappingProxyType(
    {
        1: 16.0,
        2: 8.0,
        3: 4.0,
        4: 2.0,
        5: 1.0,
    }
)


@dataclass(frozen=True, slots=True)
class TorontoInstanceSpecification:
    """Published Capacitated Toronto Version I instance specification."""

    name: str
    accepted_stems: tuple[str, ...]
    published_exams: int
    published_students: int
    published_enrollments: int
    published_conflict_density: float
    num_slots: int
    slot_capacity: int


_TORONTO_SPECIFICATIONS_LIST: tuple[TorontoInstanceSpecification, ...] = (
    TorontoInstanceSpecification(
        name="car91",
        accepted_stems=("car-s-91", "car91"),
        published_exams=682,
        published_students=16_925,
        published_enrollments=56_877,
        published_conflict_density=0.13,
        num_slots=51,
        slot_capacity=1_550,
    ),
    TorontoInstanceSpecification(
        name="car92",
        accepted_stems=("car-f-92", "car92"),
        published_exams=543,
        published_students=18_419,
        published_enrollments=55_522,
        published_conflict_density=0.14,
        num_slots=32,
        slot_capacity=2_000,
    ),
    TorontoInstanceSpecification(
        name="ear83",
        accepted_stems=("ear-f-83", "ear83"),
        published_exams=190,
        published_students=1_125,
        published_enrollments=8_109,
        published_conflict_density=0.27,
        num_slots=24,
        slot_capacity=350,
    ),
    TorontoInstanceSpecification(
        name="hec92",
        accepted_stems=("hec-s-92", "hec92"),
        published_exams=81,
        published_students=2_823,
        published_enrollments=10_632,
        published_conflict_density=0.42,
        num_slots=18,
        slot_capacity=650,
    ),
    TorontoInstanceSpecification(
        name="kfu93",
        accepted_stems=("kfu-s-93", "kfu93"),
        published_exams=461,
        published_students=5_349,
        published_enrollments=25_113,
        published_conflict_density=0.06,
        num_slots=20,
        slot_capacity=1_955,
    ),
    TorontoInstanceSpecification(
        name="lse91",
        accepted_stems=("lse-f-91", "lse91"),
        published_exams=381,
        published_students=2_726,
        published_enrollments=10_918,
        published_conflict_density=0.06,
        num_slots=18,
        slot_capacity=635,
    ),
    TorontoInstanceSpecification(
        name="pur93",
        accepted_stems=("pur-s-93", "pur93"),
        published_exams=2_419,
        published_students=30_032,
        published_enrollments=120_681,
        published_conflict_density=0.03,
        num_slots=42,
        slot_capacity=5_000,
    ),
    TorontoInstanceSpecification(
        name="rye93",
        accepted_stems=("rye-s-93", "rye-f-92", "rye93", "rye92"),
        published_exams=486,
        published_students=11_483,
        published_enrollments=45_051,
        published_conflict_density=0.07,
        num_slots=23,
        slot_capacity=2_055,
    ),
    TorontoInstanceSpecification(
        name="sta83",
        accepted_stems=("sta-f-83", "sta83"),
        published_exams=139,
        published_students=611,
        published_enrollments=5_751,
        published_conflict_density=0.14,
        num_slots=13,
        slot_capacity=465,
    ),
    TorontoInstanceSpecification(
        name="tre92",
        accepted_stems=("tre-s-92", "tre92"),
        published_exams=261,
        published_students=4_360,
        published_enrollments=14_901,
        published_conflict_density=0.18,
        num_slots=35,
        slot_capacity=655,
    ),
    TorontoInstanceSpecification(
        name="uta92",
        accepted_stems=("uta-s-92", "uta92"),
        published_exams=622,
        published_students=21_266,
        published_enrollments=58_979,
        published_conflict_density=0.13,
        num_slots=35,
        slot_capacity=2_800,
    ),
    TorontoInstanceSpecification(
        name="ute92",
        accepted_stems=("ute-s-92", "ute92"),
        published_exams=184,
        published_students=2_750,
        published_enrollments=11_793,
        published_conflict_density=0.08,
        num_slots=10,
        slot_capacity=1_240,
    ),
    TorontoInstanceSpecification(
        name="yor83",
        accepted_stems=("yor-f-83", "yor83"),
        published_exams=181,
        published_students=941,
        published_enrollments=6_034,
        published_conflict_density=0.29,
        num_slots=21,
        slot_capacity=300,
    ),
)

TORONTO_INSTANCE_SPECIFICATIONS: Mapping[str, TorontoInstanceSpecification] = MappingProxyType(
    {specification.name: specification for specification in _TORONTO_SPECIFICATIONS_LIST}
)
TORONTO_INSTANCE_NAMES: tuple[str, ...] = tuple(TORONTO_INSTANCE_SPECIFICATIONS.keys())
_STEM_TO_SPECIFICATION: Mapping[str, TorontoInstanceSpecification] = MappingProxyType(
    {
        alias.lower(): specification
        for specification in _TORONTO_SPECIFICATIONS_LIST
        for alias in (specification.name, *specification.accepted_stems)
    }
)


@dataclass(frozen=True, slots=True)
class ConflictPair:
    """Weighted student-conflict edge between two exams (first_exam < second_exam)."""

    first_exam: int
    second_exam: int
    shared_students: int


@dataclass(frozen=True, slots=True)
class TorontoDatasetMetadata:
    """Structured Capacitated Toronto dataset metadata suitable for JSONL export."""

    dataset: str
    num_exams: int
    num_students: int
    num_active_students: int
    num_enrollments: int
    num_conflict_pairs: int
    conflict_density: float
    num_slots: int
    slot_capacity: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize metadata fields into a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True, slots=True)
class TorontoDataset:
    """Loaded Capacitated Toronto instance mapped onto a Stage-1 ``ProblemData``."""

    problem: solvers.ProblemData
    exams: tuple[solvers.Exam, ...]
    rooms: tuple[solvers.Room, ...]
    slot_timestamps: tuple[int, ...]
    conflict_pairs: tuple[ConflictPair, ...]
    metadata: TorontoDatasetMetadata


@dataclass(frozen=True, slots=True)
class _ParsedTorontoData:
    exam_codes: tuple[str, ...]
    students_by_exam: tuple[tuple[str, ...], ...]
    conflict_pairs: tuple[ConflictPair, ...]
    num_students: int
    num_active_students: int
    num_enrollments: int
    conflict_density: float


def _normalize_toronto_stem(name: str) -> str:
    normalized = name.strip().lower()
    if normalized.endswith((".crs", ".stu")):
        return normalized[:-4]
    return normalized


def get_toronto_instance_specification(name: str) -> TorontoInstanceSpecification:
    """Look up a published Capacitated Toronto specification by canonical name or file stem."""
    specification = _STEM_TO_SPECIFICATION.get(_normalize_toronto_stem(name))
    if specification is None:
        valid_names = ", ".join(TORONTO_INSTANCE_NAMES)
        raise ValueError(
            f"Unknown Toronto instance {name!r}; expected one of [{valid_names}] or a file stem"
        )
    return specification


def _validate_positive_integer(value: int, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field_name} must be a positive integer, got {value!r}")
    return value


def _find_case_insensitive_pair(
    directory: Path,
    candidate_stems: Sequence[str],
) -> tuple[Path, Path] | None:
    if not directory.is_dir():
        return None
    files_by_lower_name = {
        entry.name.lower(): entry for entry in directory.iterdir() if entry.is_file()
    }
    for stem in candidate_stems:
        lower_stem = stem.lower()
        exam_file = files_by_lower_name.get(f"{lower_stem}.crs")
        student_file = files_by_lower_name.get(f"{lower_stem}.stu")
        if exam_file is not None and student_file is not None:
            return exam_file, student_file
    return None


def _resolve_toronto_files(
    source: str | Path,
    *,
    dataset_directory: Path | None,
) -> tuple[Path, Path, TorontoInstanceSpecification | None, str]:
    search_directory = (
        dataset_directory if dataset_directory is not None else DEFAULT_TORONTO_DATASET_DIRECTORY
    )
    candidate_path = Path(source)

    if candidate_path.is_file() and candidate_path.suffix.lower() in {".crs", ".stu"}:
        stem = candidate_path.stem
        pair = _find_case_insensitive_pair(candidate_path.parent, (stem,))
        if pair is None:
            raise FileNotFoundError(
                f"Matching .crs/.stu pair not found for Toronto file: {candidate_path}"
            )
        specification = _STEM_TO_SPECIFICATION.get(stem.lower())
        dataset_name = specification.name if specification is not None else stem
        return pair[0], pair[1], specification, dataset_name

    if candidate_path.suffix == "":
        direct_pair = _find_case_insensitive_pair(candidate_path.parent, (candidate_path.name,))
        if direct_pair is not None:
            specification = _STEM_TO_SPECIFICATION.get(candidate_path.name.lower())
            dataset_name = specification.name if specification is not None else candidate_path.name
            return direct_pair[0], direct_pair[1], specification, dataset_name

    if isinstance(source, str):
        specification = _STEM_TO_SPECIFICATION.get(_normalize_toronto_stem(source))
        if specification is not None:
            pair = _find_case_insensitive_pair(search_directory, specification.accepted_stems)
            if pair is None:
                raise FileNotFoundError(
                    f"Toronto dataset files for {specification.name!r} not found in "
                    f"{search_directory}"
                )
            return pair[0], pair[1], specification, specification.name

    raise FileNotFoundError(f"Toronto dataset not found: {source}")


def _parse_exam_file(exam_path: Path) -> tuple[tuple[str, ...], dict[str, int]]:
    exam_codes: list[str] = []
    expected_counts: dict[str, int] = {}
    for line_number, raw_line in enumerate(
        exam_path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        tokens = raw_line.split()
        if not tokens:
            continue
        if len(tokens) != 2:
            raise ValueError(
                f"{exam_path}:{line_number} must have 2 whitespace-separated fields, "
                f"got {len(tokens)}"
            )
        exam_code, raw_count = tokens
        if exam_code in expected_counts:
            raise ValueError(f"{exam_path}:{line_number} has duplicate exam code {exam_code!r}")
        try:
            student_count = int(raw_count)
        except ValueError as error:
            raise ValueError(
                f"{exam_path}:{line_number} has non-integer student count {raw_count!r}"
            ) from error
        if student_count <= 0:
            raise ValueError(
                f"{exam_path}:{line_number} student count must be positive, got {student_count}"
            )
        exam_codes.append(exam_code)
        expected_counts[exam_code] = student_count

    if not exam_codes:
        raise ValueError(f"Toronto .crs file {exam_path} contains no exams")
    return tuple(exam_codes), expected_counts


def _parse_student_file(
    student_path: Path,
    exam_codes: tuple[str, ...],
    expected_counts: Mapping[str, int],
) -> _ParsedTorontoData:
    exam_index_by_code = {code: index for index, code in enumerate(exam_codes)}
    lines = student_path.read_text(encoding="utf-8").splitlines()
    while lines and not lines[-1].strip():
        lines.pop()

    num_students = len(lines)
    if num_students == 0:
        raise ValueError(f"Toronto .stu file {student_path} contains no students")

    students_by_exam: list[list[str]] = [[] for _ in exam_codes]
    pair_counts: dict[tuple[int, int], int] = defaultdict(int)
    num_active_students = 0
    num_enrollments = 0

    for student_index, raw_line in enumerate(lines):
        tokens = raw_line.split()
        if not tokens:
            continue
        num_active_students += 1
        student_identifier = f"S{student_index + 1}"
        enrolled_indices: list[int] = []
        seen_in_student: set[int] = set()
        for exam_code in tokens:
            exam_index = exam_index_by_code.get(exam_code)
            if exam_index is None:
                raise ValueError(
                    f"{student_path}:{student_index + 1} references unknown exam {exam_code!r}"
                )
            if exam_index in seen_in_student:
                raise ValueError(
                    f"{student_path}:{student_index + 1} lists duplicate exam {exam_code!r}"
                )
            seen_in_student.add(exam_index)
            enrolled_indices.append(exam_index)
            students_by_exam[exam_index].append(student_identifier)
            num_enrollments += 1

        enrolled_indices.sort()
        for first_position in range(len(enrolled_indices)):
            first_exam = enrolled_indices[first_position]
            for second_position in range(first_position + 1, len(enrolled_indices)):
                second_exam = enrolled_indices[second_position]
                pair_counts[(first_exam, second_exam)] += 1

    for exam_index, exam_code in enumerate(exam_codes):
        actual_count = len(students_by_exam[exam_index])
        expected_count = expected_counts[exam_code]
        if actual_count != expected_count:
            raise ValueError(
                f"Exam {exam_code!r} enrollment count mismatch between .crs ({expected_count}) "
                f"and .stu ({actual_count})"
            )

    num_exams = len(exam_codes)
    conflict_pairs = tuple(
        ConflictPair(
            first_exam=first_exam,
            second_exam=second_exam,
            shared_students=shared_students,
        )
        for (first_exam, second_exam), shared_students in sorted(pair_counts.items())
    )
    conflict_density = (
        (2.0 * len(conflict_pairs)) / (num_exams * (num_exams - 1)) if num_exams > 1 else 0.0
    )
    return _ParsedTorontoData(
        exam_codes=exam_codes,
        students_by_exam=tuple(tuple(students) for students in students_by_exam),
        conflict_pairs=conflict_pairs,
        num_students=num_students,
        num_active_students=num_active_students,
        num_enrollments=num_enrollments,
        conflict_density=conflict_density,
    )


def toronto_evaluation_params() -> solvers.EvaluationParams:
    """Return ``EvaluationParams`` aligned with the Carter/Toronto hard-cutoff objective."""
    import solvers

    return solvers.EvaluationParams(
        penalty_decay_base=TORONTO_DECAY_BASE,
        max_penalty_days=TORONTO_MAX_PENALTY_DAYS,
        high_load_penalty_weight=0.0,
    )


def raw_penalty_to_toronto_penalty(raw_proximity_penalty: float, num_students: int) -> float:
    """Convert raw Stage-1 ``SlotEvaluator`` proximity penalty to normalized Toronto penalty."""
    if (
        isinstance(raw_proximity_penalty, bool)
        or not isinstance(raw_proximity_penalty, (int, float))
        or not math.isfinite(float(raw_proximity_penalty))
        or float(raw_proximity_penalty) < 0.0
    ):
        raise ValueError(
            f"raw_proximity_penalty must be a non-negative finite number, "
            f"got {raw_proximity_penalty!r}"
        )
    validated_students = _validate_positive_integer(num_students, "num_students")
    return (TORONTO_RAW_TO_CARTER_FACTOR * float(raw_proximity_penalty)) / validated_students


def evaluate_toronto_penalty(
    dataset: TorontoDataset,
    schedule: Sequence[int],
) -> float:
    """Evaluate the canonical Carter/Toronto normalized proximity penalty independently."""
    num_exams = dataset.metadata.num_exams
    num_slots = dataset.metadata.num_slots
    if len(schedule) != num_exams:
        raise ValueError(
            f"Schedule length ({len(schedule)}) does not match num_exams ({num_exams})"
        )
    for exam_index, slot in enumerate(schedule):
        if isinstance(slot, bool) or not isinstance(slot, int) or not (0 <= slot < num_slots):
            raise ValueError(
                f"Exam {exam_index} assigned invalid slot {slot!r}; expected integer in "
                f"[0, {num_slots})"
            )

    weighted_sum = 0.0
    for conflict_pair in dataset.conflict_pairs:
        slot_gap = abs(schedule[conflict_pair.first_exam] - schedule[conflict_pair.second_exam])
        if slot_gap == 0:
            raise ValueError(
                f"Student Conflict between exam {conflict_pair.first_exam} and exam "
                f"{conflict_pair.second_exam} in slot {schedule[conflict_pair.first_exam]}"
            )
        weight = _CARTER_GAP_WEIGHTS.get(slot_gap)
        if weight is not None:
            weighted_sum += conflict_pair.shared_students * weight
    return weighted_sum / dataset.metadata.num_students


def _decompose_binary_plus_units(slot_capacity: int, unit_rooms: int) -> tuple[int, ...]:
    clamped_units = min(unit_rooms, slot_capacity)
    remainder = slot_capacity - clamped_units
    binary_rooms: list[int] = []
    power = 1
    while remainder > 0:
        if power <= remainder:
            binary_rooms.append(power)
            remainder -= power
            power *= 2
        else:
            binary_rooms.append(remainder)
            remainder = 0
    # Place largest binary capacities first so C++ SubsetSum hits exact targets immediately.
    binary_rooms.sort(reverse=True)
    return tuple(binary_rooms) + (1,) * clamped_units


def _min_rooms_for_size(rooms_descending: Sequence[int], student_count: int) -> int:
    accumulated = 0
    for room_count, capacity in enumerate(rooms_descending, start=1):
        accumulated += capacity
        if accumulated >= student_count:
            return room_count
    return len(rooms_descending) + 1


def _fractional_min_rooms_upper_bound(
    rooms_descending: Sequence[int],
    exam_sizes: Sequence[int],
    slot_capacity: int,
) -> float:
    weighted_items = [
        (_min_rooms_for_size(rooms_descending, size), size)
        for size in exam_sizes
        if size <= slot_capacity
    ]
    weighted_items.sort(key=lambda item: item[0] / item[1], reverse=True)
    remaining_capacity = slot_capacity
    upper_bound = 0.0
    for min_rooms, size in weighted_items:
        if size <= remaining_capacity:
            upper_bound += min_rooms
            remaining_capacity -= size
        else:
            upper_bound += min_rooms * (remaining_capacity / size)
            break
    return upper_bound


def _build_synthetic_room_capacities(
    slot_capacity: int,
    exam_sizes: Sequence[int],
) -> tuple[int, ...]:
    """Build a single-campus room pool whose total seats equal ``slot_capacity``.

    Guarantees two invariants in C++ ``ProblemData`` Pool 0:
    1. Every exam size ``s <= slot_capacity`` is an exact subset sum (zero seat inflation).
    2. For any subset of exams with ``sum(s) <= slot_capacity``, ``sum(min_rooms) <= num_rooms``
       so Pool 0 enforces exact per-slot aggregate seat capacity without artificial room-count
       infeasibility.
    """
    sorted_sizes = sorted(exam_sizes)
    accumulated_students = 0
    max_exams_per_slot = 0
    for size in sorted_sizes:
        if accumulated_students + size <= slot_capacity:
            accumulated_students += size
            max_exams_per_slot += 1
        else:
            break

    unit_rooms = max(1, max_exams_per_slot)
    while True:
        capacities = _decompose_binary_plus_units(slot_capacity, unit_rooms)
        upper_bound = _fractional_min_rooms_upper_bound(capacities, sorted_sizes, slot_capacity)
        if len(capacities) >= math.ceil(upper_bound - 1e-12) or unit_rooms >= slot_capacity:
            return capacities
        unit_rooms = min(slot_capacity, max(unit_rooms + 1, math.ceil(upper_bound)))


def load_toronto_dataset(
    source: str | Path,
    *,
    dataset_directory: Path | None = None,
    num_slots: int | None = None,
    slot_capacity: int | None = None,
) -> TorontoDataset:
    """Load a Capacitated Toronto ``.crs``/``.stu`` instance into a Stage-1 ``ProblemData``."""
    import solvers

    exam_path, student_path, specification, dataset_name = _resolve_toronto_files(
        source,
        dataset_directory=dataset_directory,
    )
    resolved_num_slots = (
        num_slots
        if num_slots is not None
        else (specification.num_slots if specification is not None else None)
    )
    resolved_slot_capacity = (
        slot_capacity
        if slot_capacity is not None
        else (specification.slot_capacity if specification is not None else None)
    )
    if resolved_num_slots is None:
        raise ValueError(
            f"num_slots must be specified for custom Toronto instance {dataset_name!r}"
        )
    if resolved_slot_capacity is None:
        raise ValueError(
            f"slot_capacity must be specified for custom Toronto instance {dataset_name!r}"
        )
    validated_num_slots = _validate_positive_integer(resolved_num_slots, "num_slots")
    validated_slot_capacity = _validate_positive_integer(resolved_slot_capacity, "slot_capacity")

    exam_codes, expected_counts = _parse_exam_file(exam_path)
    parsed = _parse_student_file(student_path, exam_codes, expected_counts)

    slot_timestamps = tuple(
        slot_index * TORONTO_SECONDS_PER_DAY for slot_index in range(validated_num_slots)
    )
    feasible_timestamps = list(slot_timestamps)
    exam_sizes = [len(students) for students in parsed.students_by_exam]
    room_capacities = _build_synthetic_room_capacities(validated_slot_capacity, exam_sizes)
    synthetic_rooms = tuple(
        solvers.Room(
            f"{TORONTO_SYNTHETIC_ROOM_CODE}_{room_index + 1}",
            capacity,
            TORONTO_SYNTHETIC_CAMPUS_CODE,
        )
        for room_index, capacity in enumerate(room_capacities)
    )
    eligible_rooms = [room.code for room in synthetic_rooms]
    exams = tuple(
        solvers.Exam(
            exam_code,
            1,
            [
                solvers.ExamSection(
                    exam_code,
                    list(parsed.students_by_exam[exam_index]),
                    eligible_rooms,
                )
            ],
            feasible_timestamps,
        )
        for exam_index, exam_code in enumerate(parsed.exam_codes)
    )
    problem = solvers.ProblemData(list(exams), list(synthetic_rooms))
    metadata = TorontoDatasetMetadata(
        dataset=dataset_name,
        num_exams=len(exams),
        num_students=parsed.num_students,
        num_active_students=parsed.num_active_students,
        num_enrollments=parsed.num_enrollments,
        num_conflict_pairs=len(parsed.conflict_pairs),
        conflict_density=parsed.conflict_density,
        num_slots=validated_num_slots,
        slot_capacity=validated_slot_capacity,
    )
    return TorontoDataset(
        problem=problem,
        exams=exams,
        rooms=synthetic_rooms,
        slot_timestamps=slot_timestamps,
        conflict_pairs=parsed.conflict_pairs,
        metadata=metadata,
    )


__all__ = [
    "DEFAULT_TORONTO_DATASET_DIRECTORY",
    "TORONTO_DECAY_BASE",
    "TORONTO_INSTANCE_NAMES",
    "TORONTO_INSTANCE_SPECIFICATIONS",
    "TORONTO_MAX_PENALTY_DAYS",
    "TORONTO_RAW_TO_CARTER_FACTOR",
    "TORONTO_SECONDS_PER_DAY",
    "TORONTO_SYNTHETIC_CAMPUS_CODE",
    "TORONTO_SYNTHETIC_ROOM_CODE",
    "ConflictPair",
    "TorontoDataset",
    "TorontoDatasetMetadata",
    "TorontoInstanceSpecification",
    "evaluate_toronto_penalty",
    "get_toronto_instance_specification",
    "load_toronto_dataset",
    "raw_penalty_to_toronto_penalty",
    "toronto_evaluation_params",
]
