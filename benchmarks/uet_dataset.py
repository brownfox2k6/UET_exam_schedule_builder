"""UET benchmark dataset loader and official-schedule baseline evaluator."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import solvers

ExamGrouping = Literal["by_section", "by_exam_and_timestamp"]

DEFAULT_UET_DATASET_DIRECTORY = Path(__file__).resolve().parent / "datasets" / "uet"
ORAL_EXAM_FORMAT = "VĐ"
SECONDS_PER_DAY = 86400.0
_VALID_GROUPINGS: frozenset[str] = frozenset({"by_section", "by_exam_and_timestamp"})


@dataclass(frozen=True, slots=True)
class SectionRecord:
    """Normalized section metadata retained for official-schedule baseline evaluation."""

    code: str
    exam_code: str
    exam_name: str
    credits: int
    campus: str
    exam_format: str
    single_room: bool
    actual_timestamp: int
    actual_datetime: str
    actual_rooms: tuple[str, ...]
    feasible_rooms: tuple[str, ...]
    students: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _ExamGroup:
    code: str
    actual_timestamp: int
    sections: tuple[SectionRecord, ...]


@dataclass(slots=True)
class _PoolLoad:
    seats: int = 0
    min_rooms: int = 0


@dataclass(frozen=True, slots=True)
class _PoolLimit:
    seats: int
    rooms: int


@dataclass(frozen=True, slots=True)
class UetDatasetMetadata:
    """Structured dataset summary and active modeling options suitable for JSON export."""

    dataset: str
    num_exams: int
    num_sections: int
    num_students: int
    num_enrollments: int
    num_rooms: int
    num_campuses: int
    num_slots: int
    grouping: ExamGrouping
    use_room_pools: bool
    room_capacity: int | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize metadata fields into a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True, slots=True)
class UetDataset:
    """Loaded UET benchmark instance paired with its official schedule and metadata."""

    problem: solvers.ProblemData
    exams: tuple[solvers.Exam, ...]
    rooms: tuple[solvers.Room, ...]
    slot_timestamps: tuple[int, ...]
    official_schedule: tuple[int, ...]
    exam_sections: tuple[tuple[SectionRecord, ...], ...]
    metadata: UetDatasetMetadata


@dataclass(frozen=True, slots=True)
class OfficialBaseline:
    """Stage-1 and Stage-2 baseline metrics for UET's published exam schedule."""

    proximity_penalty: float
    student_conflicts: int
    student_conflict_pairs: int
    pool_violations: int
    stage1_feasible: bool
    room_count: int | None
    shared_room_conflicts: int | None
    extra_locations: int | None
    unused_capacity: int | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize baseline evaluation metrics into a JSON-compatible dictionary."""
        return asdict(self)


def _resolve_dataset_path(source: str | Path) -> Path:
    candidate = Path(source)
    if candidate.exists():
        return candidate
    if isinstance(source, str) and not source.endswith(".json"):
        named = DEFAULT_UET_DATASET_DIRECTORY / f"{source}.json"
        if named.exists():
            return named
    if candidate.suffix == ".json" and not candidate.is_absolute():
        named = DEFAULT_UET_DATASET_DIRECTORY / candidate.name
        if named.exists():
            return named
    raise FileNotFoundError(f"UET dataset not found: {source}")


def _validate_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an integer, got {value!r}")
    return value


def _validate_positive_int(value: Any, field_name: str) -> int:
    integer = _validate_int(value, field_name)
    if integer <= 0:
        raise ValueError(f"{field_name} must be a positive integer, got {value!r}")
    return integer


def _parse_slots(raw_slots: Any) -> tuple[int, ...]:
    if not isinstance(raw_slots, list) or not raw_slots:
        raise ValueError("Dataset 'slots' must be a non-empty list")
    timestamps: list[int] = []
    for index, entry in enumerate(raw_slots):
        if not isinstance(entry, dict) or "timestamp" not in entry:
            raise ValueError(f"Slot at index {index} must be an object with 'timestamp'")
        timestamps.append(_validate_int(entry["timestamp"], f"Slot at index {index} timestamp"))
    unique_timestamps = sorted(set(timestamps))
    if len(unique_timestamps) != len(timestamps):
        raise ValueError("Dataset 'slots' contains duplicate timestamps")
    return tuple(unique_timestamps)


def _parse_rooms(
    raw_rooms: Any,
    room_capacity: int | None,
) -> tuple[tuple[solvers.Room, ...], dict[str, str]]:
    if not isinstance(raw_rooms, list) or not raw_rooms:
        raise ValueError("Dataset 'rooms' must be a non-empty list")
    parsed: list[tuple[str, int, str]] = []
    seen_codes: set[str] = set()
    for index, entry in enumerate(raw_rooms):
        if not isinstance(entry, dict):
            raise ValueError(f"Room at index {index} must be an object")
        code = entry.get("code")
        campus = entry.get("location")
        raw_capacity = entry.get("capacity")
        if not isinstance(code, str) or not code:
            raise ValueError(f"Room at index {index} must have a non-empty string 'code'")
        if code in seen_codes:
            raise ValueError(f"Duplicate room code '{code}'")
        if not isinstance(campus, str) or not campus:
            raise ValueError(f"Room '{code}' must have a non-empty string 'location'")
        capacity = (
            room_capacity
            if room_capacity is not None
            else _validate_positive_int(raw_capacity, f"Room '{code}' capacity")
        )
        seen_codes.add(code)
        parsed.append((code, capacity, campus))

    parsed.sort(key=lambda item: item[0])
    rooms = tuple(solvers.Room(code, capacity, campus) for code, capacity, campus in parsed)
    room_campuses = {code: campus for code, _, campus in parsed}
    return rooms, room_campuses


def _parse_sections(
    raw_sections: Any,
    all_room_codes: tuple[str, ...],
    valid_timestamps: frozenset[int],
    use_room_pools: bool,
) -> tuple[SectionRecord, ...]:
    if not isinstance(raw_sections, list) or not raw_sections:
        raise ValueError("Dataset 'sections' must be a non-empty list")

    valid_rooms = frozenset(all_room_codes)
    seen_section_codes: set[str] = set()
    records: list[SectionRecord] = []

    for index, entry in enumerate(raw_sections):
        if not isinstance(entry, dict):
            raise ValueError(f"Section at index {index} must be an object")
        code = entry.get("code")
        exam_code = entry.get("exam_code")
        if not isinstance(code, str) or not code:
            raise ValueError(f"Section at index {index} must have a non-empty string 'code'")
        if code in seen_section_codes:
            raise ValueError(f"Duplicate section code '{code}'")
        if not isinstance(exam_code, str) or not exam_code:
            raise ValueError(f"Section '{code}' must have a non-empty string 'exam_code'")
        seen_section_codes.add(code)

        credits = _validate_positive_int(entry.get("credits"), f"Section '{code}' credits")
        actual_timestamp = _validate_int(
            entry.get("actual_timestamp"), f"Section '{code}' actual_timestamp"
        )
        if actual_timestamp not in valid_timestamps:
            raise ValueError(
                f"Section '{code}' actual_timestamp {actual_timestamp} is not in dataset slots"
            )

        raw_students = entry.get("students")
        if not isinstance(raw_students, list) or not raw_students:
            raise ValueError(f"Section '{code}' must have a non-empty 'students' list")
        if any(not isinstance(student, str) or not student for student in raw_students):
            raise ValueError(f"Section '{code}' contains invalid student identifier")
        students = tuple(sorted(raw_students))
        if len(set(students)) != len(students):
            raise ValueError(f"Section '{code}' contains duplicate students")

        raw_actual_rooms = entry.get("actual_rooms", [])
        if not isinstance(raw_actual_rooms, list):
            raise ValueError(f"Section '{code}' actual_rooms must be a list")
        for room_code in raw_actual_rooms:
            if not isinstance(room_code, str) or room_code not in valid_rooms:
                raise ValueError(f"Section '{code}' has unknown actual room '{room_code}'")
        actual_rooms = tuple(raw_actual_rooms)
        if len(set(actual_rooms)) != len(actual_rooms):
            raise ValueError(f"Section '{code}' contains duplicate actual_rooms")

        if use_room_pools:
            raw_feasible_rooms = entry.get("feasible_rooms")
            if not isinstance(raw_feasible_rooms, list) or not raw_feasible_rooms:
                raise ValueError(f"Section '{code}' must have a non-empty 'feasible_rooms' list")
            for room_code in raw_feasible_rooms:
                if not isinstance(room_code, str) or room_code not in valid_rooms:
                    raise ValueError(f"Section '{code}' has unknown feasible room '{room_code}'")
            feasible_rooms = tuple(sorted(set(raw_feasible_rooms)))
        else:
            feasible_rooms = all_room_codes

        exam_format = str(entry.get("exam_format", ""))
        records.append(
            SectionRecord(
                code=code,
                exam_code=exam_code,
                exam_name=str(entry.get("course_name", "")),
                credits=credits,
                campus=str(entry.get("campus", "")),
                exam_format=exam_format,
                single_room=(exam_format == ORAL_EXAM_FORMAT),
                actual_timestamp=actual_timestamp,
                actual_datetime=str(entry.get("actual_datetime", "")),
                actual_rooms=actual_rooms,
                feasible_rooms=feasible_rooms,
                students=students,
            )
        )

    records.sort(key=lambda section: section.code)
    return tuple(records)


def _group_sections(
    sections: tuple[SectionRecord, ...],
    grouping: ExamGrouping,
) -> list[_ExamGroup]:
    if grouping == "by_section":
        return [
            _ExamGroup(
                code=section.code,
                actual_timestamp=section.actual_timestamp,
                sections=(section,),
            )
            for section in sorted(sections, key=lambda item: item.code)
        ]

    timestamps_by_exam_code: dict[str, set[int]] = defaultdict(set)
    grouped: dict[tuple[str, int], list[SectionRecord]] = defaultdict(list)
    for section in sections:
        timestamps_by_exam_code[section.exam_code].add(section.actual_timestamp)
        grouped[(section.exam_code, section.actual_timestamp)].append(section)

    exam_groups: list[_ExamGroup] = []
    for (exam_code, timestamp), group_sections in grouped.items():
        sorted_sections = tuple(sorted(group_sections, key=lambda item: item.code))
        distinct_credits = {section.credits for section in sorted_sections}
        if len(distinct_credits) > 1:
            raise ValueError(
                f"Exam '{exam_code}' at timestamp {timestamp} has inconsistent section credits: "
                f"{sorted(distinct_credits)}"
            )
        group_code = (
            exam_code
            if len(timestamps_by_exam_code[exam_code]) == 1
            else f"{exam_code}@{timestamp}"
        )
        exam_groups.append(
            _ExamGroup(code=group_code, actual_timestamp=timestamp, sections=sorted_sections)
        )

    exam_groups.sort(key=lambda group: group.code)
    return exam_groups


def load_uet_dataset(
    source: str | Path,
    *,
    grouping: ExamGrouping = "by_exam_and_timestamp",
    use_room_pools: bool = True,
    room_capacity: int | None = None,
) -> UetDataset:
    """Load a UET benchmark JSON file into a validated ``ProblemData`` and metadata bundle."""
    if grouping not in _VALID_GROUPINGS:
        raise ValueError(
            f"Unsupported grouping {grouping!r}; expected one of {sorted(_VALID_GROUPINGS)}"
        )
    if room_capacity is not None:
        _validate_positive_int(room_capacity, "room_capacity")

    dataset_path = _resolve_dataset_path(source)
    raw_data = json.loads(dataset_path.read_text(encoding="utf-8"))
    if not isinstance(raw_data, dict):
        raise ValueError(f"Dataset file '{dataset_path}' must contain a JSON object")

    slot_timestamps = _parse_slots(raw_data.get("slots"))
    slot_index_by_timestamp = {timestamp: index for index, timestamp in enumerate(slot_timestamps)}
    rooms, room_campuses = _parse_rooms(raw_data.get("rooms"), room_capacity)
    all_room_codes = tuple(room.code for room in rooms)
    sections = _parse_sections(
        raw_data.get("sections"),
        all_room_codes=all_room_codes,
        valid_timestamps=frozenset(slot_timestamps),
        use_room_pools=use_room_pools,
    )

    exam_groups = _group_sections(sections, grouping)
    feasible_timestamps = list(slot_timestamps)
    exams: list[solvers.Exam] = []
    official_schedule: list[int] = []
    exam_sections: list[tuple[SectionRecord, ...]] = []

    for group in exam_groups:
        solver_sections = [
            solvers.ExamSection(
                section.code,
                list(section.students),
                list(section.feasible_rooms),
                single_room=section.single_room,
            )
            for section in group.sections
        ]
        exams.append(
            solvers.Exam(
                group.code,
                group.sections[0].credits,
                solver_sections,
                feasible_timestamps,
            )
        )
        official_schedule.append(slot_index_by_timestamp[group.actual_timestamp])
        exam_sections.append(group.sections)

    problem = solvers.ProblemData(exams, list(rooms))

    raw_metadata = raw_data.get("metadata")
    dataset_name = (
        raw_metadata["dataset"]
        if isinstance(raw_metadata, dict) and isinstance(raw_metadata.get("dataset"), str)
        else dataset_path.stem
    )
    unique_students = {student for section in sections for student in section.students}
    metadata = UetDatasetMetadata(
        dataset=dataset_name,
        num_exams=len(exams),
        num_sections=len(sections),
        num_students=len(unique_students),
        num_enrollments=sum(len(section.students) for section in sections),
        num_rooms=len(rooms),
        num_campuses=len(set(room_campuses.values())),
        num_slots=len(slot_timestamps),
        grouping=grouping,
        use_room_pools=use_room_pools,
        room_capacity=room_capacity,
    )

    return UetDataset(
        problem=problem,
        exams=tuple(exams),
        rooms=rooms,
        slot_timestamps=slot_timestamps,
        official_schedule=tuple(official_schedule),
        exam_sections=tuple(exam_sections),
        metadata=metadata,
    )


def _compute_pool_violations(dataset: UetDataset) -> int:
    room_capacities = {room.code: room.capacity for room in dataset.rooms}
    total_room_capacity = sum(room_capacities.values())
    total_rooms = len(dataset.rooms)
    global_pool_key = tuple(room.code for room in dataset.rooms)

    pool_limits: dict[tuple[str, ...], _PoolLimit] = {
        global_pool_key: _PoolLimit(seats=total_room_capacity, rooms=total_rooms)
    }
    restricted_pool_sets: dict[tuple[str, ...], frozenset[str]] = {}
    for sections in dataset.exam_sections:
        for section in sections:
            feasible = section.feasible_rooms
            if len(feasible) < total_rooms and feasible not in pool_limits:
                pool_limits[feasible] = _PoolLimit(
                    seats=sum(room_capacities[room_code] for room_code in feasible),
                    rooms=len(feasible),
                )
                restricted_pool_sets[feasible] = frozenset(feasible)

    superset_pools: dict[tuple[str, ...], tuple[tuple[str, ...], ...]] = {
        pool_key: tuple(
            candidate_key
            for candidate_key, candidate_rooms in restricted_pool_sets.items()
            if pool_rooms <= candidate_rooms
        )
        for pool_key, pool_rooms in restricted_pool_sets.items()
    }

    slot_pool_loads: dict[tuple[int, tuple[str, ...]], _PoolLoad] = defaultdict(_PoolLoad)

    for exam_index, sections in enumerate(dataset.exam_sections):
        slot_index = dataset.official_schedule[exam_index]
        for section in sections:
            feasible = section.feasible_rooms
            if section.single_room:
                seat_demand = min(room_capacities[room_code] for room_code in feasible)
                min_rooms = 1
            else:
                max_capacity = max(room_capacities[room_code] for room_code in feasible)
                seat_demand = len(section.students)
                min_rooms = ((seat_demand - 1) // max_capacity) + 1

            global_load = slot_pool_loads[(slot_index, global_pool_key)]
            global_load.seats += seat_demand
            global_load.min_rooms += min_rooms

            if len(feasible) < total_rooms:
                for target_pool in superset_pools[feasible]:
                    restricted_load = slot_pool_loads[(slot_index, target_pool)]
                    restricted_load.seats += seat_demand
                    restricted_load.min_rooms += min_rooms

    violations = 0
    for (_slot_index, pool_key), load in slot_pool_loads.items():
        limit = pool_limits[pool_key]
        if load.seats > limit.seats or load.min_rooms > limit.rooms:
            violations += 1
    return violations


def evaluate_official_baseline(
    dataset: UetDataset,
    evaluation_params: solvers.EvaluationParams | None = None,
) -> OfficialBaseline:
    """Evaluate Stage-1 and Stage-2 metrics for UET's official schedule."""
    active_evaluation_params = (
        evaluation_params if evaluation_params is not None else solvers.EvaluationParams()
    )
    decay_base = active_evaluation_params.penalty_decay_base
    log_decay_rate = -math.log(decay_base) / SECONDS_PER_DAY
    max_penalty_days = active_evaluation_params.max_penalty_days
    max_gap_seconds = (
        max_penalty_days * SECONDS_PER_DAY if max_penalty_days is not None else math.inf
    )
    cutoff_floor = (
        math.exp(log_decay_rate * max_gap_seconds) if max_penalty_days is not None else 0.0
    )

    num_exams = len(dataset.exams)
    exam_student_sets = [
        {student for section in sections for student in section.students}
        for sections in dataset.exam_sections
    ]
    exam_credits = [exam.credits for exam in dataset.exams]
    schedule = dataset.official_schedule
    timestamps = dataset.slot_timestamps

    # Build student -> exams map so conflict detection scales with enrollments rather than O(N^2).
    exams_by_student: dict[str, list[int]] = defaultdict(list)
    for exam_index, students in enumerate(exam_student_sets):
        for student in students:
            exams_by_student[student].append(exam_index)

    shared_counts: dict[tuple[int, int], int] = defaultdict(int)
    for student_exams in exams_by_student.values():
        count = len(student_exams)
        for first in range(count):
            exam_left = student_exams[first]
            for second in range(first + 1, count):
                exam_right = student_exams[second]
                if exam_left < exam_right:
                    shared_counts[(exam_left, exam_right)] += 1
                else:
                    shared_counts[(exam_right, exam_left)] += 1

    proximity_penalty = 0.0
    student_conflicts = 0
    student_conflict_pairs = 0
    for (exam_left, exam_right), shared_students in shared_counts.items():
        slot_left = schedule[exam_left]
        slot_right = schedule[exam_right]
        if slot_left == slot_right:
            student_conflicts += shared_students
            student_conflict_pairs += 1
        else:
            gap_seconds = float(abs(timestamps[slot_left] - timestamps[slot_right]))
            decay = (
                0.0
                if gap_seconds >= max_gap_seconds
                else math.exp(log_decay_rate * gap_seconds) - cutoff_floor
            )
            proximity_penalty += (
                float(shared_students)
                * float(exam_credits[exam_left] + exam_credits[exam_right])
                * decay
            )

    pool_violations = _compute_pool_violations(dataset)
    stage1_feasible = len(schedule) == num_exams and student_conflicts == 0 and pool_violations == 0

    has_actual_rooms = all(
        bool(section.actual_rooms) for sections in dataset.exam_sections for section in sections
    )
    room_count: int | None = None
    shared_room_conflicts: int | None = None
    extra_locations: int | None = None
    unused_capacity: int | None = None

    if has_actual_rooms:
        room_capacities = {room.code: room.capacity for room in dataset.rooms}
        room_campuses = {room.code: room.location for room in dataset.rooms}
        slot_room_occupants: dict[tuple[int, str], int] = defaultdict(int)
        seated_opened_rooms: set[tuple[int, str]] = set()
        seated_students = 0
        campus_splits = 0

        for exam_index, sections in enumerate(dataset.exam_sections):
            slot_index = schedule[exam_index]
            exam_campuses: set[str] = set()
            for section in sections:
                for room_code in section.actual_rooms:
                    slot_room = (slot_index, room_code)
                    slot_room_occupants[slot_room] += 1
                    exam_campuses.add(room_campuses[room_code])
                    if not section.single_room:
                        seated_opened_rooms.add(slot_room)
                if not section.single_room:
                    seated_students += len(section.students)
            if len(exam_campuses) > 1:
                campus_splits += len(exam_campuses) - 1

        seated_opened_capacity = sum(
            room_capacities[room_code] for _, room_code in seated_opened_rooms
        )
        room_count = len(slot_room_occupants)
        shared_room_conflicts = sum(
            1 for occupant_count in slot_room_occupants.values() if occupant_count > 1
        )
        extra_locations = campus_splits
        unused_capacity = seated_opened_capacity - seated_students

    return OfficialBaseline(
        proximity_penalty=proximity_penalty,
        student_conflicts=student_conflicts,
        student_conflict_pairs=student_conflict_pairs,
        pool_violations=pool_violations,
        stage1_feasible=stage1_feasible,
        room_count=room_count,
        shared_room_conflicts=shared_room_conflicts,
        extra_locations=extra_locations,
        unused_capacity=unused_capacity,
    )
