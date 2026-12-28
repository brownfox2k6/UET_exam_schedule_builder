"""Deterministic synthetic CETP benchmark instance generator."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from types import MappingProxyType
from typing import Any, Literal

import solvers

SyntheticTier = Literal["small", "medium", "large"]

_BASE_TIMESTAMP = 1748739600  # 2025-06-01T08:00+07:00
_SLOTS_PER_DAY = 4
_SECONDS_BETWEEN_DAILY_SLOTS = 9000  # 2.5 hours
_SECONDS_PER_DAY = 86400
_ROOM_CAPACITY_CYCLE: tuple[int, ...] = (50, 45, 40, 35, 30)
_MAX_ROOM_CAPACITY = _ROOM_CAPACITY_CYCLE[0]
_CREDIT_CHOICES: tuple[int, ...] = (2, 3, 4)
_MAX_SHARED_STUDENTS_PER_PAIR = 5
_MIN_CAPACITY_TIGHTNESS = 0.05


@dataclass(frozen=True, slots=True)
class SyntheticGeneratorConfig:
    """Parameters governing a deterministic synthetic CETP benchmark instance.

    Notes:
        - ``conflict_density`` is clamped to the maximum cross-slot pair density
          admitted by the balanced planted schedule; the actual density is
          recorded in ``SyntheticInstanceMetadata.realized_conflict_density``.
        - ``min_section_students`` and ``max_section_students`` define each
          section's base enrollment target before pairwise student conflict
          enrollments are added.
        - ``capacity_tightness`` must lie in ``[0.05, 1.0]``.
    """

    num_exams: int
    num_slots: int
    num_campuses: int
    conflict_density: float
    restricted_pool_ratio: float
    capacity_tightness: float
    multi_section_ratio: float = 0.35
    max_sections_per_exam: int = 3
    min_section_students: int = 15
    max_section_students: int = 60
    oral_section_ratio: float = 0.0
    tier: str = "custom"

    def to_dict(self) -> dict[str, Any]:
        """Serialize generator parameters into a JSON-compatible dictionary."""
        return asdict(self)


SYNTHETIC_TIERS: Mapping[SyntheticTier, SyntheticGeneratorConfig] = MappingProxyType(
    {
        "small": SyntheticGeneratorConfig(
            num_exams=25,
            num_slots=12,
            num_campuses=2,
            conflict_density=0.20,
            restricted_pool_ratio=0.40,
            capacity_tightness=0.75,
            multi_section_ratio=0.35,
            oral_section_ratio=0.20,
            tier="small",
        ),
        "medium": SyntheticGeneratorConfig(
            num_exams=80,
            num_slots=24,
            num_campuses=2,
            conflict_density=0.18,
            restricted_pool_ratio=0.50,
            capacity_tightness=0.80,
            multi_section_ratio=0.40,
            oral_section_ratio=0.20,
            tier="medium",
        ),
        "large": SyntheticGeneratorConfig(
            num_exams=180,
            num_slots=40,
            num_campuses=3,
            conflict_density=0.15,
            restricted_pool_ratio=0.60,
            capacity_tightness=0.85,
            multi_section_ratio=0.45,
            oral_section_ratio=0.20,
            tier="large",
        ),
    }
)


@dataclass(frozen=True, slots=True)
class SyntheticInstanceMetadata:
    """Serializable metadata and structural statistics for a generated synthetic instance."""

    tier: str
    seed: int
    config: SyntheticGeneratorConfig
    num_exams: int
    num_sections: int
    num_students: int
    num_enrollments: int
    num_rooms: int
    num_campuses: int
    num_slots: int
    num_multi_section_exams: int
    num_restricted_sections: int
    num_oral_sections: int
    realized_conflict_density: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize synthetic instance metadata into a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True, slots=True)
class SyntheticInstance:
    """Generated synthetic CETP instance paired with its planted Stage-1 feasible schedule."""

    problem: solvers.ProblemData
    exams: tuple[solvers.Exam, ...]
    rooms: tuple[solvers.Room, ...]
    slot_timestamps: tuple[int, ...]
    planted_schedule: tuple[int, ...]
    metadata: SyntheticInstanceMetadata


@dataclass(slots=True)
class _SectionDraft:
    code: str
    exam_index: int
    restricted_campus: int | None
    single_room: bool
    target_students: int
    students: list[str]


def _validate_int_at_least(value: Any, minimum: int, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{field_name} must be an integer >= {minimum}, got {value!r}")


def _validate_ratio(
    value: Any,
    field_name: str,
    *,
    minimum: float = 0.0,
) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{field_name} must be a finite number, got {value!r}")
    numeric = float(value)
    if numeric < minimum or numeric > 1.0:
        raise ValueError(f"{field_name} must lie in [{minimum}, 1.0], got {value!r}")


def _validate_config(config: SyntheticGeneratorConfig) -> None:
    _validate_int_at_least(config.num_exams, 2, "num_exams")
    _validate_int_at_least(config.num_slots, 2, "num_slots")
    _validate_int_at_least(config.num_campuses, 1, "num_campuses")
    _validate_ratio(config.conflict_density, "conflict_density", minimum=0.0)
    _validate_ratio(config.restricted_pool_ratio, "restricted_pool_ratio", minimum=0.0)
    _validate_ratio(
        config.capacity_tightness,
        "capacity_tightness",
        minimum=_MIN_CAPACITY_TIGHTNESS,
    )
    _validate_ratio(config.multi_section_ratio, "multi_section_ratio", minimum=0.0)
    _validate_ratio(config.oral_section_ratio, "oral_section_ratio", minimum=0.0)
    _validate_int_at_least(config.max_sections_per_exam, 1, "max_sections_per_exam")
    if config.multi_section_ratio > 0.0 and config.max_sections_per_exam < 2:
        raise ValueError("max_sections_per_exam must be >= 2 when multi_section_ratio > 0.0")
    if config.restricted_pool_ratio > 0.0 and config.num_campuses < 2:
        raise ValueError("num_campuses must be >= 2 when restricted_pool_ratio > 0.0")
    _validate_int_at_least(config.min_section_students, 1, "min_section_students")
    _validate_int_at_least(
        config.max_section_students,
        config.min_section_students,
        "max_section_students",
    )


def get_synthetic_tier_config(tier: SyntheticTier) -> SyntheticGeneratorConfig:
    """Return the predefined generator configuration for a named difficulty tier."""
    if tier not in SYNTHETIC_TIERS:
        valid_tiers = sorted(SYNTHETIC_TIERS)
        raise ValueError(f"Unknown synthetic tier {tier!r}; expected one of {valid_tiers}")
    return SYNTHETIC_TIERS[tier]


def _build_slot_timestamps(num_slots: int) -> tuple[int, ...]:
    timestamps: list[int] = []
    for slot_index in range(num_slots):
        day_index = slot_index // _SLOTS_PER_DAY
        daily_slot_index = slot_index % _SLOTS_PER_DAY
        timestamp = (
            _BASE_TIMESTAMP
            + day_index * _SECONDS_PER_DAY
            + daily_slot_index * _SECONDS_BETWEEN_DAILY_SLOTS
        )
        timestamps.append(timestamp)
    return tuple(timestamps)


def _draft_sections(
    config: SyntheticGeneratorConfig,
    generator: random.Random,
) -> tuple[list[list[_SectionDraft]], list[_SectionDraft], int]:
    num_multi_section_target = (
        max(1, round(config.num_exams * config.multi_section_ratio))
        if config.multi_section_ratio > 0.0
        else 0
    )
    multi_section_exam_indices = set(
        generator.sample(range(config.num_exams), min(config.num_exams, num_multi_section_target))
    )

    sections_by_exam: list[list[_SectionDraft]] = []
    all_sections: list[_SectionDraft] = []
    for exam_index in range(config.num_exams):
        section_count = (
            generator.randint(2, config.max_sections_per_exam)
            if exam_index in multi_section_exam_indices
            else 1
        )
        exam_code = f"EX{exam_index + 1:04d}"
        exam_drafts: list[_SectionDraft] = []
        for section_number in range(1, section_count + 1):
            target_students = generator.randint(
                config.min_section_students, config.max_section_students
            )
            single_room = generator.random() < config.oral_section_ratio
            draft = _SectionDraft(
                code=f"{exam_code}_{section_number:02d}",
                exam_index=exam_index,
                restricted_campus=None,
                single_room=single_room,
                target_students=target_students,
                students=[],
            )
            exam_drafts.append(draft)
            all_sections.append(draft)
        sections_by_exam.append(exam_drafts)

    if config.restricted_pool_ratio > 0.0:
        restricted_count = max(1, round(len(all_sections) * config.restricted_pool_ratio))
        restricted_indices = generator.sample(
            range(len(all_sections)), min(len(all_sections), restricted_count)
        )
        for section_index in restricted_indices:
            all_sections[section_index].restricted_campus = generator.randrange(config.num_campuses)

    return sections_by_exam, all_sections, len(multi_section_exam_indices)


def _populate_enrollments(
    sections_by_exam: list[list[_SectionDraft]],
    all_sections: list[_SectionDraft],
    planted_schedule: list[int],
    config: SyntheticGeneratorConfig,
    generator: random.Random,
) -> float:
    cross_slot_pairs = [
        (exam_left, exam_right)
        for exam_left in range(config.num_exams)
        for exam_right in range(exam_left + 1, config.num_exams)
        if planted_schedule[exam_left] != planted_schedule[exam_right]
    ]
    total_exam_pairs = config.num_exams * (config.num_exams - 1) // 2
    desired_conflict_pairs = min(
        len(cross_slot_pairs), round(config.conflict_density * total_exam_pairs)
    )
    selected_conflict_pairs = generator.sample(cross_slot_pairs, desired_conflict_pairs)

    max_shared_students = min(_MAX_SHARED_STUDENTS_PER_PAIR, config.min_section_students)
    for pair_index, (exam_left, exam_right) in enumerate(selected_conflict_pairs, start=1):
        shared_count = generator.randint(1, max_shared_students)
        left_section = generator.choice(sections_by_exam[exam_left])
        right_section = generator.choice(sections_by_exam[exam_right])
        for student_offset in range(1, shared_count + 1):
            student_code = f"ST_P{pair_index:06d}_{student_offset:02d}"
            left_section.students.append(student_code)
            right_section.students.append(student_code)

    for section in all_sections:
        remaining = max(1, section.target_students) - len(section.students)
        for filler_offset in range(1, max(0, remaining) + 1):
            section.students.append(f"ST_{section.code}_{filler_offset:04d}")

    return len(selected_conflict_pairs) / total_exam_pairs if total_exam_pairs > 0 else 0.0


@dataclass(slots=True)
class _CampusSlotDemand:
    seats: int = 0
    rooms: int = 0
    oral_section_count: int = 0
    written_student_demands: list[int] | None = None

    def add_written_demand(self, student_count: int) -> None:
        if self.written_student_demands is None:
            self.written_student_demands = []
        self.written_student_demands.append(student_count)


def _can_assign_campus_slot_rooms(
    room_capacities: list[int],
    demand: _CampusSlotDemand,
) -> bool:
    """Verify that one campus's rooms can host all planted oral and written sections in a slot.

    A valid disjoint room assignment on each campus constructively guarantees both Stage-2
    feasibility and Stage-1 SubsetSum/per-campus seat and room bounds (even at
    ``capacity_tightness == 1.0``), because each section's assigned subset sum is an upper bound
    on its Stage-1 minimum feasible seat sum.
    """
    if len(room_capacities) < demand.oral_section_count:
        return False
    # Each oral (single_room=True) section consumes one exclusive room regardless of enrollment;
    # reserve the smallest rooms for oral sections so larger rooms stay available for written exams.
    remaining_rooms = sorted(room_capacities)[demand.oral_section_count :]
    written_demands = demand.written_student_demands or ()
    for student_demand in sorted(written_demands, reverse=True):
        assigned_capacity = 0
        while assigned_capacity < student_demand:
            if not remaining_rooms:
                return False
            assigned_capacity += remaining_rooms.pop()
    return True


def _build_rooms_for_planted_schedule(
    sections: list[_SectionDraft],
    planted_schedule: list[int],
    num_campuses: int,
    capacity_tightness: float,
) -> tuple[tuple[solvers.Room, ...], dict[int, tuple[str, ...]]]:
    campus_slot_demands: dict[tuple[int, int], _CampusSlotDemand] = defaultdict(_CampusSlotDemand)
    global_slot_seats: dict[int, int] = defaultdict(int)
    global_slot_rooms: dict[int, int] = defaultdict(int)

    def assign_section_to_campus(section: _SectionDraft, campus_index: int) -> None:
        slot_index = planted_schedule[section.exam_index]
        demand = campus_slot_demands[(campus_index, slot_index)]
        if section.single_room:
            # Upper bound on min_capacity across any room subset so Stage-1 sizing is always safe.
            seat_demand = _MAX_ROOM_CAPACITY
            min_rooms = 1
            demand.oral_section_count += 1
        else:
            seat_demand = len(section.students)
            min_rooms = ((seat_demand - 1) // _MAX_ROOM_CAPACITY) + 1
            demand.add_written_demand(seat_demand)

        global_slot_seats[slot_index] += seat_demand
        global_slot_rooms[slot_index] += min_rooms
        demand.seats += seat_demand
        demand.rooms += min_rooms

    # Place restricted sections on their required campus first, then balance unrestricted sections
    # across campuses per slot so every planted section fits on a single campus in Stage-2.
    unrestricted_sections: list[_SectionDraft] = []
    for section in sections:
        if section.restricted_campus is not None:
            assign_section_to_campus(section, section.restricted_campus)
        else:
            unrestricted_sections.append(section)

    for section in unrestricted_sections:
        slot_index = planted_schedule[section.exam_index]
        planted_campus = min(
            range(num_campuses),
            key=lambda campus_index: (
                campus_slot_demands[(campus_index, slot_index)].rooms,
                campus_slot_demands[(campus_index, slot_index)].seats,
                campus_index,
            ),
        )
        assign_section_to_campus(section, planted_campus)

    campus_room_capacities: dict[int, list[int]] = {
        campus_index: [] for campus_index in range(num_campuses)
    }

    def add_room_to_campus(campus_index: int) -> None:
        next_index = len(campus_room_capacities[campus_index])
        campus_room_capacities[campus_index].append(
            _ROOM_CAPACITY_CYCLE[next_index % len(_ROOM_CAPACITY_CYCLE)]
        )

    active_slots_by_campus: dict[int, set[int]] = defaultdict(set)
    for campus_index, slot_index in campus_slot_demands:
        active_slots_by_campus[campus_index].add(slot_index)

    for campus_index in range(num_campuses):
        peak_seats = max(
            (
                demand.seats
                for (key_campus, _slot), demand in campus_slot_demands.items()
                if key_campus == campus_index
            ),
            default=0,
        )
        peak_rooms = max(
            (
                demand.rooms
                for (key_campus, _slot), demand in campus_slot_demands.items()
                if key_campus == campus_index
            ),
            default=0,
        )
        required_seats = int(math.ceil(peak_seats / capacity_tightness)) if peak_seats > 0 else 0
        required_rooms = (
            max(1, int(math.ceil(peak_rooms / capacity_tightness))) if peak_rooms > 0 else 1
        )
        while (
            len(campus_room_capacities[campus_index]) < required_rooms
            or sum(campus_room_capacities[campus_index]) < required_seats
        ):
            add_room_to_campus(campus_index)

        for slot_index in sorted(active_slots_by_campus[campus_index]):
            demand = campus_slot_demands[(campus_index, slot_index)]
            while not _can_assign_campus_slot_rooms(campus_room_capacities[campus_index], demand):
                add_room_to_campus(campus_index)

    peak_global_seats = max(global_slot_seats.values(), default=0)
    peak_global_rooms = max(global_slot_rooms.values(), default=0)
    required_global_seats = int(math.ceil(peak_global_seats / capacity_tightness))
    required_global_rooms = max(1, int(math.ceil(peak_global_rooms / capacity_tightness)))

    while (
        sum(len(capacities) for capacities in campus_room_capacities.values())
        < required_global_rooms
        or sum(sum(capacities) for capacities in campus_room_capacities.values())
        < required_global_seats
    ):
        smallest_campus = min(
            range(num_campuses),
            key=lambda campus_index: (len(campus_room_capacities[campus_index]), campus_index),
        )
        add_room_to_campus(smallest_campus)

    rooms: list[solvers.Room] = []
    campus_room_codes: dict[int, tuple[str, ...]] = {}
    for campus_index in range(num_campuses):
        campus_name = f"Campus_{campus_index + 1}"
        codes: list[str] = []
        for room_offset, capacity in enumerate(campus_room_capacities[campus_index], start=1):
            room_code = f"C{campus_index + 1}_R{room_offset:03d}"
            rooms.append(solvers.Room(room_code, capacity, campus_name))
            codes.append(room_code)
        campus_room_codes[campus_index] = tuple(codes)

    rooms.sort(key=lambda room: room.code)
    return tuple(rooms), campus_room_codes


def generate_synthetic_instance(
    config_or_tier: SyntheticTier | SyntheticGeneratorConfig,
    *,
    seed: int = 42,
) -> SyntheticInstance:
    """Generate a deterministic, Stage-1 feasible synthetic CETP benchmark instance."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    if isinstance(config_or_tier, str):
        config = get_synthetic_tier_config(config_or_tier)
    elif isinstance(config_or_tier, SyntheticGeneratorConfig):
        config = config_or_tier
    else:
        raise ValueError(
            "config_or_tier must be a tier name or SyntheticGeneratorConfig, "
            f"got {type(config_or_tier).__name__}"
        )
    _validate_config(config)

    generator = random.Random(seed)
    slot_timestamps = _build_slot_timestamps(config.num_slots)

    # Plant a balanced slot assignment so Stage-1 feasibility is guaranteed by construction.
    planted_schedule = [exam_index % config.num_slots for exam_index in range(config.num_exams)]
    generator.shuffle(planted_schedule)

    exam_credits = [generator.choice(_CREDIT_CHOICES) for _ in range(config.num_exams)]
    sections_by_exam, all_sections, num_multi_section_exams = _draft_sections(config, generator)
    realized_density = _populate_enrollments(
        sections_by_exam, all_sections, planted_schedule, config, generator
    )

    rooms, campus_room_codes = _build_rooms_for_planted_schedule(
        all_sections,
        planted_schedule,
        num_campuses=config.num_campuses,
        capacity_tightness=config.capacity_tightness,
    )
    all_room_codes = [room.code for room in rooms]
    feasible_timestamps = list(slot_timestamps)

    exams: list[solvers.Exam] = []
    for exam_index, exam_drafts in enumerate(sections_by_exam):
        exam_code = f"EX{exam_index + 1:04d}"
        solver_sections = [
            solvers.ExamSection(
                draft.code,
                draft.students,
                (
                    list(campus_room_codes[draft.restricted_campus])
                    if draft.restricted_campus is not None
                    else all_room_codes
                ),
                is_single_room=draft.single_room,
            )
            for draft in exam_drafts
        ]
        exams.append(
            solvers.Exam(exam_code, exam_credits[exam_index], solver_sections, feasible_timestamps)
        )

    problem = solvers.ProblemData(exams, list(rooms))
    solvers.validate_schedule(problem, planted_schedule)
    unique_students = {student for section in all_sections for student in section.students}

    metadata = SyntheticInstanceMetadata(
        tier=config.tier,
        seed=seed,
        config=config,
        num_exams=len(exams),
        num_sections=len(all_sections),
        num_students=len(unique_students),
        num_enrollments=sum(len(section.students) for section in all_sections),
        num_rooms=len(rooms),
        num_campuses=config.num_campuses,
        num_slots=config.num_slots,
        num_multi_section_exams=num_multi_section_exams,
        num_restricted_sections=sum(
            1 for section in all_sections if section.restricted_campus is not None
        ),
        num_oral_sections=sum(1 for section in all_sections if section.single_room),
        realized_conflict_density=realized_density,
    )

    return SyntheticInstance(
        problem=problem,
        exams=tuple(exams),
        rooms=rooms,
        slot_timestamps=slot_timestamps,
        planted_schedule=tuple(planted_schedule),
        metadata=metadata,
    )
