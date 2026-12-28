"""Tests for the deterministic synthetic CETP benchmark instance generator."""

from __future__ import annotations

import json
import math
from typing import Any

import pytest

import solvers
from benchmarks.synthetic import (
    SYNTHETIC_TIERS,
    SyntheticGeneratorConfig,
    SyntheticInstance,
    SyntheticTier,
    generate_synthetic_instance,
    get_synthetic_tier_config,
)


def _snapshot_instance(instance: SyntheticInstance) -> dict[str, Any]:
    return {
        "slot_timestamps": instance.slot_timestamps,
        "planted_schedule": instance.planted_schedule,
        "rooms": [(room.code, room.capacity, room.campus) for room in instance.rooms],
        "exams": [
            (
                exam.code,
                exam.credits,
                list(exam.eligible_timestamps),
                [
                    (
                        section.code,
                        list(section.students),
                        list(section.eligible_rooms),
                        section.is_single_room,
                    )
                    for section in exam.sections
                ],
            )
            for exam in instance.exams
        ],
        "problem": {
            "num_exams": instance.problem.exams.count,
            "num_sections": instance.problem.sections.count,
            "num_students": instance.problem.students.count,
            "num_enrollments": instance.problem.students.total_enrollments,
            "num_rooms": instance.problem.rooms.count,
            "num_campuses": instance.problem.campuses.count,
            "num_room_pools": instance.problem.room_pools.count,
            "num_slots": instance.problem.slots.count,
            "exam_codes": list(instance.problem.exams.codes),
            "section_codes": list(instance.problem.sections.codes),
            "room_codes": list(instance.problem.rooms.codes),
            "campus_names": list(instance.problem.campuses.names),
            "student_codes": list(instance.problem.students.codes),
            "slot_timestamps": list(instance.problem.slots.timestamps),
        },
        "metadata": instance.metadata.to_dict(),
    }


def _conflict_edges(instance: SyntheticInstance) -> set[tuple[str, str]]:
    exams_by_student: dict[str, set[str]] = {}
    for exam in instance.exams:
        for section in exam.sections:
            for student in section.students:
                exams_by_student.setdefault(student, set()).add(exam.code)

    edges: set[tuple[str, str]] = set()
    for exam_codes in exams_by_student.values():
        ordered = sorted(exam_codes)
        for left_index in range(len(ordered)):
            for right_index in range(left_index + 1, len(ordered)):
                edges.add((ordered[left_index], ordered[right_index]))
    return edges


def test_same_config_and_seed_produces_identical_instance():
    first = generate_synthetic_instance("small", seed=123)
    second = generate_synthetic_instance("small", seed=123)

    assert _snapshot_instance(first) == _snapshot_instance(second)


def test_different_seeds_produce_distinct_conflict_graphs_and_enrollments():
    first = generate_synthetic_instance("small", seed=101)
    second = generate_synthetic_instance("small", seed=202)

    assert _conflict_edges(first) != _conflict_edges(second)
    first_enrollments = [
        list(section.students) for exam in first.exams for section in exam.sections
    ]
    second_enrollments = [
        list(section.students) for exam in second.exams for section in exam.sections
    ]
    assert first_enrollments != second_enrollments


@pytest.mark.parametrize("tier", ["small", "medium", "large"])
def test_named_tiers_structural_properties_and_stage1_feasibility(tier: SyntheticTier):
    config = get_synthetic_tier_config(tier)
    instance = generate_synthetic_instance(tier, seed=42)

    assert instance.metadata.tier == tier
    assert instance.metadata.seed == 42
    assert instance.problem.exams.count == config.num_exams
    assert instance.problem.slots.count == config.num_slots
    assert instance.problem.campuses.count == config.num_campuses
    assert instance.problem.campuses.count >= 2
    assert instance.problem.room_pools.count >= 2
    assert instance.metadata.num_multi_section_exams >= 1
    assert any(len(exam.sections) >= 2 for exam in instance.exams)
    assert config.oral_section_ratio == pytest.approx(0.20)
    assert instance.metadata.num_restricted_sections >= 1
    assert any(
        len(section.eligible_rooms) < instance.problem.rooms.count
        for exam in instance.exams
        for section in exam.sections
    )
    oral_section_count = sum(
        1 for exam in instance.exams for section in exam.sections if section.is_single_room
    )
    assert instance.metadata.num_oral_sections == oral_section_count
    assert instance.metadata.num_oral_sections >= 1
    assert instance.metadata.realized_conflict_density > 0.0

    # Planted schedule must pass Stage-1 feasibility validation and evaluate to a finite penalty.
    solvers.validate_schedule(instance.problem, list(instance.planted_schedule))
    penalty = solvers.evaluate_schedule(instance.problem, list(instance.planted_schedule))
    assert math.isfinite(penalty)
    assert penalty >= 0.0


def test_named_tiers_realize_approximately_twenty_percent_oral_sections():
    # Pool across 5 deterministic seeds per tier so Bernoulli sampling noise stays tight around 20%.
    for tier in ("small", "medium", "large"):
        total_sections = 0
        total_oral_sections = 0
        for seed in (42, 43, 44, 45, 46):
            instance = generate_synthetic_instance(tier, seed=seed)
            total_sections += instance.metadata.num_sections
            total_oral_sections += instance.metadata.num_oral_sections
        realized_ratio = total_oral_sections / total_sections
        assert 0.14 <= realized_ratio <= 0.26, (
            f"Tier {tier} realized oral ratio {realized_ratio:.3f} outside expected ~0.20 range"
        )


def _assert_stage2_planted_feasibility(instance: SyntheticInstance) -> None:
    room_result = solvers.assign_rooms(
        instance.problem,
        list(instance.planted_schedule),
        solvers.RoomAssignmentParams(slot_time_limit=5.0, num_workers=1),
    )
    assert room_result.is_found is True

    rooms_by_index = list(instance.rooms)
    section_index = 0
    used_rooms_by_slot: dict[int, set[int]] = {}
    for exam_index, exam in enumerate(instance.exams):
        slot_index = instance.planted_schedule[exam_index]
        slot_rooms = used_rooms_by_slot.setdefault(slot_index, set())
        for section in exam.sections:
            assigned_indices = list(room_result.rooms_for_section(section_index))
            section_index += 1
            assert len(assigned_indices) >= 1
            eligible_codes = set(section.eligible_rooms)
            assigned_rooms = [rooms_by_index[index] for index in assigned_indices]
            assert all(room.code in eligible_codes for room in assigned_rooms)
            assert len({room.campus for room in assigned_rooms}) == 1
            assert slot_rooms.isdisjoint(assigned_indices)
            slot_rooms.update(assigned_indices)
            if section.is_single_room:
                assert len(assigned_indices) == 1
            else:
                assert sum(room.capacity for room in assigned_rooms) >= len(section.students)


@pytest.mark.parametrize("tier", ["small", "medium", "large"])
def test_named_tiers_planted_schedule_is_stage2_feasible_with_oral_sections(tier: SyntheticTier):
    instance = generate_synthetic_instance(tier, seed=42)
    assert instance.metadata.num_oral_sections >= 1
    _assert_stage2_planted_feasibility(instance)


def test_tight_capacity_and_oral_sections_remain_stage1_feasible():
    config = SyntheticGeneratorConfig(
        num_exams=30,
        num_slots=10,
        num_campuses=3,
        conflict_density=0.25,
        restricted_pool_ratio=0.50,
        capacity_tightness=1.0,
        multi_section_ratio=0.40,
        max_sections_per_exam=3,
        min_section_students=20,
        max_section_students=80,
        oral_section_ratio=0.30,
        tier="tight_oral",
    )
    instance = generate_synthetic_instance(config, seed=7)

    assert any(section.is_single_room for exam in instance.exams for section in exam.sections)
    solvers.validate_schedule(instance.problem, list(instance.planted_schedule))
    _assert_stage2_planted_feasibility(instance)


def test_zero_conflict_and_unrestricted_single_campus_config_is_feasible():
    config = SyntheticGeneratorConfig(
        num_exams=10,
        num_slots=4,
        num_campuses=1,
        conflict_density=0.0,
        restricted_pool_ratio=0.0,
        capacity_tightness=0.90,
        multi_section_ratio=0.0,
        max_sections_per_exam=1,
    )
    instance = generate_synthetic_instance(config, seed=9)

    assert instance.metadata.realized_conflict_density == 0.0
    assert instance.metadata.num_restricted_sections == 0
    assert instance.metadata.num_multi_section_exams == 0
    assert instance.problem.room_pools.count == 1
    assert _conflict_edges(instance) == set()
    solvers.validate_schedule(instance.problem, list(instance.planted_schedule))


def test_boundary_configs_remain_stage1_feasible():
    # Fewer exams than slots, all sections restricted and oral.
    sparse_config = SyntheticGeneratorConfig(
        num_exams=4,
        num_slots=10,
        num_campuses=2,
        conflict_density=1.0,
        restricted_pool_ratio=1.0,
        capacity_tightness=1.0,
        multi_section_ratio=0.5,
        oral_section_ratio=1.0,
    )
    sparse_instance = generate_synthetic_instance(sparse_config, seed=11)
    assert sparse_instance.metadata.realized_conflict_density == 1.0
    assert sparse_instance.metadata.num_restricted_sections == sparse_instance.metadata.num_sections
    assert all(
        section.is_single_room for exam in sparse_instance.exams for section in exam.sections
    )
    solvers.validate_schedule(sparse_instance.problem, list(sparse_instance.planted_schedule))

    # conflict_density=1.0 with num_exams > num_slots clamps to the cross-slot maximum.
    dense_config = SyntheticGeneratorConfig(
        num_exams=12,
        num_slots=4,
        num_campuses=2,
        conflict_density=1.0,
        restricted_pool_ratio=1.0,
        capacity_tightness=1.0,
    )
    dense_instance = generate_synthetic_instance(dense_config, seed=13)
    assert 0.0 < dense_instance.metadata.realized_conflict_density < 1.0
    solvers.validate_schedule(dense_instance.problem, list(dense_instance.planted_schedule))


def test_metadata_is_json_serializable_and_immutable():
    instance = generate_synthetic_instance("small", seed=55)
    payload = instance.metadata.to_dict()

    assert json.loads(json.dumps(payload)) == payload
    assert payload["tier"] == "small"
    assert payload["seed"] == 55
    assert payload["config"] == SYNTHETIC_TIERS["small"].to_dict()
    assert payload["num_exams"] == instance.problem.exams.count
    assert payload["num_sections"] == instance.problem.sections.count
    assert payload["num_students"] == instance.problem.students.count
    assert payload["num_enrollments"] == instance.problem.students.total_enrollments
    assert payload["num_rooms"] == instance.problem.rooms.count
    assert payload["num_campuses"] == instance.problem.campuses.count
    assert payload["num_slots"] == instance.problem.slots.count
    assert payload["num_oral_sections"] == instance.metadata.num_oral_sections

    with pytest.raises(TypeError):
        SYNTHETIC_TIERS["small"] = SYNTHETIC_TIERS["medium"]  # type: ignore[index]


def test_invalid_tier_or_config_type_raises_value_error():
    with pytest.raises(ValueError, match="Unknown synthetic tier"):
        get_synthetic_tier_config("huge")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Unknown synthetic tier"):
        generate_synthetic_instance("huge")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="config_or_tier"):
        generate_synthetic_instance(123)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_seed", [True, False, 1.5, "42"])
def test_invalid_seed_raises_value_error(bad_seed: Any):
    with pytest.raises(ValueError, match="seed"):
        generate_synthetic_instance("small", seed=bad_seed)


@pytest.mark.parametrize(
    ("overrides", "expected_pattern"),
    [
        ({"num_exams": 1}, "num_exams"),
        ({"num_exams": 0}, "num_exams"),
        ({"num_exams": True}, "num_exams"),
        ({"num_slots": 1}, "num_slots"),
        ({"num_campuses": 0}, "num_campuses"),
        ({"conflict_density": -0.01}, "conflict_density"),
        ({"conflict_density": 1.01}, "conflict_density"),
        ({"conflict_density": float("nan")}, "conflict_density"),
        ({"restricted_pool_ratio": -0.1}, "restricted_pool_ratio"),
        ({"restricted_pool_ratio": 1.2}, "restricted_pool_ratio"),
        ({"capacity_tightness": 0.0}, "capacity_tightness"),
        ({"capacity_tightness": 1e-6}, "capacity_tightness"),
        ({"capacity_tightness": -0.5}, "capacity_tightness"),
        ({"capacity_tightness": 1.05}, "capacity_tightness"),
        ({"capacity_tightness": float("inf")}, "capacity_tightness"),
        ({"multi_section_ratio": -0.1}, "multi_section_ratio"),
        ({"multi_section_ratio": 1.1}, "multi_section_ratio"),
        ({"oral_section_ratio": -0.1}, "oral_section_ratio"),
        ({"oral_section_ratio": 1.1}, "oral_section_ratio"),
        ({"max_sections_per_exam": 0}, "max_sections_per_exam"),
        ({"multi_section_ratio": 0.3, "max_sections_per_exam": 1}, "max_sections_per_exam"),
        ({"num_campuses": 1, "restricted_pool_ratio": 0.2}, "num_campuses"),
        ({"min_section_students": 0}, "min_section_students"),
        ({"min_section_students": 30, "max_section_students": 20}, "max_section_students"),
    ],
)
def test_invalid_config_parameters_raise_value_error(
    overrides: dict[str, Any],
    expected_pattern: str,
):
    base = SYNTHETIC_TIERS["small"].to_dict()
    base.update(overrides)
    config = SyntheticGeneratorConfig(**base)

    with pytest.raises(ValueError, match=expected_pattern):
        generate_synthetic_instance(config, seed=42)
