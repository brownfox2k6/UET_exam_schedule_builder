"""Dataset integrity and objective-alignment tests for Capacitated Toronto benchmarks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import solvers
from benchmarks.toronto_dataset import (
    DEFAULT_TORONTO_DATASET_DIRECTORY,
    TORONTO_INSTANCE_NAMES,
    TORONTO_INSTANCE_SPECIFICATIONS,
    TORONTO_SECONDS_PER_DAY,
    evaluate_toronto_penalty,
    get_toronto_instance_specification,
    load_toronto_dataset,
    raw_penalty_to_toronto_penalty,
    toronto_evaluation_params,
)


def test_registry_contains_all_thirteen_capacitated_toronto_instances():
    assert TORONTO_INSTANCE_NAMES == (
        "car91",
        "car92",
        "ear83",
        "hec92",
        "kfu93",
        "lse91",
        "pur93",
        "rye93",
        "sta83",
        "tre92",
        "uta92",
        "ute92",
        "yor83",
    )
    assert len(TORONTO_INSTANCE_SPECIFICATIONS) == 13
    assert get_toronto_instance_specification("car91").num_slots == 51
    assert get_toronto_instance_specification("car-s-91").name == "car91"
    assert get_toronto_instance_specification("CAR-S-91").name == "car91"
    assert get_toronto_instance_specification("rye-f-92").name == "rye93"
    assert get_toronto_instance_specification("rye92").name == "rye93"

    with pytest.raises(ValueError, match="Unknown Toronto instance"):
        get_toronto_instance_specification("nonexistent99")


@pytest.mark.parametrize("instance_name", TORONTO_INSTANCE_NAMES)
def test_all_thirteen_toronto_instances_match_published_specifications(instance_name: str):
    specification = get_toronto_instance_specification(instance_name)
    dataset = load_toronto_dataset(instance_name)
    metadata = dataset.metadata

    assert metadata.dataset == specification.name
    assert metadata.num_exams == specification.published_exams
    assert metadata.num_students == specification.published_students
    assert metadata.num_enrollments == specification.published_enrollments
    assert metadata.conflict_density == pytest.approx(
        specification.published_conflict_density, abs=0.01
    )
    assert metadata.num_slots == specification.num_slots
    assert metadata.slot_capacity == specification.slot_capacity

    assert dataset.problem.exams.count == specification.published_exams
    assert dataset.problem.slots.count == specification.num_slots
    assert dataset.problem.rooms.count == len(dataset.rooms)
    assert sum(room.capacity for room in dataset.rooms) == specification.slot_capacity
    assert len(dataset.slot_timestamps) == specification.num_slots
    for slot_index in range(1, len(dataset.slot_timestamps)):
        assert (
            dataset.slot_timestamps[slot_index] - dataset.slot_timestamps[slot_index - 1]
            == TORONTO_SECONDS_PER_DAY
        )
    assert all(exam.credits == 1 for exam in dataset.exams)
    assert all(len(exam.sections) == 1 for exam in dataset.exams)
    assert json.loads(json.dumps(metadata.to_dict())) == metadata.to_dict()


def test_pur93_and_car91_handle_blank_student_lines_per_version_i_convention():
    pur93 = load_toronto_dataset("pur93")
    assert pur93.metadata.num_students == 30_032
    assert pur93.metadata.num_active_students == 30_029

    car91 = load_toronto_dataset("car91")
    assert car91.metadata.num_students == 16_925
    assert car91.metadata.num_active_students == 16_925


def test_loader_accepts_short_dash_and_path_sources_case_insensitively():
    by_short = load_toronto_dataset("hec92")
    by_dash = load_toronto_dataset("hec-s-92")
    by_upper = load_toronto_dataset("HEC-S-92")
    by_path = load_toronto_dataset(DEFAULT_TORONTO_DATASET_DIRECTORY / "hec-s-92.crs")

    assert by_short.metadata == by_dash.metadata
    assert by_short.metadata == by_upper.metadata
    assert by_short.metadata == by_path.metadata


def test_loader_rejects_missing_or_malformed_files(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_toronto_dataset(tmp_path / "missing_instance")

    (tmp_path / "custom.crs").write_text("0001 2\n0002 1\n", encoding="utf-8")
    (tmp_path / "custom.stu").write_text("0001 0002\n0001\n", encoding="utf-8")
    with pytest.raises(ValueError, match="num_slots"):
        load_toronto_dataset(tmp_path / "custom")

    (tmp_path / "mismatch.crs").write_text("0001 3\n0002 1\n", encoding="utf-8")
    (tmp_path / "mismatch.stu").write_text("0001 0002\n0001\n", encoding="utf-8")
    with pytest.raises(ValueError, match="enrollment count"):
        load_toronto_dataset(tmp_path / "mismatch", num_slots=4, slot_capacity=10)

    (tmp_path / "unknown_exam.crs").write_text("0001 1\n", encoding="utf-8")
    (tmp_path / "unknown_exam.stu").write_text("0001 9999\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown exam"):
        load_toronto_dataset(tmp_path / "unknown_exam", num_slots=4, slot_capacity=10)


def test_toronto_penalty_matches_carter_formula_and_cpp_evaluator_on_synthetic_fixture(
    tmp_path: Path,
):
    # 3 exams, 5 students:
    # - E0 & E1 share 2 students (s1, s2)
    # - E1 & E2 share 1 student (s3)
    # - E0 & E2 share 1 student (s4)
    # - s5 takes only E0
    (tmp_path / "mini.crs").write_text("0001 4\n0002 3\n0003 2\n", encoding="utf-8")
    (tmp_path / "mini.stu").write_text(
        "0001 0002\n0001 0002\n0002 0003\n0001 0003\n0001\n",
        encoding="utf-8",
    )
    dataset = load_toronto_dataset(tmp_path / "mini", num_slots=8, slot_capacity=10)
    assert dataset.metadata.num_exams == 3
    assert dataset.metadata.num_students == 5
    assert dataset.metadata.num_enrollments == 9

    # Schedule: E0 -> slot 0, E1 -> slot 2 (gap=2, w=8), E2 -> slot 6 (E1-E2 gap=4 w=2, E0-E2 gap=6)
    # Canonical Carter penalty = (2 * 8 + 1 * 2 + 1 * 0) / 5 = 18 / 5 = 3.6
    schedule = [0, 2, 6]
    canonical = evaluate_toronto_penalty(dataset, schedule)
    assert canonical == pytest.approx(3.6, rel=1e-12, abs=1e-12)

    raw_penalty = solvers.evaluate_schedule(dataset.problem, schedule, toronto_evaluation_params())
    converted = raw_penalty_to_toronto_penalty(raw_penalty, dataset.metadata.num_students)
    assert converted == pytest.approx(canonical, rel=1e-12, abs=1e-12)

    with pytest.raises(ValueError, match="Student Conflict"):
        evaluate_toronto_penalty(dataset, [0, 0, 2])


def test_toronto_penalty_agrees_with_cpp_evaluator_on_real_tre92_schedule():
    dataset = load_toronto_dataset("tre92")
    params = toronto_evaluation_params()
    slot_result = solvers.construct_slots(
        dataset.problem,
        solvers.DsaturConstruction(),
        params,
        base_seed=42,
    )
    assert slot_result.is_found
    solvers.validate_schedule(dataset.problem, slot_result.schedule)

    canonical = evaluate_toronto_penalty(dataset, slot_result.schedule)
    converted = raw_penalty_to_toronto_penalty(
        slot_result.proximity_penalty,
        dataset.metadata.num_students,
    )
    assert converted == pytest.approx(canonical, rel=1e-12, abs=1e-12)


def test_synthetic_room_pool_allows_multiple_exams_per_slot_up_to_exact_seat_capacity(
    tmp_path: Path,
):
    # 4 non-conflicting exams with sizes 3, 3, 2, 2 and slot_capacity = 8.
    (tmp_path / "cap.crs").write_text("0001 3\n0002 3\n0003 2\n0004 2\n", encoding="utf-8")
    (tmp_path / "cap.stu").write_text(
        "0001\n0001\n0001\n0002\n0002\n0002\n0003\n0003\n0004\n0004\n",
        encoding="utf-8",
    )
    dataset = load_toronto_dataset(tmp_path / "cap", num_slots=2, slot_capacity=8)
    assert sum(room.capacity for room in dataset.rooms) == 8

    # Placing exams 0, 1, 2 (3 + 3 + 2 = 8 seats) in slot 0 and exam 3 (2 seats) in slot 1 is valid.
    solvers.validate_schedule(dataset.problem, [0, 0, 0, 1])

    # Placing all 4 exams (10 > 8 seats) in slot 0 violates per-slot seat capacity.
    with pytest.raises(ValueError, match="exceeds total room capacity"):
        solvers.validate_schedule(dataset.problem, [0, 0, 0, 0])
