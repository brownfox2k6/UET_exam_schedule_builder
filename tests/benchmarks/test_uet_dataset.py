"""Tests for the UET benchmark dataset loader and official-schedule baseline evaluator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import solvers
from benchmarks.uet_dataset import (
    ExamGrouping,
    evaluate_official_baseline,
    load_uet_dataset,
)

DAY = 86400


def _write_fixture(path: Path, payload: dict[str, Any]) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _make_synthetic_payload(*, include_actual_rooms: bool = True) -> dict[str, Any]:
    return {
        "metadata": {"dataset": "SYNTH_UET"},
        "slots": [
            {"timestamp": 2 * DAY, "datetime": "2025-06-03T08:00+07:00"},
            {"timestamp": 0, "datetime": "2025-06-01T08:00+07:00"},
            {"timestamp": DAY, "datetime": "2025-06-02T08:00+07:00"},
        ],
        "rooms": [
            {"code": "R_HL", "capacity": 40, "location": "Hoa Lac", "room_type": "classroom"},
            {"code": "R_XT_B", "capacity": 35, "location": "Xuan Thuy", "room_type": "classroom"},
            {"code": "R_XT_A", "capacity": 30, "location": "Xuan Thuy", "room_type": "classroom"},
        ],
        "sections": [
            {
                "code": "CS101 2",
                "exam_code": "CS101",
                "course_name": "Intro CS",
                "credits": 3,
                "campus": "Hoa Lac",
                "exam_format": "TL",
                "actual_timestamp": 0,
                "actual_datetime": "2025-06-01T08:00+07:00",
                "actual_rooms": ["R_HL"] if include_actual_rooms else [],
                "feasible_rooms": ["R_HL"],
                "students": ["s3", "s4"],
            },
            {
                "code": "CS101 1",
                "exam_code": "CS101",
                "course_name": "Intro CS",
                "credits": 3,
                "campus": "Xuan Thuy",
                "exam_format": "TL",
                "actual_timestamp": 0,
                "actual_datetime": "2025-06-01T08:00+07:00",
                "actual_rooms": ["R_XT_A"] if include_actual_rooms else [],
                "feasible_rooms": ["R_XT_A", "R_XT_B"],
                "students": ["s1", "s2"],
            },
            {
                "code": "ORAL1 1",
                "exam_code": "ORAL1",
                "course_name": "Oral Seminar",
                "credits": 2,
                "campus": "Xuan Thuy",
                "exam_format": "VĐ",
                "actual_timestamp": DAY,
                "actual_datetime": "2025-06-02T08:00+07:00",
                "actual_rooms": ["R_XT_A"] if include_actual_rooms else [],
                "feasible_rooms": ["R_XT_A", "R_XT_B"],
                "students": [f"oral_{index}" for index in range(45)] + ["s1"],
            },
            {
                "code": "CONFLICT1 1",
                "exam_code": "CONFLICT1",
                "course_name": "Conflicting Exam",
                "credits": 4,
                "campus": "Xuan Thuy",
                "exam_format": "TL",
                "actual_timestamp": 0,
                "actual_datetime": "2025-06-01T08:00+07:00",
                "actual_rooms": ["R_XT_A"] if include_actual_rooms else [],
                "feasible_rooms": ["R_XT_A", "R_XT_B"],
                "students": ["s2", "s5"],
            },
        ],
    }


def test_load_uet_242_1_deterministic_ordering_and_metadata():
    first = load_uet_dataset("UET_242_1")
    second = load_uet_dataset("UET_242_1")

    assert first.metadata.to_dict() == {
        "dataset": "UET_242_1",
        "num_exams": 31,
        "num_sections": 61,
        "num_students": 1464,
        "num_enrollments": 4691,
        "num_rooms": 35,
        "num_campuses": 2,
        "num_slots": 21,
        "grouping": "by_exam_and_timestamp",
        "use_room_pools": True,
        "room_capacity": None,
    }
    assert json.loads(json.dumps(first.metadata.to_dict())) == first.metadata.to_dict()
    assert [exam.code for exam in first.exams] == [exam.code for exam in second.exams]
    assert [exam.code for exam in first.exams] == sorted(exam.code for exam in first.exams)
    assert all(
        [section.code for section in exam.sections]
        == sorted(section.code for section in exam.sections)
        for exam in first.exams
    )
    assert [room.code for room in first.rooms] == sorted(room.code for room in first.rooms)
    assert list(first.slot_timestamps) == sorted(first.slot_timestamps)
    assert first.official_schedule == second.official_schedule
    assert first.problem.num_exams == 31
    assert first.problem.num_sections == 61
    assert first.problem.num_rooms == 35
    assert first.problem.num_slots == 21
    # Oral sections are marked single_room=True; seated sections default to False.
    oral_flags = [
        section.single_room
        for group in first.exam_sections
        for section in group
        if section.exam_format == "VĐ"
    ]
    seated_flags = [
        section.single_room
        for group in first.exam_sections
        for section in group
        if section.exam_format != "VĐ"
    ]
    assert len(oral_flags) == 5
    assert all(oral_flags)
    assert len(seated_flags) == 56
    assert not any(seated_flags)


def test_load_uet_242_2_grouping_room_pools_and_capacity_override():
    grouped = load_uet_dataset("UET_242_2", grouping="by_exam_and_timestamp")
    by_section = load_uet_dataset(
        "UET_242_2",
        grouping="by_section",
        use_room_pools=False,
        room_capacity=40,
    )

    assert grouped.metadata.num_exams == 238
    assert grouped.metadata.num_sections == 429
    assert grouped.metadata.num_students == 6486
    assert grouped.metadata.num_enrollments == 25870
    assert grouped.metadata.num_rooms == 45
    assert grouped.metadata.num_campuses == 2
    assert grouped.metadata.num_slots == 55
    assert grouped.metadata.room_capacity is None
    assert {room.capacity for room in grouped.rooms} == {30, 35, 40, 45, 50}

    assert by_section.metadata.num_exams == 429
    assert by_section.metadata.use_room_pools is False
    assert by_section.metadata.room_capacity == 40
    assert {room.capacity for room in by_section.rooms} == {40}
    assert all(
        len(section.feasible_rooms) == 45 for exam in by_section.exams for section in exam.sections
    )


@pytest.mark.parametrize("grouping", ["by_exam_and_timestamp", "by_section"])
def test_official_baseline_uet_242_1_matches_solver_evaluator(grouping: ExamGrouping):
    dataset = load_uet_dataset("UET_242_1", grouping=grouping)
    evaluation_params = solvers.EvaluationParams(penalty_decay_base=2.0)

    baseline = evaluate_official_baseline(dataset, evaluation_params)
    solver_penalty = solvers.evaluate_schedule(
        dataset.problem, list(dataset.official_schedule), evaluation_params
    )

    assert baseline.stage1_feasible is True
    assert baseline.student_conflicts == 0
    assert baseline.student_conflict_pairs == 0
    assert baseline.pool_violations == 0
    assert baseline.proximity_penalty == pytest.approx(solver_penalty, rel=1e-9, abs=1e-9)

    clamped_params = solvers.EvaluationParams(penalty_decay_base=2.0, max_penalty_days=4.0)
    clamped_baseline = evaluate_official_baseline(dataset, clamped_params)
    clamped_solver_penalty = solvers.evaluate_schedule(
        dataset.problem, list(dataset.official_schedule), clamped_params
    )
    assert clamped_baseline.proximity_penalty == pytest.approx(
        clamped_solver_penalty, rel=1e-9, abs=1e-9
    )
    assert clamped_baseline.proximity_penalty < baseline.proximity_penalty
    assert baseline.room_count == 137
    assert baseline.shared_room_conflicts == 6
    assert baseline.unused_capacity == 1192
    assert baseline.extra_locations == (2 if grouping == "by_exam_and_timestamp" else 0)
    assert json.loads(json.dumps(baseline.to_dict())) == baseline.to_dict()


def test_official_baseline_uet_242_2_handles_conflicts_without_crashing():
    grouped = load_uet_dataset("UET_242_2", grouping="by_exam_and_timestamp")
    by_section = load_uet_dataset("UET_242_2", grouping="by_section")

    grouped_baseline = evaluate_official_baseline(grouped)
    section_baseline = evaluate_official_baseline(by_section)

    assert grouped_baseline.stage1_feasible is False
    assert grouped_baseline.student_conflicts == 13
    assert grouped_baseline.student_conflict_pairs == 7
    assert grouped_baseline.pool_violations == 0
    assert grouped_baseline.proximity_penalty == pytest.approx(
        21537.314440908765, rel=1e-9, abs=1e-9
    )
    assert grouped_baseline.room_count == 780
    assert grouped_baseline.shared_room_conflicts == 20
    assert grouped_baseline.extra_locations == 8
    assert grouped_baseline.unused_capacity == 5933

    assert section_baseline.stage1_feasible is False
    assert section_baseline.student_conflicts == 13
    assert section_baseline.student_conflict_pairs == 8
    assert section_baseline.extra_locations == 4
    assert section_baseline.proximity_penalty == pytest.approx(
        grouped_baseline.proximity_penalty, rel=1e-9, abs=1e-9
    )


def test_synthetic_fixture_exact_stage1_and_stage2_baseline_metrics(tmp_path: Path):
    fixture_path = _write_fixture(tmp_path / "synth.json", _make_synthetic_payload())
    dataset = load_uet_dataset(fixture_path, grouping="by_exam_and_timestamp")

    # Verify deterministic ordering of Exams and Exam Sections within CS101.
    assert [exam.code for exam in dataset.exams] == ["CONFLICT1", "CS101", "ORAL1"]
    assert [section.code for section in dataset.exams[1].sections] == ["CS101 1", "CS101 2"]

    # Independent hand calculation:
    # - CONFLICT1 <-> CS101 share student "s2" at same slot 0 -> 1 conflict, 1 pair.
    # - CS101 <-> ORAL1 share student "s1" across 1-day gap:
    #     base=2.0 -> 1 * (3 + 2) * 2^(-1) = 2.5
    #     base=4.0 -> 1 * (3 + 2) * 4^(-1) = 1.25
    # - Stage 2:
    #     Unique (slot, room): (0, R_HL), (0, R_XT_A), (1, R_XT_A) -> room_count = 3.
    #     Shared (slot, room): (0, R_XT_A) used by CS101 1 & CONFLICT1 1 -> 1 shared conflict.
    #     extra_locations: CS101 spans Hoa Lac + Xuan Thuy -> 1.
    #     unused_capacity: unique seated rooms (R_HL=40, R_XT_A=30 -> 70 seats) minus
    #     seated students (2 + 2 + 2 = 6) = 64 (ORAL1 contributes 0).
    baseline_default = evaluate_official_baseline(dataset)
    assert baseline_default.proximity_penalty == pytest.approx(2.5)
    assert baseline_default.student_conflicts == 1
    assert baseline_default.student_conflict_pairs == 1
    assert baseline_default.pool_violations == 0
    assert baseline_default.stage1_feasible is False
    assert baseline_default.room_count == 3
    assert baseline_default.shared_room_conflicts == 1
    assert baseline_default.extra_locations == 1
    assert baseline_default.unused_capacity == 64

    baseline_base4 = evaluate_official_baseline(
        dataset, solvers.EvaluationParams(penalty_decay_base=4.0)
    )
    assert baseline_base4.proximity_penalty == pytest.approx(1.25)

    baseline_clamped_two_days = evaluate_official_baseline(
        dataset, solvers.EvaluationParams(penalty_decay_base=2.0, max_penalty_days=2.0)
    )
    assert baseline_clamped_two_days.proximity_penalty == pytest.approx(5.0 * (2.0**-1 - 2.0**-2))

    baseline_clamped_one_day = evaluate_official_baseline(
        dataset, solvers.EvaluationParams(penalty_decay_base=2.0, max_penalty_days=1.0)
    )
    assert baseline_clamped_one_day.proximity_penalty == 0.0

    baseline_clamped_half_day = evaluate_official_baseline(
        dataset, solvers.EvaluationParams(penalty_decay_base=2.0, max_penalty_days=0.5)
    )
    assert baseline_clamped_half_day.proximity_penalty == 0.0


def test_synthetic_fixture_without_actual_rooms_sets_stage2_metrics_to_none(tmp_path: Path):
    fixture_path = _write_fixture(
        tmp_path / "no_rooms.json",
        _make_synthetic_payload(include_actual_rooms=False),
    )
    dataset = load_uet_dataset(fixture_path)
    baseline = evaluate_official_baseline(dataset)

    assert baseline.proximity_penalty == pytest.approx(2.5)
    assert baseline.student_conflicts == 1
    assert baseline.room_count is None
    assert baseline.shared_room_conflicts is None
    assert baseline.extra_locations is None
    assert baseline.unused_capacity is None


def test_synthetic_fixture_detects_pool_violation(tmp_path: Path):
    payload = {
        "metadata": {"dataset": "POOL_OVERFLOW"},
        "slots": [{"timestamp": 0, "datetime": "2025-06-01T08:00+07:00"}],
        "rooms": [{"code": "R1", "capacity": 30, "location": "XT", "room_type": "classroom"}],
        "sections": [
            {
                "code": "E1 1",
                "exam_code": "E1",
                "credits": 3,
                "exam_format": "TL",
                "actual_timestamp": 0,
                "actual_rooms": ["R1"],
                "feasible_rooms": ["R1"],
                "students": ["s1", "s2"],
            },
            {
                "code": "E2 1",
                "exam_code": "E2",
                "credits": 3,
                "exam_format": "TL",
                "actual_timestamp": 0,
                "actual_rooms": ["R1"],
                "feasible_rooms": ["R1"],
                "students": ["s3", "s4"],
            },
        ],
    }
    dataset = load_uet_dataset(_write_fixture(tmp_path / "overflow.json", payload))
    baseline = evaluate_official_baseline(dataset)

    assert baseline.student_conflicts == 0
    assert baseline.pool_violations == 1
    assert baseline.stage1_feasible is False


def test_load_uet_dataset_validation_errors(tmp_path: Path):
    with pytest.raises(ValueError, match="Unsupported grouping"):
        load_uet_dataset("UET_242_1", grouping="by_exam")  # type: ignore[arg-type]

    for bad_capacity in (0, -5, True):
        with pytest.raises(ValueError, match="room_capacity"):
            load_uet_dataset("UET_242_1", room_capacity=bad_capacity)

    with pytest.raises(FileNotFoundError, match="not found"):
        load_uet_dataset("NON_EXISTENT_DATASET")

    # Unknown actual_timestamp
    bad_timestamp = _make_synthetic_payload()
    bad_timestamp["sections"][0]["actual_timestamp"] = 999
    with pytest.raises(ValueError, match="not in dataset slots"):
        load_uet_dataset(_write_fixture(tmp_path / "bad_timestamp.json", bad_timestamp))

    # Unknown feasible_rooms code
    bad_room = _make_synthetic_payload()
    bad_room["sections"][0]["feasible_rooms"] = ["NO_SUCH_ROOM"]
    with pytest.raises(ValueError, match="unknown feasible room"):
        load_uet_dataset(_write_fixture(tmp_path / "bad_room.json", bad_room))

    # Inconsistent credits within same (exam_code, actual_timestamp)
    bad_credits = _make_synthetic_payload()
    bad_credits["sections"][0]["credits"] = 5
    with pytest.raises(ValueError, match="inconsistent section credits"):
        load_uet_dataset(_write_fixture(tmp_path / "bad_credits.json", bad_credits))


def test_official_baseline_includes_high_load_penalty_matching_solver_evaluator():
    dataset = load_uet_dataset("UET_242_1", grouping="by_exam_and_timestamp")
    high_load_params = solvers.EvaluationParams(
        penalty_decay_base=2.0,
        high_load_penalty_weight=500.0,
        high_load_threshold=0.1,
    )

    baseline = evaluate_official_baseline(dataset, high_load_params)
    solver_total = solvers.evaluate_schedule(
        dataset.problem, list(dataset.official_schedule), high_load_params
    )

    assert baseline.stage1_feasible is True
    assert baseline.high_load_penalty > 0.0
    assert baseline.total_penalty == pytest.approx(
        baseline.proximity_penalty + baseline.high_load_penalty, rel=1e-9, abs=1e-9
    )
    assert baseline.total_penalty == pytest.approx(solver_total, rel=1e-9, abs=1e-9)
