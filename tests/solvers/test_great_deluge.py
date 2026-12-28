"""Behavioral TDD tests for the classical Great Deluge slot improver."""

import pytest

import solvers
from tests.solvers.helpers import DAY, assert_valid_schedule, compute_exact_penalty


def _build_local_minimum_pair() -> tuple[list[solvers.Exam], solvers.ProblemData]:
    students = [f"s_{index}" for index in range(10)]
    exams = [
        solvers.Exam(
            "E0",
            3,
            [solvers.ExamSection("S0", students, ["R0"])],
            [2 * DAY, 5 * DAY],
        ),
        solvers.Exam(
            "E1",
            3,
            [solvers.ExamSection("S1", students, ["R0"])],
            [DAY, 4 * DAY],
        ),
    ]
    return exams, solvers.ProblemData(exams, [solvers.Room("R0", 100)])


def test_classical_gd_escapes_strict_local_minimum_where_local_search_gets_stuck():
    exams, problem = _build_local_minimum_pair()
    evaluation_params = solvers.EvaluationParams(penalty_decay_base=2.0)

    # Sorted union timestamps: [DAY, 2*DAY, 4*DAY, 5*DAY].
    # Starting [1, 2] has penalty 15.0; both feasible 1-moves ([3, 2], [1, 0]) sit at
    # penalty 30.0 (delta = +15.0), and global optimum [3, 0] sits at penalty 3.75.
    initial_schedule = [1, 2]

    for ls_params in (
        solvers.LocalSearch(
            weight_1_move=1.0,
            weight_kempe=0.0,
            weight_2_swap=0.0,
            max_improvements=100,
            patience=1000,
        ),
        solvers.LocalSearch(
            weight_1_move=0.5,
            weight_kempe=0.25,
            weight_2_swap=0.25,
            max_improvements=100,
            patience=1000,
        ),
    ):
        stuck = solvers.improve_slots(
            problem, initial_schedule, ls_params, evaluation_params, base_seed=42
        )
        assert stuck.is_found
        assert stuck.schedule == initial_schedule
        assert stuck.penalty == pytest.approx(15.0)

    # Insufficient water-level headroom (1.5 * 15 = 22.5 < 30.0) stays at [1, 2].
    low_level = solvers.improve_slots(
        problem,
        initial_schedule,
        solvers.GreatDeluge(
            num_iterations=500,
            initial_level_factor=1.5,
            weight_1_move=1.0,
            weight_kempe=0.0,
            weight_2_swap=0.0,
        ),
        evaluation_params,
        base_seed=42,
    )
    assert low_level.is_found
    assert low_level.iterations == 500
    assert low_level.schedule == initial_schedule
    assert low_level.penalty == pytest.approx(15.0)

    # Classical GD with water_level = 2.2 * 15 = 33.0 >= 30.0 escapes.
    escaped = solvers.improve_slots(
        problem,
        initial_schedule,
        solvers.GreatDeluge(
            num_iterations=500,
            initial_level_factor=2.2,
            weight_1_move=1.0,
            weight_kempe=0.0,
            weight_2_swap=0.0,
        ),
        evaluation_params,
        base_seed=42,
    )
    assert escaped.is_found
    assert escaped.iterations == 500
    assert escaped.schedule == [3, 0]
    assert escaped.penalty == pytest.approx(3.75)
    assert_valid_schedule(problem, exams, escaped.schedule)
    assert escaped.penalty == pytest.approx(
        compute_exact_penalty(problem, exams, escaped.schedule, 2.0)
    )


def test_gd_handles_time_budget_decay():
    exams, problem = _build_local_minimum_pair()
    evaluation_params = solvers.EvaluationParams(penalty_decay_base=2.0)

    timed = solvers.improve_slots(
        problem,
        [1, 2],
        solvers.GreatDeluge(
            num_iterations=None,
            initial_level_factor=2.2,
            weight_1_move=1.0,
            weight_kempe=0.0,
            weight_2_swap=0.0,
        ),
        evaluation_params,
        budget=solvers.SearchBudget(time_limit=0.05),
        base_seed=42,
    )
    assert timed.is_found
    assert timed.is_stopped_early
    assert timed.schedule == [3, 0]
    assert timed.penalty == pytest.approx(3.75)
    assert_valid_schedule(problem, exams, timed.schedule)


def test_gd_zero_iterations_returns_initial_schedule_without_searching():
    _, problem = _build_local_minimum_pair()
    evaluation_params = solvers.EvaluationParams(penalty_decay_base=2.0)

    zero_iterations = solvers.improve_slots(
        problem,
        [1, 2],
        solvers.GreatDeluge(num_iterations=0),
        evaluation_params,
        base_seed=42,
    )
    assert zero_iterations.is_found
    assert zero_iterations.iterations == 0
    assert not zero_iterations.is_stopped_early
    assert zero_iterations.schedule == [1, 2]
    assert zero_iterations.penalty == pytest.approx(15.0)
    assert len(zero_iterations.history) == 1


def test_gd_rejects_overflowed_initial_water_level():
    _, problem = _build_local_minimum_pair()
    params = solvers.GreatDeluge(num_iterations=1, initial_level_factor=1.7e308)

    with pytest.raises(OverflowError, match="initial water level"):
        solvers.improve_slots(
            problem, [1, 2], params, solvers.EvaluationParams(penalty_decay_base=2.0)
        )


def test_gd_callback_only_mode_decays_water_level_and_escapes():
    exams, problem = _build_local_minimum_pair()
    evaluation_params = solvers.EvaluationParams(penalty_decay_base=2.0)

    result = solvers.improve_slots(
        problem,
        [1, 2],
        solvers.GreatDeluge(
            num_iterations=None,
            initial_level_factor=2.2,
            weight_1_move=1.0,
            weight_kempe=0.0,
            weight_2_swap=0.0,
        ),
        evaluation_params,
        base_seed=42,
        callback=lambda iteration, _elapsed, _penalty: iteration < 2500,
    )
    assert result.is_found
    assert result.is_stopped_early
    assert result.schedule == [3, 0]
    assert result.penalty == pytest.approx(3.75)
    assert_valid_schedule(problem, exams, result.schedule)


def test_gd_unit_initial_level_factor_determinism(large_problem_data):
    exams, _, rooms, helper_params = large_problem_data
    problem = solvers.ProblemData(exams, rooms)
    initial = solvers.construct_slots(
        problem,
        solvers.DsaturConstruction(candidate_list_size=3, max_retries=20),
        helper_params.eval,
        base_seed=42,
    )
    assert initial.is_found

    params = solvers.GreatDeluge(
        num_iterations=1500,
        initial_level_factor=1.0,
    )
    first = solvers.improve_slots(
        problem, initial.schedule, params, helper_params.eval, base_seed=42
    )
    second = solvers.improve_slots(
        problem, initial.schedule, params, helper_params.eval, base_seed=42
    )
    assert first.is_found
    assert first.schedule == second.schedule
    assert first.penalty == second.penalty
    assert first.penalty <= initial.penalty + 1e-12
    assert_valid_schedule(problem, exams, first.schedule)
    assert first.penalty == pytest.approx(
        compute_exact_penalty(problem, exams, first.schedule, helper_params.eval.penalty_decay_base)
    )


def test_great_deluge_handles_zero_initial_penalty():
    rooms = [solvers.Room("R0", 20)]
    exams = [
        solvers.Exam("E0", 5, [solvers.ExamSection("S0", ["u0"], ["R0"])], [0, DAY]),
        solvers.Exam("E1", 5, [solvers.ExamSection("S1", ["u1"], ["R0"])], [DAY, 2 * DAY]),
    ]
    problem = solvers.ProblemData(exams, rooms)
    result = solvers.improve_slots(
        problem,
        [0, 1],
        solvers.GreatDeluge(
            num_iterations=50,
            initial_level_factor=1.2,
            weight_1_move=1.0,
            weight_kempe=0.0,
            weight_2_swap=0.0,
        ),
        solvers.EvaluationParams(),
        base_seed=42,
    )
    assert result.is_found
    assert result.iterations == 50
    assert result.penalty == pytest.approx(0.0)
    assert_valid_schedule(problem, exams, result.schedule)


def test_gd_dual_budget_respects_time_limit():
    exams, problem = _build_local_minimum_pair()
    evaluation_params = solvers.EvaluationParams(penalty_decay_base=2.0)

    result = solvers.improve_slots(
        problem,
        [1, 2],
        solvers.GreatDeluge(
            num_iterations=10_000_000,
            initial_level_factor=2.2,
            weight_1_move=1.0,
            weight_kempe=0.0,
            weight_2_swap=0.0,
        ),
        evaluation_params,
        budget=solvers.SearchBudget(time_limit=0.02),
        base_seed=42,
    )
    assert result.is_found
    assert result.is_stopped_early
    assert result.iterations < 10_000_000
    assert result.penalty <= 15.0 + 1e-12
    assert_valid_schedule(problem, exams, result.schedule)


def test_gd_accepts_neutral_plateau_moves_at_unit_level_factor():
    # Sorted union timestamps: [0, DAY, 2*DAY, 4*DAY]. Single room R0 fits one exam/slot.
    # With initial_level_factor=1.0, water_level drops strictly below 30.0 after step 0,
    # so moving E0 (3 -> 2, delta == 0.0) relies on the non-increasing delta <= 0.0 acceptance rule.
    blocker_students = [f"blocker_{index}" for index in range(5)]
    conflict_students = [f"shared_{index}" for index in range(10)]
    exams = [
        solvers.Exam(
            "E0",
            3,
            [solvers.ExamSection("S0", blocker_students, ["R0"])],
            [2 * DAY, 4 * DAY],
        ),
        solvers.Exam(
            "E1",
            3,
            [solvers.ExamSection("S1", conflict_students, ["R0"])],
            [DAY, 4 * DAY],
        ),
        solvers.Exam(
            "E2",
            3,
            [solvers.ExamSection("S2", conflict_students, ["R0"])],
            [0],
        ),
    ]
    problem = solvers.ProblemData(exams, [solvers.Room("R0", 100)])
    evaluation_params = solvers.EvaluationParams(penalty_decay_base=2.0)

    result = solvers.improve_slots(
        problem,
        [3, 1, 0],
        solvers.GreatDeluge(
            num_iterations=300,
            initial_level_factor=1.0,
            weight_1_move=1.0,
            weight_kempe=0.0,
            weight_2_swap=0.0,
        ),
        evaluation_params,
        base_seed=42,
    )
    assert result.is_found
    assert result.schedule == [2, 3, 0]
    assert result.penalty == pytest.approx(3.75)
    assert_valid_schedule(problem, exams, result.schedule)
