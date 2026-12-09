"""Behavioral TDD tests for the Great Deluge and Flex-Deluge slot improver."""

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
    eval_params = solvers.EvalParams(penalty_decay_base=2.0)

    # Sorted union timestamps: [DAY, 2*DAY, 4*DAY, 5*DAY].
    # Starting [1, 2] has penalty 15.0; both feasible 1-moves ([3, 2], [1, 0]) sit at
    # penalty 30.0 (delta = +15.0), and global optimum [3, 0] sits at penalty 3.75.
    initial_schedule = [1, 2]

    for ls_params in (
        solvers.LsParams(
            prob_1_move=1.0, prob_kempe=0.0, max_improvements=100, patience=1000
        ),
        solvers.LsParams(
            prob_1_move=0.5, prob_kempe=0.25, max_improvements=100, patience=1000
        ),
    ):
        stuck = solvers.improve_slots(
            problem, initial_schedule, ls_params, eval_params, base_seed=42
        )
        assert stuck.found
        assert stuck.schedule == initial_schedule
        assert stuck.penalty == pytest.approx(15.0)

    # Insufficient water-level headroom (1.5 * 15 = 22.5 < 30.0) stays at [1, 2].
    low_level = solvers.improve_slots_gd(
        problem,
        initial_schedule,
        solvers.GdParams(
            num_iters=500,
            initial_level_factor=1.5,
            flexibility=0.0,
            prob_1_move=1.0,
            prob_kempe=0.0,
        ),
        eval_params,
        base_seed=42,
    )
    assert low_level.found
    assert low_level.iterations == 500
    assert low_level.schedule == initial_schedule
    assert low_level.penalty == pytest.approx(15.0)

    # Classical GD (flexibility == 0.0) with water_level = 2.2 * 15 = 33.0 >= 30.0 escapes.
    escaped = solvers.improve_slots_gd(
        problem,
        initial_schedule,
        solvers.GdParams(
            num_iters=500,
            initial_level_factor=2.2,
            flexibility=0.0,
            prob_1_move=1.0,
            prob_kempe=0.0,
        ),
        eval_params,
        base_seed=42,
    )
    assert escaped.found
    assert escaped.iterations == 500
    assert escaped.schedule == [3, 0]
    assert escaped.penalty == pytest.approx(3.75)
    assert_valid_schedule(problem, exams, escaped.schedule)
    assert escaped.penalty == pytest.approx(
        compute_exact_penalty(problem, exams, escaped.schedule, 2.0)
    )


def test_flex_deluge_differs_from_classical_gd_by_tightening_uphill_acceptance():
    exams, problem = _build_local_minimum_pair()
    eval_params = solvers.EvalParams(penalty_decay_base=2.0)
    initial_schedule = [1, 2]

    # At water_level = 2.2 * 15 = 33.0:
    # - classical GD (flexibility=0.0) allows <= 33.0 and escapes over the 30.0 barrier;
    # - Flex-Deluge (flexibility=0.5) restricts acceptance to <= 33 + 0.5*(15 - 33) = 24.0 < 30.0.
    tight_flex = solvers.improve_slots_gd(
        problem,
        initial_schedule,
        solvers.GdParams(
            num_iters=500,
            initial_level_factor=2.2,
            flexibility=0.5,
            prob_1_move=1.0,
            prob_kempe=0.0,
        ),
        eval_params,
        base_seed=42,
    )
    assert tight_flex.found
    assert tight_flex.schedule == initial_schedule
    assert tight_flex.penalty == pytest.approx(15.0)

    # Raising initial_level_factor to 3.2 gives acceptance level 48 + 0.5*(15 - 48) = 31.5 > 30.0.
    warm_flex = solvers.improve_slots_gd(
        problem,
        initial_schedule,
        solvers.GdParams(
            num_iters=500,
            initial_level_factor=3.2,
            flexibility=0.5,
            prob_1_move=1.0,
            prob_kempe=0.0,
        ),
        eval_params,
        base_seed=42,
    )
    assert warm_flex.found
    assert warm_flex.schedule == [3, 0]
    assert warm_flex.penalty == pytest.approx(3.75)
    assert_valid_schedule(problem, exams, warm_flex.schedule)

    # flexibility == 1.0 tightens acceptance all the way to current_penalty (no uphill moves).
    rigid = solvers.improve_slots_gd(
        problem,
        initial_schedule,
        solvers.GdParams(
            num_iters=500,
            initial_level_factor=10.0,
            flexibility=1.0,
            prob_1_move=1.0,
            prob_kempe=0.0,
        ),
        eval_params,
        base_seed=42,
    )
    assert rigid.found
    assert rigid.schedule == initial_schedule
    assert rigid.penalty == pytest.approx(15.0)


def test_gd_handles_time_budget_decay_and_zero_iterations():
    exams, problem = _build_local_minimum_pair()
    eval_params = solvers.EvalParams(penalty_decay_base=2.0)

    timed = solvers.improve_slots_gd(
        problem,
        [1, 2],
        solvers.GdParams(
            num_iters=None,
            initial_level_factor=2.2,
            flexibility=0.0,
            prob_1_move=1.0,
            prob_kempe=0.0,
        ),
        eval_params,
        budget=solvers.SearchBudget(time_limit=0.05),
        base_seed=42,
    )
    assert timed.found
    assert timed.stopped_early
    assert timed.schedule == [3, 0]
    assert timed.penalty == pytest.approx(3.75)
    assert_valid_schedule(problem, exams, timed.schedule)

    zero_iters = solvers.improve_slots_gd(
        problem,
        [1, 2],
        solvers.GdParams(num_iters=0),
        eval_params,
        base_seed=42,
    )
    assert zero_iters.found
    assert zero_iters.iterations == 0
    assert not zero_iters.stopped_early
    assert zero_iters.schedule == [1, 2]
    assert zero_iters.penalty == pytest.approx(15.0)
    assert len(zero_iters.history) == 1


def test_gd_rejects_overflowed_initial_water_level():
    _, problem = _build_local_minimum_pair()
    params = solvers.GdParams(num_iters=1, initial_level_factor=1.7e308)

    with pytest.raises(OverflowError, match="initial water level"):
        solvers.improve_slots_gd(
            problem, [1, 2], params, solvers.EvalParams(penalty_decay_base=2.0)
        )


def test_gd_callback_only_mode_decays_water_level_and_escapes():
    exams, problem = _build_local_minimum_pair()
    evaluation_params = solvers.EvalParams(penalty_decay_base=2.0)

    result = solvers.improve_slots_gd(
        problem,
        [1, 2],
        solvers.GdParams(
            num_iters=None,
            initial_level_factor=2.2,
            flexibility=0.0,
            prob_1_move=1.0,
            prob_kempe=0.0,
        ),
        evaluation_params,
        base_seed=42,
        callback=lambda iteration, _elapsed, _penalty: iteration < 2500,
    )
    assert result.found
    assert result.stopped_early
    assert result.schedule == [3, 0]
    assert result.penalty == pytest.approx(3.75)
    assert_valid_schedule(problem, exams, result.schedule)


def test_gd_nonlinear_decay_and_reheat_patience(large_problem_data):
    exams, _, rooms, helper_params = large_problem_data
    problem = solvers.ProblemData(exams, rooms)
    initial = solvers.construct_slots(
        problem,
        solvers.ConstructionParams(candidate_list_size=3, max_retries=20),
        helper_params.eval,
        base_seed=42,
    )
    assert initial.found

    params = solvers.GdParams(
        num_iters=2000,
        initial_level_factor=1.1,
        final_level_factor=0.2,
        flexibility=0.1,
        decay_exponent=2.0,
        reheat_patience=250,
    )
    first = solvers.improve_slots_gd(
        problem, initial.schedule, params, helper_params.eval, base_seed=42
    )
    second = solvers.improve_slots_gd(
        problem, initial.schedule, params, helper_params.eval, base_seed=42
    )
    assert first.found
    assert first.schedule == second.schedule
    assert first.penalty == second.penalty
    assert first.penalty <= initial.penalty + 1e-12
    assert_valid_schedule(problem, exams, first.schedule)
    assert first.penalty == pytest.approx(
        compute_exact_penalty(
            problem, exams, first.schedule, helper_params.eval.penalty_decay_base
        )
    )


def test_gd_reheat_with_unit_initial_level_factor_and_guided_prob(large_problem_data):
    exams, _, rooms, helper_params = large_problem_data
    problem = solvers.ProblemData(exams, rooms)
    initial = solvers.construct_slots(
        problem,
        solvers.ConstructionParams(candidate_list_size=3, max_retries=20),
        helper_params.eval,
        base_seed=42,
    )
    assert initial.found

    params = solvers.GdParams(
        num_iters=1500,
        initial_level_factor=1.0,
        reheat_patience=200,
        guided_prob=0.5,
    )
    result = solvers.improve_slots_gd(
        problem, initial.schedule, params, helper_params.eval, base_seed=42
    )
    assert result.found
    assert result.penalty <= initial.penalty + 1e-12
    assert_valid_schedule(problem, exams, result.schedule)
    assert result.penalty == pytest.approx(
        compute_exact_penalty(
            problem, exams, result.schedule, helper_params.eval.penalty_decay_base
        )
    )


def test_great_deluge_handles_zero_initial_penalty_with_reheat():
    rooms = [solvers.Room("R0", 20)]
    exams = [
        solvers.Exam("E0", 5, [solvers.ExamSection("S0", ["u0"], ["R0"])], [0, DAY]),
        solvers.Exam(
            "E1", 5, [solvers.ExamSection("S1", ["u1"], ["R0"])], [DAY, 2 * DAY]
        ),
    ]
    problem = solvers.ProblemData(exams, rooms)
    result = solvers.improve_slots_gd(
        problem,
        [0, 1],
        solvers.GdParams(
            num_iters=50,
            initial_level_factor=1.2,
            final_level_factor=0.5,
            reheat_patience=10,
            prob_1_move=1.0,
            prob_kempe=0.0,
        ),
        solvers.EvalParams(),
        base_seed=42,
    )
    assert result.found
    assert result.iterations == 50
    assert result.penalty == pytest.approx(0.0)
    assert_valid_schedule(problem, exams, result.schedule)


def test_gd_reheat_with_positive_final_level_factor_keeps_valid_improvement():
    exams, problem = _build_local_minimum_pair()
    evaluation_params = solvers.EvalParams(penalty_decay_base=2.0)

    result = solvers.improve_slots_gd(
        problem,
        [1, 2],
        solvers.GdParams(
            num_iters=500,
            initial_level_factor=2.2,
            final_level_factor=0.6,
            flexibility=0.0,
            reheat_patience=25,
            prob_1_move=1.0,
            prob_kempe=0.0,
        ),
        evaluation_params,
        base_seed=42,
    )
    assert result.found
    assert result.iterations == 500
    assert result.schedule == [3, 0]
    assert result.penalty == pytest.approx(3.75)
    assert_valid_schedule(problem, exams, result.schedule)
