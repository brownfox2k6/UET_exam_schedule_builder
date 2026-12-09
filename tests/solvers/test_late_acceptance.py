"""Behavioral TDD tests for the Late Acceptance Hill Climbing slot improver."""

import pytest

import solvers
from tests.solvers.helpers import DAY, assert_valid_schedule, compute_exact_penalty


def _build_funnel_local_minimum_problem() -> (
    tuple[list[solvers.Exam], solvers.ProblemData]
):
    pair_one_students = [f"s_{index}" for index in range(10)]
    pair_two_students = [f"u_{index}" for index in range(10)]
    exams = [
        solvers.Exam(
            "E0",
            3,
            [solvers.ExamSection("S0", pair_one_students, ["R0"])],
            [2 * DAY, 5 * DAY],
        ),
        solvers.Exam(
            "E1",
            3,
            [solvers.ExamSection("S1", pair_one_students, ["R0"])],
            [DAY, 4 * DAY],
        ),
        solvers.Exam(
            "E2",
            4,
            [solvers.ExamSection("S2", pair_two_students, ["R1"])],
            [DAY, 6 * DAY],
        ),
        solvers.Exam(
            "E3",
            4,
            [solvers.ExamSection("S3", pair_two_students, ["R1"])],
            [0],
        ),
    ]
    rooms = [solvers.Room("R0", 100), solvers.Room("R1", 100)]
    return exams, solvers.ProblemData(exams, rooms)


def test_lahc_escapes_strict_local_minimum_while_history_length_one_gets_stuck():
    exams, problem = _build_funnel_local_minimum_problem()
    eval_params = solvers.EvalParams(penalty_decay_base=2.0)

    # Sorted union timestamps: [0, DAY, 2*DAY, 4*DAY, 5*DAY, 6*DAY] (slots 0..5).
    # Initial [2, 3, 1, 0] has penalty 15.0 + 40.0 = 55.0.
    # Moving E2 downhill (1 -> 5) leads to the strict local minimum [2, 3, 5, 0]
    # (penalty 15.0 + 1.25 = 16.25), where every single move jumps uphill to >= 31.25.
    # Global optimum [4, 1, 5, 0] has penalty 3.75 + 1.25 = 5.0.
    initial_schedule = [2, 3, 1, 0]
    local_minimum_schedule = [2, 3, 5, 0]

    for ls_params in (
        solvers.LsParams(
            prob_1_move=1.0, prob_kempe=0.0, max_improvements=100, patience=1000
        ),
        solvers.LsParams(
            prob_1_move=0.5, prob_kempe=0.25, max_improvements=100, patience=1000
        ),
    ):
        greedy = solvers.improve_slots(
            problem, initial_schedule, ls_params, eval_params, base_seed=42
        )
        assert greedy.found
        assert greedy.schedule == local_minimum_schedule
        assert greedy.penalty == pytest.approx(16.25)

    # history_length == 1 acts as non-increasing hill climbing: drops to 16.25 and gets stuck.
    hill_climber = solvers.improve_slots_lahc(
        problem,
        initial_schedule,
        solvers.LahcParams(
            num_iters=500, history_length=1, prob_1_move=1.0, prob_kempe=0.0
        ),
        eval_params,
        base_seed=42,
    )
    assert hill_climber.found
    assert hill_climber.iterations == 500
    assert hill_climber.schedule == local_minimum_schedule
    assert hill_climber.penalty == pytest.approx(16.25)

    # Longer circular history remembers initial 55.0 long enough to accept the 31.25 bridge.
    escaped = solvers.improve_slots_lahc(
        problem,
        initial_schedule,
        solvers.LahcParams(
            num_iters=500, history_length=40, prob_1_move=1.0, prob_kempe=0.0
        ),
        eval_params,
        base_seed=42,
    )
    assert escaped.found
    assert escaped.iterations == 500
    assert escaped.schedule == [4, 1, 5, 0]
    assert escaped.penalty == pytest.approx(5.0)
    assert_valid_schedule(problem, exams, escaped.schedule)
    assert escaped.penalty == pytest.approx(
        compute_exact_penalty(problem, exams, escaped.schedule, 2.0)
    )

    # Starting directly inside the local minimum fills history with 16.25, so 31.25 is rejected.
    trapped_from_min = solvers.improve_slots_lahc(
        problem,
        local_minimum_schedule,
        solvers.LahcParams(
            num_iters=500, history_length=40, prob_1_move=1.0, prob_kempe=0.0
        ),
        eval_params,
        base_seed=42,
    )
    assert trapped_from_min.found
    assert trapped_from_min.schedule == local_minimum_schedule
    assert trapped_from_min.penalty == pytest.approx(16.25)


def test_lahc_history_length_one_accepts_neutral_plateau_moves():
    # Sorted union timestamps: [0, DAY, 2*DAY, 4*DAY]. Single room R0 fits one exam/slot.
    # Starting at [3, 1, 0] (penalty 30.0), E0 blocks slot 3 (delta=0.0 to move to slot 2),
    # unlocking E1 -> slot 3 (global optimum [2, 3, 0], penalty 3.75).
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
    eval_params = solvers.EvalParams(penalty_decay_base=2.0)
    initial_schedule = [3, 1, 0]

    strict_downhill = solvers.improve_slots(
        problem,
        initial_schedule,
        solvers.LsParams(
            prob_1_move=1.0, prob_kempe=0.0, max_improvements=100, patience=500
        ),
        eval_params,
        base_seed=42,
    )
    assert strict_downhill.found
    assert strict_downhill.schedule == initial_schedule
    assert strict_downhill.penalty == pytest.approx(30.0)

    non_increasing = solvers.improve_slots_lahc(
        problem,
        initial_schedule,
        solvers.LahcParams(
            num_iters=300, history_length=1, prob_1_move=1.0, prob_kempe=0.0
        ),
        eval_params,
        base_seed=42,
    )
    assert non_increasing.found
    assert non_increasing.schedule == [2, 3, 0]
    assert non_increasing.penalty == pytest.approx(3.75)
    assert_valid_schedule(problem, exams, non_increasing.schedule)


def test_lahc_zero_iterations_returns_initial_schedule_without_searching():
    _, problem = _build_funnel_local_minimum_problem()
    eval_params = solvers.EvalParams(penalty_decay_base=2.0)

    result = solvers.improve_slots_lahc(
        problem,
        [2, 3, 1, 0],
        solvers.LahcParams(num_iters=0),
        eval_params,
        base_seed=42,
    )
    assert result.found
    assert result.iterations == 0
    assert not result.stopped_early
    assert result.schedule == [2, 3, 1, 0]
    assert result.penalty == pytest.approx(55.0)
    assert len(result.history) == 1


def test_lahc_restart_patience_escapes_local_minimum_starting_inside_basin():
    exams, problem = _build_funnel_local_minimum_problem()
    evaluation_params = solvers.EvalParams(penalty_decay_base=2.0)
    local_minimum_schedule = [2, 3, 5, 0]

    # Starting directly inside the strict local minimum with restart_patience enabled perturbs
    # out of the basin and finds the global optimum [4, 1, 5, 0] (penalty 5.0).
    restarted = solvers.improve_slots_lahc(
        problem,
        local_minimum_schedule,
        solvers.LahcParams(
            num_iters=1000,
            history_length=20,
            prob_1_move=1.0,
            prob_kempe=0.0,
            restart_patience=30,
        ),
        evaluation_params,
        base_seed=42,
    )
    assert restarted.found
    assert restarted.schedule == [4, 1, 5, 0]
    assert restarted.penalty == pytest.approx(5.0)
    assert_valid_schedule(problem, exams, restarted.schedule)


def test_lahc_restart_respects_disabled_kempe_moves():
    # In this 4-exam Kempe-only dead-end, neither 1-move nor 2-swap can move [1, 0, 1, 2]
    # to [0, 1, 0, 2]; only a Kempe chain can. With prob_kempe=0.0, restart_patience must
    # not silently invoke Kempe chains.
    rooms = [solvers.Room("R0", 10), solvers.Room("R1", 10)]
    codes = ["R0", "R1"]
    exams = [
        solvers.Exam("E0", 2, [solvers.ExamSection("S0", ["s01"], codes)], [0, DAY]),
        solvers.Exam(
            "E1", 2, [solvers.ExamSection("S1", ["s01", "s12"], codes)], [0, DAY]
        ),
        solvers.Exam(
            "E2", 6, [solvers.ExamSection("S2", ["s12", "s23"], codes)], [0, DAY]
        ),
        solvers.Exam("E3", 6, [solvers.ExamSection("S3", ["s23"], codes)], [10 * DAY]),
    ]
    problem = solvers.ProblemData(exams, rooms)
    evaluation_params = solvers.EvalParams()

    result = solvers.improve_slots_lahc(
        problem,
        [1, 0, 1, 2],
        solvers.LahcParams(
            num_iters=300,
            history_length=10,
            prob_1_move=1.0,
            prob_kempe=0.0,
            restart_patience=20,
            guided_prob=0.5,
        ),
        evaluation_params,
        base_seed=42,
    )
    assert result.found
    assert result.schedule == [1, 0, 1, 2]
    assert_valid_schedule(problem, exams, result.schedule)


def test_late_acceptance_handles_zero_initial_penalty_with_restart():
    rooms = [solvers.Room("R0", 20)]
    exams = [
        solvers.Exam("E0", 5, [solvers.ExamSection("S0", ["u0"], ["R0"])], [0, DAY]),
        solvers.Exam(
            "E1", 5, [solvers.ExamSection("S1", ["u1"], ["R0"])], [DAY, 2 * DAY]
        ),
    ]
    problem = solvers.ProblemData(exams, rooms)
    result = solvers.improve_slots_lahc(
        problem,
        [0, 1],
        solvers.LahcParams(
            num_iters=50,
            history_length=10,
            restart_patience=10,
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


def test_lahc_fully_locked_problem_and_history_longer_than_iterations():
    rooms = [solvers.Room("R0", 10), solvers.Room("R1", 10)]
    exams = [
        solvers.Exam("E0", 3, [solvers.ExamSection("S0", ["s0"], ["R0"])], [0]),
        solvers.Exam("E1", 3, [solvers.ExamSection("S1", ["s0"], ["R1"])], [DAY]),
    ]
    problem = solvers.ProblemData(exams, rooms)
    evaluation_params = solvers.EvalParams(penalty_decay_base=2.0)

    result = solvers.improve_slots_lahc(
        problem,
        [0, 1],
        solvers.LahcParams(
            num_iters=5,
            history_length=50,
            prob_1_move=1.0,
            prob_kempe=0.0,
        ),
        evaluation_params,
        base_seed=42,
    )
    assert result.found
    assert result.iterations == 5
    assert not result.stopped_early
    assert result.schedule == [0, 1]
    assert result.penalty == pytest.approx(
        solvers.evaluate_schedule(problem, [0, 1], evaluation_params)
    )
    assert_valid_schedule(problem, exams, result.schedule)
