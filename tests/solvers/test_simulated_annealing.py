"""Behavioral TDD tests for the Simulated Annealing slot improver."""

import time

import pytest

import solvers
from tests.solvers.helpers import DAY, assert_valid_schedule, compute_exact_penalty


def _build_local_minimum_pair(suffix: str = "", room: str = "R0") -> list[solvers.Exam]:
    students = [f"s{suffix}_{index}" for index in range(10)]
    return [
        solvers.Exam(
            f"E0{suffix}",
            3,
            [solvers.ExamSection(f"S0{suffix}", students, [room])],
            [2 * DAY, 5 * DAY],
        ),
        solvers.Exam(
            f"E1{suffix}",
            3,
            [solvers.ExamSection(f"S1{suffix}", students, [room])],
            [DAY, 4 * DAY],
        ),
    ]


def test_sa_escapes_strict_local_minimum_where_local_search_gets_stuck():
    exams = _build_local_minimum_pair()
    rooms = [solvers.Room("R0", 100)]
    problem = solvers.ProblemData(exams, rooms)
    evaluation_params = solvers.EvaluationParams(penalty_decay_base=2.0)

    # Sorted union timestamps: [DAY, 2*DAY, 4*DAY, 5*DAY].
    # Initial [1, 2] sits at gap=2 days (exact penalty 15.0). Both feasible single
    # moves ([3, 2] and [1, 0]) sit at gap=1 day (penalty 30.0, delta=+15.0), swaps are
    # infeasible, and the global optimum [3, 0] sits at gap=4 days (penalty 3.75).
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

    frozen = solvers.improve_slots(
        problem,
        initial_schedule,
        solvers.SimulatedAnnealing(
            num_iterations=500,
            initial_temperature=1e-6,
            cooling_rate=0.99,
            min_temperature=1e-6,
            weight_1_move=1.0,
            weight_kempe=0.0,
            weight_2_swap=0.0,
        ),
        evaluation_params,
        base_seed=42,
    )
    assert frozen.is_found
    assert frozen.iterations == 500
    assert frozen.schedule == initial_schedule
    assert frozen.penalty == pytest.approx(15.0)

    warm = solvers.improve_slots(
        problem,
        initial_schedule,
        solvers.SimulatedAnnealing(
            num_iterations=500,
            initial_temperature=20.0,
            cooling_rate=0.99,
            min_temperature=1.0,
            weight_1_move=1.0,
            weight_kempe=0.0,
            weight_2_swap=0.0,
        ),
        evaluation_params,
        base_seed=42,
    )
    assert warm.is_found
    assert warm.iterations == 500
    assert warm.schedule == [3, 0]
    assert warm.penalty == pytest.approx(3.75)
    assert_valid_schedule(problem, exams, warm.schedule)
    assert warm.penalty == pytest.approx(compute_exact_penalty(problem, exams, warm.schedule, 2.0))


def test_sa_respects_cooling_rate_and_min_temp_floor():
    exams = _build_local_minimum_pair("a", "R0") + _build_local_minimum_pair("b", "R1")
    rooms = [solvers.Room("R0", 100), solvers.Room("R1", 100)]
    problem = solvers.ProblemData(exams, rooms)
    evaluation_params = solvers.EvaluationParams(penalty_decay_base=2.0)

    # Two independent copies of the strict local minimum ([1, 2, 1, 2], penalty 30.0).
    # Global optimum is [3, 0, 3, 0] (penalty 7.5); escaping only one pair yields 18.75.
    initial_schedule = [1, 2, 1, 2]

    # Fast quench to min_temperature=1e-9 drops T to 0.02 after step 0 (exp(-15/0.02) == 0.0),
    # so at most one pair can accept the +15.0 uphill move before freezing.
    quenched = solvers.improve_slots(
        problem,
        initial_schedule,
        solvers.SimulatedAnnealing(
            num_iterations=1000,
            initial_temperature=20.0,
            cooling_rate=1e-3,
            min_temperature=1e-9,
            weight_1_move=1.0,
            weight_kempe=0.0,
            weight_2_swap=0.0,
        ),
        evaluation_params,
        base_seed=42,
    )
    assert quenched.is_found
    assert quenched.penalty >= 18.75 - 1e-12

    # Same aggressive cooling_rate clamped by warm min_temperature=15.0 sustains uphill jumps.
    floored = solvers.improve_slots(
        problem,
        initial_schedule,
        solvers.SimulatedAnnealing(
            num_iterations=1000,
            initial_temperature=20.0,
            cooling_rate=1e-3,
            min_temperature=15.0,
            weight_1_move=1.0,
            weight_kempe=0.0,
            weight_2_swap=0.0,
        ),
        evaluation_params,
        base_seed=42,
    )
    assert floored.is_found
    assert floored.schedule == [3, 0, 3, 0]
    assert floored.penalty == pytest.approx(7.5)

    # Slow cooling from the same initial_temperature and cold min_temperature also reaches the
    # global optimum.
    gradual = solvers.improve_slots(
        problem,
        initial_schedule,
        solvers.SimulatedAnnealing(
            num_iterations=1000,
            initial_temperature=20.0,
            cooling_rate=0.995,
            min_temperature=1e-9,
            weight_1_move=1.0,
            weight_kempe=0.0,
            weight_2_swap=0.0,
        ),
        evaluation_params,
        base_seed=42,
    )
    assert gradual.is_found
    assert gradual.schedule == [3, 0, 3, 0]
    assert gradual.penalty == pytest.approx(7.5)


def test_sa_zero_iterations_returns_initial_schedule_without_searching():
    exams = _build_local_minimum_pair()
    problem = solvers.ProblemData(exams, [solvers.Room("R0", 100)])
    evaluation_params = solvers.EvaluationParams(penalty_decay_base=2.0)

    result = solvers.improve_slots(
        problem,
        [1, 2],
        solvers.SimulatedAnnealing(num_iterations=0),
        evaluation_params,
        base_seed=42,
    )
    assert result.is_found
    assert result.iterations == 0
    assert not result.is_stopped_early
    assert result.schedule == [1, 2]
    assert result.penalty == pytest.approx(15.0)
    assert len(result.history) == 1


def test_sa_dual_budget_respects_time_limit():
    exams = _build_local_minimum_pair("a", "R0") + _build_local_minimum_pair("b", "R1")
    rooms = [solvers.Room("R0", 100), solvers.Room("R1", 100)]
    problem = solvers.ProblemData(exams, rooms)
    evaluation_params = solvers.EvaluationParams(penalty_decay_base=2.0)

    dual_budget = solvers.improve_slots(
        problem,
        [1, 2, 1, 2],
        solvers.SimulatedAnnealing(
            num_iterations=10_000_000,
            initial_temperature=20.0,
            cooling_rate=0.999999,
            min_temperature=1e-3,
            weight_1_move=1.0,
            weight_kempe=0.0,
            weight_2_swap=0.0,
        ),
        evaluation_params,
        budget=solvers.SearchBudget(time_limit=0.02),
        base_seed=42,
    )
    assert dual_budget.is_found
    assert dual_budget.is_stopped_early
    assert dual_budget.penalty <= 30.0 + 1e-12
    assert_valid_schedule(problem, exams, dual_budget.schedule)


def test_sa_auto_cooling_rate_none_escapes_local_minimum():
    exams = _build_local_minimum_pair("a", "R0") + _build_local_minimum_pair("b", "R1")
    rooms = [solvers.Room("R0", 100), solvers.Room("R1", 100)]
    problem = solvers.ProblemData(exams, rooms)
    evaluation_params = solvers.EvaluationParams(penalty_decay_base=2.0)

    result = solvers.improve_slots(
        problem,
        [1, 2, 1, 2],
        solvers.SimulatedAnnealing(
            num_iterations=1000,
            initial_temperature=20.0,
            cooling_rate=None,
            min_temperature=1e-3,
            weight_1_move=1.0,
            weight_kempe=0.0,
            weight_2_swap=0.0,
        ),
        evaluation_params,
        base_seed=42,
    )
    assert result.is_found
    assert result.iterations == 1000
    assert result.schedule == [3, 0, 3, 0]
    assert result.penalty == pytest.approx(7.5)
    assert_valid_schedule(problem, exams, result.schedule)


def test_simulated_annealing_respects_explicit_cooling_rate_with_time_limit():
    exams = _build_local_minimum_pair("a", "R0") + _build_local_minimum_pair("b", "R1")
    rooms = [solvers.Room("R0", 100), solvers.Room("R1", 100)]
    problem = solvers.ProblemData(exams, rooms)
    evaluation_params = solvers.EvaluationParams(penalty_decay_base=2.0)

    # num_iterations=None + time_limit with rapid quench freezes before escaping both pairs.
    result = solvers.improve_slots(
        problem,
        [1, 2, 1, 2],
        solvers.SimulatedAnnealing(
            num_iterations=None,
            initial_temperature=20.0,
            cooling_rate=1e-3,
            min_temperature=1e-9,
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
    assert result.penalty >= 18.75 - 1e-12
    assert_valid_schedule(problem, exams, result.schedule)


def test_simulated_annealing_explicit_slow_cooling_not_quenched_by_time_limit():
    # 6 independent local-minimum pairs plus a tiny auxiliary exam that improves early,
    # triggering the callback to advance wall-clock time past 50% of time_limit while leaving
    # ample wall-clock margin (~450ms) for all 5000 iterations even in Debug builds.
    # With explicit cooling_rate=0.99999, temperature must stay near initial_temperature=20.0 so the
    # pairs escape, instead of being prematurely quenched by the time-based schedule.
    num_pairs = 6
    exams = []
    rooms = []
    initial_schedule = []
    for index in range(num_pairs):
        room_code = f"R{index}"
        rooms.append(solvers.Room(room_code, 100))
        exams.extend(_build_local_minimum_pair(f"p{index}", room_code))
        initial_schedule.extend([1, 2])

    rooms.append(solvers.Room("R_aux", 10))
    exams.extend(
        [
            solvers.Exam(
                "E_anchor",
                1,
                [solvers.ExamSection("S_anchor", ["aux"], ["R_aux"])],
                [DAY],
            ),
            solvers.Exam(
                "E_aux",
                1,
                [solvers.ExamSection("S_aux", ["aux"], ["R_aux"])],
                [2 * DAY, 5 * DAY],
            ),
        ]
    )
    initial_schedule.extend([0, 1])

    problem = solvers.ProblemData(exams, rooms)
    evaluation_params = solvers.EvaluationParams(penalty_decay_base=2.0)

    slept = False

    def progress_callback(_iterations: int, _elapsed: float, _penalty: float) -> bool:
        nonlocal slept
        if not slept:
            slept = True
            time.sleep(0.55)
        return True

    result = solvers.improve_slots(
        problem,
        initial_schedule,
        solvers.SimulatedAnnealing(
            num_iterations=5000,
            initial_temperature=20.0,
            cooling_rate=0.99999,
            min_temperature=1e-12,
            weight_1_move=1.0,
            weight_kempe=0.0,
            weight_2_swap=0.0,
        ),
        evaluation_params,
        budget=solvers.SearchBudget(time_limit=1.0),
        base_seed=42,
        callback=progress_callback,
    )
    assert slept
    assert result.is_found
    assert not result.is_stopped_early
    assert result.iterations == 5000
    # Each escaped pair drops from 15.0 to 3.75 (22.5 for all 6 pairs + 0.375 aux = 22.875).
    # If time-based quenching overrides explicit cooling_rate after the callback sleep,
    # temperature drops to ~4.5e-6 and most pairs remain frozen at 15.0 (penalty > 60.0).
    assert result.penalty < 35.0
    assert_valid_schedule(problem, exams, result.schedule)


def test_sa_derived_cooling_rate_does_not_underflow_on_extreme_temp_ratio():
    # min_temperature / initial_temperature = 1e-400 underflows double to 0.0; log-space cooling
    # must stay warm across the run and still escape the +15.0 barrier rather than freezing on
    # step 1.
    exams = _build_local_minimum_pair()
    problem = solvers.ProblemData(exams, [solvers.Room("R0", 100)])
    evaluation_params = solvers.EvaluationParams(penalty_decay_base=2.0)

    result = solvers.improve_slots(
        problem,
        [1, 2],
        solvers.SimulatedAnnealing(
            num_iterations=400,
            initial_temperature=1e200,
            cooling_rate=None,
            min_temperature=1e-200,
            weight_1_move=1.0,
            weight_kempe=0.0,
            weight_2_swap=0.0,
        ),
        evaluation_params,
        base_seed=42,
    )
    assert result.is_found
    assert result.iterations == 400
    assert result.schedule == [3, 0]
    assert result.penalty == pytest.approx(3.75)
    assert_valid_schedule(problem, exams, result.schedule)


def test_sa_auto_cooling_rate_none_with_time_limit_escapes_local_minimum():
    exams = _build_local_minimum_pair()
    problem = solvers.ProblemData(exams, [solvers.Room("R0", 100)])
    evaluation_params = solvers.EvaluationParams(penalty_decay_base=2.0)

    result = solvers.improve_slots(
        problem,
        [1, 2],
        solvers.SimulatedAnnealing(
            num_iterations=None,
            initial_temperature=20.0,
            cooling_rate=None,
            min_temperature=1e-3,
            weight_1_move=1.0,
            weight_kempe=0.0,
            weight_2_swap=0.0,
        ),
        evaluation_params,
        budget=solvers.SearchBudget(time_limit=0.05),
        base_seed=42,
    )
    assert result.is_found
    assert result.is_stopped_early
    assert result.schedule == [3, 0]
    assert result.penalty == pytest.approx(3.75)
    assert_valid_schedule(problem, exams, result.schedule)


def test_sa_auto_cooling_rate_none_callback_only_falls_back_to_default_cooling():
    exams = _build_local_minimum_pair()
    problem = solvers.ProblemData(exams, [solvers.Room("R0", 100)])
    evaluation_params = solvers.EvaluationParams(penalty_decay_base=2.0)

    result = solvers.improve_slots(
        problem,
        [1, 2],
        solvers.SimulatedAnnealing(
            num_iterations=None,
            initial_temperature=20.0,
            cooling_rate=None,
            min_temperature=1e-3,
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


def test_sa_accepts_neutral_plateau_moves_at_frozen_temperature():
    # Sorted union timestamps: [0, DAY, 2*DAY, 4*DAY]. Single room R0 fits one exam/slot.
    # Starting at [3, 1, 0] (penalty 30.0), moving E0 (3 -> 2) has delta == 0.0,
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
    evaluation_params = solvers.EvaluationParams(penalty_decay_base=2.0)

    result = solvers.improve_slots(
        problem,
        [3, 1, 0],
        solvers.SimulatedAnnealing(
            num_iterations=300,
            initial_temperature=1e-6,
            cooling_rate=0.99,
            min_temperature=1e-6,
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
