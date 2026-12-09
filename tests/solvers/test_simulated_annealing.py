"""Behavioral TDD tests for the Simulated Annealing slot improver."""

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
    eval_params = solvers.EvalParams(penalty_decay_base=2.0)

    # Sorted union timestamps: [DAY, 2*DAY, 4*DAY, 5*DAY].
    # Initial [1, 2] sits at gap=2 days (exact penalty 15.0). Both feasible single
    # moves ([3, 2] and [1, 0]) sit at gap=1 day (penalty 30.0, delta=+15.0), swaps are
    # infeasible, and the global optimum [3, 0] sits at gap=4 days (penalty 3.75).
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

    frozen = solvers.improve_slots_sa(
        problem,
        initial_schedule,
        solvers.SaParams(
            num_iters=500,
            initial_temp=1e-6,
            cooling_rate=0.99,
            min_temp=1e-6,
            prob_1_move=1.0,
            prob_kempe=0.0,
        ),
        eval_params,
        base_seed=42,
    )
    assert frozen.found
    assert frozen.iterations == 500
    assert frozen.schedule == initial_schedule
    assert frozen.penalty == pytest.approx(15.0)

    warm = solvers.improve_slots_sa(
        problem,
        initial_schedule,
        solvers.SaParams(
            num_iters=500,
            initial_temp=20.0,
            cooling_rate=0.99,
            min_temp=1.0,
            prob_1_move=1.0,
            prob_kempe=0.0,
        ),
        eval_params,
        base_seed=42,
    )
    assert warm.found
    assert warm.iterations == 500
    assert warm.schedule == [3, 0]
    assert warm.penalty == pytest.approx(3.75)
    assert_valid_schedule(problem, exams, warm.schedule)
    assert warm.penalty == pytest.approx(
        compute_exact_penalty(problem, exams, warm.schedule, 2.0)
    )


def test_sa_respects_cooling_rate_and_min_temp_floor():
    exams = _build_local_minimum_pair("a", "R0") + _build_local_minimum_pair("b", "R1")
    rooms = [solvers.Room("R0", 100), solvers.Room("R1", 100)]
    problem = solvers.ProblemData(exams, rooms)
    eval_params = solvers.EvalParams(penalty_decay_base=2.0)

    # Two independent copies of the strict local minimum ([1, 2, 1, 2], penalty 30.0).
    # Global optimum is [3, 0, 3, 0] (penalty 7.5); escaping only one pair yields 18.75.
    initial_schedule = [1, 2, 1, 2]

    # Fast quench to min_temp=1e-9 drops T to 0.02 after step 0 (exp(-15/0.02) == 0.0),
    # so at most one pair can accept the +15.0 uphill move before freezing.
    quenched = solvers.improve_slots_sa(
        problem,
        initial_schedule,
        solvers.SaParams(
            num_iters=1000,
            initial_temp=20.0,
            cooling_rate=1e-3,
            min_temp=1e-9,
            prob_1_move=1.0,
            prob_kempe=0.0,
        ),
        eval_params,
        base_seed=42,
    )
    assert quenched.found
    assert quenched.penalty >= 18.75 - 1e-12

    # Same aggressive cooling_rate clamped by warm min_temp=15.0 sustains uphill jumps.
    floored = solvers.improve_slots_sa(
        problem,
        initial_schedule,
        solvers.SaParams(
            num_iters=1000,
            initial_temp=20.0,
            cooling_rate=1e-3,
            min_temp=15.0,
            prob_1_move=1.0,
            prob_kempe=0.0,
        ),
        eval_params,
        base_seed=42,
    )
    assert floored.found
    assert floored.schedule == [3, 0, 3, 0]
    assert floored.penalty == pytest.approx(7.5)

    # Slow cooling from the same initial_temp and cold min_temp also reaches global optimum.
    gradual = solvers.improve_slots_sa(
        problem,
        initial_schedule,
        solvers.SaParams(
            num_iters=1000,
            initial_temp=20.0,
            cooling_rate=0.995,
            min_temp=1e-9,
            prob_1_move=1.0,
            prob_kempe=0.0,
        ),
        eval_params,
        base_seed=42,
    )
    assert gradual.found
    assert gradual.schedule == [3, 0, 3, 0]
    assert gradual.penalty == pytest.approx(7.5)


def test_sa_zero_iterations_returns_initial_schedule_without_searching():
    exams = _build_local_minimum_pair()
    problem = solvers.ProblemData(exams, [solvers.Room("R0", 100)])
    eval_params = solvers.EvalParams(penalty_decay_base=2.0)

    result = solvers.improve_slots_sa(
        problem,
        [1, 2],
        solvers.SaParams(num_iters=0),
        eval_params,
        base_seed=42,
    )
    assert result.found
    assert result.iterations == 0
    assert not result.stopped_early
    assert result.schedule == [1, 2]
    assert result.penalty == pytest.approx(15.0)
    assert len(result.history) == 1


def test_sa_auto_initial_temp_scales_to_large_penalty_barrier():
    # Scale shared students by 100x so the uphill barrier is +1500.0 instead of +15.0.
    students = [f"s_{index}" for index in range(1000)]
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
    problem = solvers.ProblemData(exams, [solvers.Room("R0", 2000)])
    evaluation_params = solvers.EvalParams(penalty_decay_base=2.0)

    # Fixed cold initial_temp=1.0 cannot jump a +1500.0 barrier.
    frozen = solvers.improve_slots_sa(
        problem,
        [1, 2],
        solvers.SaParams(
            num_iters=500,
            initial_temp=1.0,
            cooling_rate=0.99,
            min_temp=1e-3,
            prob_1_move=1.0,
            prob_kempe=0.0,
            auto_initial_temp=False,
        ),
        evaluation_params,
        base_seed=42,
    )
    assert frozen.schedule == [1, 2]

    # auto_initial_temp calibrates temperature from the +1500.0 delta sample and escapes.
    calibrated = solvers.improve_slots_sa(
        problem,
        [1, 2],
        solvers.SaParams(
            num_iters=500,
            initial_temp=1.0,
            cooling_rate=0.99,
            min_temp=1e-3,
            prob_1_move=1.0,
            prob_kempe=0.0,
            auto_initial_temp=True,
            initial_acceptance_prob=0.8,
        ),
        evaluation_params,
        base_seed=42,
    )
    assert calibrated.found
    assert calibrated.schedule == [3, 0]
    assert calibrated.penalty == pytest.approx(375.0)
    assert_valid_schedule(problem, exams, calibrated.schedule)


def test_sa_reheat_and_dual_budget_cooling():
    exams = _build_local_minimum_pair("a", "R0") + _build_local_minimum_pair("b", "R1")
    rooms = [solvers.Room("R0", 100), solvers.Room("R1", 100)]
    problem = solvers.ProblemData(exams, rooms)
    evaluation_params = solvers.EvalParams(penalty_decay_base=2.0)

    # Rapid quench freezes after step 0, but reheating restores temperature to escape both pairs.
    reheated = solvers.improve_slots_sa(
        problem,
        [1, 2, 1, 2],
        solvers.SaParams(
            num_iters=2000,
            initial_temp=20.0,
            cooling_rate=1e-3,
            min_temp=1e-9,
            prob_1_move=1.0,
            prob_kempe=0.0,
            reheat_patience=25,
            reheat_factor=0.9,
        ),
        evaluation_params,
        base_seed=42,
    )
    assert reheated.found
    assert reheated.schedule == [3, 0, 3, 0]
    assert reheated.penalty == pytest.approx(7.5)
    assert_valid_schedule(problem, exams, reheated.schedule)

    # Dual budget (both num_iters and time_limit) runs cleanly and respects time_limit.
    dual_budget = solvers.improve_slots_sa(
        problem,
        [1, 2, 1, 2],
        solvers.SaParams(
            num_iters=10_000_000,
            initial_temp=20.0,
            cooling_rate=0.999999,
            min_temp=1e-3,
            prob_1_move=1.0,
            prob_kempe=0.0,
        ),
        evaluation_params,
        budget=solvers.SearchBudget(time_limit=0.02),
        base_seed=42,
    )
    assert dual_budget.found
    assert dual_budget.stopped_early
    assert dual_budget.penalty <= 30.0 + 1e-12
    assert_valid_schedule(problem, exams, dual_budget.schedule)


def test_sa_auto_cooling_rate_none_and_guided_sampling():
    exams = _build_local_minimum_pair("a", "R0") + _build_local_minimum_pair("b", "R1")
    rooms = [solvers.Room("R0", 100), solvers.Room("R1", 100)]
    problem = solvers.ProblemData(exams, rooms)
    evaluation_params = solvers.EvalParams(penalty_decay_base=2.0)

    result = solvers.improve_slots_sa(
        problem,
        [1, 2, 1, 2],
        solvers.SaParams(
            num_iters=1000,
            initial_temp=20.0,
            cooling_rate=None,
            min_temp=1e-3,
            prob_1_move=1.0,
            prob_kempe=0.0,
            guided_prob=0.5,
        ),
        evaluation_params,
        base_seed=42,
    )
    assert result.found
    assert result.iterations == 1000
    assert result.schedule == [3, 0, 3, 0]
    assert result.penalty == pytest.approx(7.5)
    assert_valid_schedule(problem, exams, result.schedule)


def test_sa_auto_cooling_retargets_after_reheat_without_time_limit():
    exams = _build_local_minimum_pair("a", "R0") + _build_local_minimum_pair("b", "R1")
    rooms = [solvers.Room("R0", 100), solvers.Room("R1", 100)]
    problem = solvers.ProblemData(exams, rooms)
    evaluation_params = solvers.EvalParams(penalty_decay_base=2.0)

    result = solvers.improve_slots_sa(
        problem,
        [1, 2, 1, 2],
        solvers.SaParams(
            num_iters=1000,
            initial_temp=20.0,
            cooling_rate=None,
            min_temp=1e-3,
            prob_1_move=1.0,
            prob_kempe=0.0,
            reheat_patience=100,
            reheat_factor=0.5,
        ),
        evaluation_params,
        base_seed=42,
    )
    assert result.found
    assert result.iterations == 1000
    assert result.schedule == [3, 0, 3, 0]
    assert result.penalty == pytest.approx(7.5)
    assert_valid_schedule(problem, exams, result.schedule)


def test_simulated_annealing_respects_explicit_cooling_rate_with_time_limit_and_zero_iterations():
    exams = _build_local_minimum_pair("a", "R0") + _build_local_minimum_pair("b", "R1")
    rooms = [solvers.Room("R0", 100), solvers.Room("R1", 100)]
    problem = solvers.ProblemData(exams, rooms)
    evaluation_params = solvers.EvalParams(penalty_decay_base=2.0)

    # num_iters=None + time_limit with explicit rapid quench freezes before escaping both pairs.
    result = solvers.improve_slots_sa(
        problem,
        [1, 2, 1, 2],
        solvers.SaParams(
            num_iters=None,
            initial_temp=20.0,
            cooling_rate=1e-3,
            min_temp=1e-9,
            prob_1_move=1.0,
            prob_kempe=0.0,
        ),
        evaluation_params,
        budget=solvers.SearchBudget(time_limit=0.02),
        base_seed=42,
    )
    assert result.found
    assert result.stopped_early
    assert result.penalty >= 18.75 - 1e-12
    assert_valid_schedule(problem, exams, result.schedule)

    # num_iters=0 with auto_initial_temp returns immediately without mutating schedule.
    zero_iterations = solvers.improve_slots_sa(
        problem,
        [1, 2, 1, 2],
        solvers.SaParams(
            num_iters=0,
            auto_initial_temp=True,
            prob_1_move=1.0,
            prob_kempe=0.0,
        ),
        evaluation_params,
        base_seed=42,
    )
    assert zero_iterations.found
    assert zero_iterations.iterations == 0
    assert zero_iterations.schedule == [1, 2, 1, 2]
    assert zero_iterations.penalty == pytest.approx(30.0)


def test_simulated_annealing_explicit_slow_cooling_not_quenched_by_time_limit():
    import time

    # 6 independent local-minimum pairs plus a tiny auxiliary exam that improves early,
    # triggering the callback to advance wall-clock time past 50% of time_limit while leaving
    # ample wall-clock margin (~100ms) for all 5000 iterations even in Debug builds.
    # With explicit cooling_rate=0.99999, temperature must stay near initial_temp=20.0 so the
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
    evaluation_params = solvers.EvalParams(penalty_decay_base=2.0)

    slept = False

    def progress_callback(_iterations: int, _elapsed: float, _penalty: float) -> bool:
        nonlocal slept
        if not slept:
            slept = True
            time.sleep(0.1)
        return True

    result = solvers.improve_slots_sa(
        problem,
        initial_schedule,
        solvers.SaParams(
            num_iters=5000,
            initial_temp=20.0,
            cooling_rate=0.99999,
            min_temp=1e-12,
            prob_1_move=1.0,
            prob_kempe=0.0,
        ),
        evaluation_params,
        budget=solvers.SearchBudget(time_limit=0.2),
        base_seed=42,
        callback=progress_callback,
    )
    assert slept
    assert result.found
    assert result.iterations == 5000
    # Each escaped pair drops from 15.0 to 3.75 (22.5 for all 6 pairs + 0.375 aux = 22.875).
    # If time-based quenching overrides explicit cooling_rate after the callback sleep,
    # temperature drops to ~4.5e-6 and most pairs remain frozen at 15.0 (penalty > 60.0).
    assert result.penalty < 35.0
    assert_valid_schedule(problem, exams, result.schedule)


def test_simulated_annealing_auto_initial_temp_falls_back_when_no_uphill_moves():
    rooms = [solvers.Room("R0", 20)]
    exams = [
        solvers.Exam("E0", 5, [solvers.ExamSection("S0", ["u0"], ["R0"])], [0]),
        solvers.Exam("E1", 5, [solvers.ExamSection("S1", ["u1"], ["R0"])], [DAY]),
    ]
    problem = solvers.ProblemData(exams, rooms)
    result = solvers.improve_slots_sa(
        problem,
        [0, 1],
        solvers.SaParams(
            num_iters=10,
            initial_temp=5.0,
            auto_initial_temp=True,
            prob_1_move=1.0,
            prob_kempe=0.0,
        ),
        solvers.EvalParams(),
        base_seed=42,
    )
    assert result.found
    assert result.schedule == [0, 1]
    assert result.penalty == pytest.approx(0.0)


def test_sa_derived_cooling_rate_does_not_underflow_on_extreme_temp_ratio():
    # min_temp / initial_temp = 1e-400 underflows double to 0.0; log-space cooling must stay
    # warm across the run and still escape the +15.0 barrier rather than freezing on step 1.
    exams = _build_local_minimum_pair()
    problem = solvers.ProblemData(exams, [solvers.Room("R0", 100)])
    evaluation_params = solvers.EvalParams(penalty_decay_base=2.0)

    result = solvers.improve_slots_sa(
        problem,
        [1, 2],
        solvers.SaParams(
            num_iters=400,
            initial_temp=1e200,
            cooling_rate=None,
            min_temp=1e-200,
            prob_1_move=1.0,
            prob_kempe=0.0,
        ),
        evaluation_params,
        base_seed=42,
    )
    assert result.found
    assert result.iterations == 400
    assert result.schedule == [3, 0]
    assert result.penalty == pytest.approx(3.75)
    assert_valid_schedule(problem, exams, result.schedule)
