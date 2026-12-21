"""Slot-solver contract suite plus Construction, Evaluator, SlotState, ACO, and LS tests."""

import time
from dataclasses import dataclass
from math import inf, isfinite

import pytest

import solvers
from tests.solvers.helpers import DAY, assert_valid_schedule, compute_exact_penalty


@dataclass(frozen=True)
class SlotSolverSpec:
    fast_params: object
    multi_iteration_params: object
    long_params: object
    infeasible_params: object
    expected_multi_iterations: int | None
    expected_long_max_iterations: int
    expected_infeasible_iterations: int


def _make_aco_params(num_iterations=15, num_ants=20, **overrides):
    params = solvers.AntColonyOptimization()
    params.num_iterations = num_iterations
    params.num_ants = num_ants
    for key, value in overrides.items():
        setattr(params, key, value)
    return params


SLOT_SOLVERS = [
    pytest.param(
        SlotSolverSpec(
            fast_params=lambda: solvers.AntColonyOptimization(num_iterations=4, num_ants=12),
            multi_iteration_params=lambda: solvers.AntColonyOptimization(
                num_iterations=6, num_ants=15
            ),
            long_params=lambda: solvers.AntColonyOptimization(num_iterations=10_000, num_ants=20),
            infeasible_params=lambda: solvers.AntColonyOptimization(num_iterations=2, num_ants=2),
            expected_multi_iterations=6,
            expected_long_max_iterations=10_000,
            expected_infeasible_iterations=2,
        ),
        id="aco",
    ),
    pytest.param(
        SlotSolverSpec(
            fast_params=lambda: solvers.DsaturConstruction(candidate_list_size=1, max_retries=10),
            multi_iteration_params=lambda: solvers.DsaturConstruction(
                candidate_list_size=3, max_retries=10
            ),
            long_params=lambda: solvers.DsaturConstruction(
                candidate_list_size=1, max_retries=100_000
            ),
            infeasible_params=lambda: solvers.DsaturConstruction(
                candidate_list_size=1, max_retries=2
            ),
            expected_multi_iterations=None,
            expected_long_max_iterations=100_000,
            expected_infeasible_iterations=2,
        ),
        id="construction",
    ),
]


# --- Parameterized slot-solver contract tests (extend SLOT_SOLVERS for new metaheuristics) ---


@pytest.mark.parametrize("spec", SLOT_SOLVERS)
def test_slot_solver_valid_schedule_and_exact_penalty(spec, large_problem_data):
    exams, _, rooms, hp = large_problem_data
    problem = solvers.ProblemData(exams, rooms)

    result = solvers.construct_slots(problem, spec.fast_params(), hp.eval, base_seed=777)
    assert result.found
    assert result.iterations >= 1
    assert result.elapsed_seconds >= 0.0
    assert not result.stopped_early
    assert_valid_schedule(problem, exams, result.schedule)
    expected_penalty = compute_exact_penalty(
        problem, exams, result.schedule, hp.eval.penalty_decay_base
    )
    assert result.penalty == pytest.approx(expected_penalty)


@pytest.mark.parametrize("spec", SLOT_SOLVERS)
def test_slot_solver_determinism_without_time_limit(spec, large_problem_data):
    exams, _, rooms, hp = large_problem_data
    problem = solvers.ProblemData(exams, rooms)
    params = spec.fast_params()

    result_a = solvers.construct_slots(problem, params, hp.eval, base_seed=12345)
    result_b = solvers.construct_slots(problem, params, hp.eval, base_seed=12345)

    assert result_a.found
    assert result_b.found
    assert result_a.penalty == result_b.penalty
    assert result_a.schedule == result_b.schedule
    assert result_a.iterations == result_b.iterations


@pytest.mark.parametrize("spec", SLOT_SOLVERS)
def test_slot_solver_stochasticity_with_different_seeds(spec, large_problem_data):
    exams, _, rooms, helper_params = large_problem_data
    problem = solvers.ProblemData(exams, rooms)
    params = spec.multi_iteration_params()

    result_a = solvers.construct_slots(problem, params, helper_params.eval, base_seed=111)
    result_b = solvers.construct_slots(problem, params, helper_params.eval, base_seed=222)

    assert result_a.found
    assert result_b.found
    assert (result_a.penalty, result_a.schedule) != (
        result_b.penalty,
        result_b.schedule,
    )


@pytest.mark.parametrize("spec", SLOT_SOLVERS)
def test_slot_solver_history_is_monotone_and_matches_result(spec, large_problem_data):
    exams, _, rooms, hp = large_problem_data
    problem = solvers.ProblemData(exams, rooms)
    params = spec.multi_iteration_params()
    callback_events = []

    def python_callback(iteration, elapsed, best_cost):
        callback_events.append((iteration, elapsed, best_cost))

    result = solvers.construct_slots(
        problem, params, hp.eval, base_seed=999, callback=python_callback
    )

    assert result.found
    iterations, elapsed_times, callback_penalties = zip(*callback_events)
    if spec.expected_multi_iterations is not None:
        assert iterations == tuple(range(1, spec.expected_multi_iterations + 1))
    else:
        assert iterations == tuple(range(1, result.iterations + 1))
    assert elapsed_times == tuple(sorted(elapsed_times))
    assert callback_penalties == tuple(sorted(callback_penalties, reverse=True))
    assert callback_penalties[-1] == result.penalty

    assert result.history
    history_times = [point.elapsed_seconds for point in result.history]
    history_penalties = [point.penalty for point in result.history]
    assert history_times == sorted(history_times)
    assert all(a > b for a, b in zip(history_penalties, history_penalties[1:]))
    assert history_penalties[-1] == result.penalty


@pytest.mark.parametrize("spec", SLOT_SOLVERS)
def test_slot_solver_respects_time_budget(spec, large_problem_data):
    if spec.expected_multi_iterations is None:
        # Constructive solver ends in 1 iteration on feasible inputs; test budget on retries.
        exams = [
            solvers.Exam("E0", 3, [solvers.ExamSection("S0", ["shared"], ["R0"])], [0]),
            solvers.Exam("E1", 3, [solvers.ExamSection("S1", ["shared"], ["R0"])], [0]),
        ]
        problem = solvers.ProblemData(exams, [solvers.Room("R0", 10)])
        evaluation_params = solvers.EvaluationParams()
    else:
        exams, _, rooms, helper_params = large_problem_data
        problem = solvers.ProblemData(exams, rooms)
        evaluation_params = helper_params.eval

    params = spec.long_params()
    budget = solvers.SearchBudget(time_limit=1e-4)

    result = solvers.construct_slots(
        problem, params, evaluation_params, budget=budget, base_seed=42
    )
    assert result.stopped_early
    assert result.iterations < spec.expected_long_max_iterations


@pytest.mark.parametrize("spec", SLOT_SOLVERS)
def test_slot_solver_callback_cancellation_and_none_return(spec, large_problem_data):
    exams, _, rooms, hp = large_problem_data
    problem = solvers.ProblemData(exams, rooms)
    params = spec.multi_iteration_params()

    seen_continue = []

    def continue_callback(iteration, elapsed, penalty):
        seen_continue.append(iteration)
        return None

    full = solvers.construct_slots(
        problem, params, hp.eval, base_seed=7, callback=continue_callback
    )
    assert not full.stopped_early
    assert seen_continue == list(range(1, full.iterations + 1))

    if spec.expected_multi_iterations is None:
        # Use infeasible multi-retry run to test mid-search cancellation on constructive solvers.
        infeasible = solvers.ProblemData(
            [
                solvers.Exam("E0", 3, [solvers.ExamSection("S0", ["shared"], ["R0"])], [0]),
                solvers.Exam("E1", 3, [solvers.ExamSection("S1", ["shared"], ["R0"])], [0]),
            ],
            [solvers.Room("R0", 10)],
        )
        seen_cancel = []

        def cancel_infeasible_callback(iteration, elapsed, penalty):
            seen_cancel.append(iteration)
            return iteration < 2

        cancelled = solvers.construct_slots(
            infeasible,
            solvers.DsaturConstruction(max_retries=5),
            hp.eval,
            base_seed=7,
            callback=cancel_infeasible_callback,
        )
        assert cancelled.stopped_early
        assert cancelled.iterations == 2
        assert seen_cancel == [1, 2]
        assert not cancelled.found
        return

    seen_cancel = []

    def cancel_callback(iteration, elapsed, penalty):
        seen_cancel.append(iteration)
        return iteration < 2

    cancelled = solvers.construct_slots(
        problem, params, hp.eval, base_seed=7, callback=cancel_callback
    )
    assert cancelled.stopped_early
    assert cancelled.iterations == 2
    assert seen_cancel == [1, 2]
    assert cancelled.found
    assert_valid_schedule(problem, exams, cancelled.schedule)


@pytest.mark.parametrize("spec", SLOT_SOLVERS)
def test_slot_solver_callback_exception_propagates_and_remains_reusable(spec):
    params = spec.infeasible_params()
    exam = solvers.Exam("E", 3, [solvers.ExamSection("S", ["student"], ["R0"])], [0])
    problem = solvers.ProblemData([exam], [solvers.Room("R0", 10)])
    evaluation_params = solvers.EvaluationParams()

    def failing_callback(iteration, elapsed, penalty):
        raise RuntimeError("callback failed")

    with pytest.raises(RuntimeError, match="callback failed"):
        solvers.construct_slots(problem, params, evaluation_params, callback=failing_callback)

    recovered = solvers.construct_slots(problem, params, evaluation_params)
    assert recovered.found
    assert recovered.schedule == [0]


def _infeasible_conflict_problem() -> solvers.ProblemData:
    exams = [
        solvers.Exam("E0", 3, [solvers.ExamSection("S0", ["shared"], ["R0", "R1"])], [0]),
        solvers.Exam("E1", 3, [solvers.ExamSection("S1", ["shared"], ["R0", "R1"])], [0]),
    ]
    return solvers.ProblemData(exams, [solvers.Room("R0", 10), solvers.Room("R1", 10)])


def _infeasible_seat_capacity_problem() -> solvers.ProblemData:
    exams = [
        solvers.Exam("E0", 3, [solvers.ExamSection("S0", ["a0", "a1", "a2"], ["R0"])], [0]),
        solvers.Exam("E1", 3, [solvers.ExamSection("S1", ["b0", "b1", "b2"], ["R0"])], [0]),
    ]
    return solvers.ProblemData(exams, [solvers.Room("R0", 4)])


def _infeasible_pool_capacity_problem() -> solvers.ProblemData:
    exams = [
        solvers.Exam("E0", 3, [solvers.ExamSection("S0", ["a"], ["R0"])], [0]),
        solvers.Exam("E1", 3, [solvers.ExamSection("S1", ["b"], ["R0"])], [0]),
    ]
    return solvers.ProblemData(exams, [solvers.Room("R0", 10), solvers.Room("R1", 100)])


@pytest.mark.parametrize("spec", SLOT_SOLVERS)
@pytest.mark.parametrize(
    "build_problem",
    [
        pytest.param(_infeasible_conflict_problem, id="conflict"),
        pytest.param(_infeasible_seat_capacity_problem, id="capacity_seats"),
        pytest.param(_infeasible_pool_capacity_problem, id="capacity_pool"),
    ],
)
def test_slot_solver_reports_not_found_on_infeasible_problems(spec, build_problem):
    problem = build_problem()
    params = spec.infeasible_params()
    progress = []

    result = solvers.construct_slots(
        problem,
        params,
        solvers.EvaluationParams(),
        callback=lambda iteration, _elapsed, penalty: progress.append((iteration, penalty)),
    )
    assert not result.found
    assert result.schedule == []
    assert result.penalty == inf
    assert result.history == []
    assert progress == [(i, inf) for i in range(1, spec.expected_infeasible_iterations + 1)]


@pytest.mark.parametrize("spec", SLOT_SOLVERS)
@pytest.mark.parametrize("base_seed", [0, 2**64 - 1])
def test_slot_solver_handles_64bit_boundary_seeds(spec, base_seed):
    rooms = [solvers.Room("R0", 10), solvers.Room("R1", 10), solvers.Room("R2", 10)]
    codes = [r.code for r in rooms]
    exams = [
        solvers.Exam(
            "E0",
            3,
            [solvers.ExamSection("S0", ["s01", "s02"], codes)],
            [0, DAY, 3 * DAY],
        ),
        solvers.Exam("E1", 3, [solvers.ExamSection("S1", ["s01"], codes)], [0, DAY, 3 * DAY]),
        solvers.Exam("E2", 3, [solvers.ExamSection("S2", ["s02"], codes)], [0, DAY, 3 * DAY]),
    ]
    problem = solvers.ProblemData(exams, rooms)
    params = spec.fast_params()
    evaluation_params = solvers.EvaluationParams()

    first = solvers.construct_slots(problem, params, evaluation_params, base_seed=base_seed)
    second = solvers.construct_slots(problem, params, evaluation_params, base_seed=base_seed)
    assert first.found
    assert first.schedule == second.schedule
    assert first.penalty == second.penalty
    assert_valid_schedule(problem, exams, first.schedule)


# --- Constructive baseline, SlotEvaluator, and SlotState primitive tests ---


def test_construct_slots_breaks_equal_cost_ties_randomly_across_seeds():
    # Two disjoint exams over 4 slots with 0 conflicts: every slot has delta == 0.0.
    # A broken tie-break (like lexicographic pair sort) would always pick slot 0 for every seed.
    exams = [
        solvers.Exam(
            "E0",
            3,
            [solvers.ExamSection("S0", ["a"], ["R0"])],
            [0, DAY, 2 * DAY, 3 * DAY],
        ),
        solvers.Exam(
            "E1",
            3,
            [solvers.ExamSection("S1", ["b"], ["R0"])],
            [0, DAY, 2 * DAY, 3 * DAY],
        ),
    ]
    problem = solvers.ProblemData(exams, [solvers.Room("R0", 10)])
    params = solvers.DsaturConstruction(candidate_list_size=1, max_retries=1)
    evaluation_params = solvers.EvaluationParams()

    chosen_schedules = {
        tuple(solvers.construct_slots(problem, params, evaluation_params, base_seed=seed).schedule)
        for seed in range(20)
    }
    assert len(chosen_schedules) > 1


def test_construct_slots_candidate_list_size_broadens_selection():
    exams = [
        solvers.Exam("E0", 3, [solvers.ExamSection("S0", ["shared"], ["R0"])], [0]),
        solvers.Exam(
            "E1",
            3,
            [solvers.ExamSection("S1", ["shared"], ["R0"])],
            [DAY, 3 * DAY, 10 * DAY],
        ),
    ]
    problem = solvers.ProblemData(exams, [solvers.Room("R0", 10)])
    evaluation_params = solvers.EvaluationParams()

    greedy_schedules = {
        tuple(
            solvers.construct_slots(
                problem,
                solvers.DsaturConstruction(candidate_list_size=1, max_retries=1),
                evaluation_params,
                base_seed=seed,
            ).schedule
        )
        for seed in range(20)
    }
    assert greedy_schedules == {(0, 3)}

    top_two_schedules = {
        tuple(
            solvers.construct_slots(
                problem,
                solvers.DsaturConstruction(candidate_list_size=2, max_retries=1),
                evaluation_params,
                base_seed=seed,
            ).schedule
        )
        for seed in range(20)
    }
    assert top_two_schedules == {(0, 2), (0, 3)}


def test_local_search_kempe_chain_rejects_ineligible_mid_chain_slot():
    # E0(1) - E1(0) - E2(1) - E3(2) forms a Kempe chain between slots 0 and 1.
    # Moving E2 from slot 1 to slot 0 lowers penalty against E3 (slot 2), but E1 only permits [0].
    rooms = [solvers.Room("R0", 10), solvers.Room("R1", 10)]
    codes = ["R0", "R1"]
    exams = [
        solvers.Exam("E0", 2, [solvers.ExamSection("S0", ["s01"], codes)], [0, DAY]),
        solvers.Exam("E1", 2, [solvers.ExamSection("S1", ["s01", "s12"], codes)], [0]),
        solvers.Exam("E2", 6, [solvers.ExamSection("S2", ["s12", "s23"], codes)], [0, DAY]),
        solvers.Exam("E3", 6, [solvers.ExamSection("S3", ["s23"], codes)], [10 * DAY]),
    ]
    problem = solvers.ProblemData(exams, rooms)
    result = solvers.improve_slots(
        problem,
        [1, 0, 1, 2],
        solvers.LocalSearch(
            weight_1_move=0.0,
            weight_kempe=1.0,
            weight_2_swap=0.0,
            max_improvements=10,
            patience=100,
        ),
        solvers.EvaluationParams(),
        base_seed=42,
    )
    assert result.schedule == [1, 0, 1, 2]
    assert_valid_schedule(problem, exams, result.schedule)


def test_local_search_kempe_chain_respects_stage1_pool_capacity():
    # Pool {R0} only has 1 room (capacity 10). Swapping Kempe chain {E0 -> 1, E1 -> 0} would move
    # E1 away from E3 (slot 2) and lower penalty, except E0 + E2 would both require R0 in slot 1.
    rooms = [solvers.Room("R0", 10), solvers.Room("R1", 10)]
    exams = [
        solvers.Exam("E0", 6, [solvers.ExamSection("S0", ["s01"], ["R0"])], [0, DAY]),
        solvers.Exam("E1", 6, [solvers.ExamSection("S1", ["s01", "s12"], ["R1"])], [0, DAY]),
        solvers.Exam("E2", 1, [solvers.ExamSection("S2", ["s2"], ["R0"])], [DAY]),
        solvers.Exam("E3", 6, [solvers.ExamSection("S3", ["s12"], ["R1"])], [10 * DAY]),
    ]
    problem = solvers.ProblemData(exams, rooms)
    result = solvers.improve_slots(
        problem,
        [0, 1, 1, 2],
        solvers.LocalSearch(
            weight_1_move=0.0,
            weight_kempe=1.0,
            weight_2_swap=0.0,
            max_improvements=10,
            patience=100,
        ),
        solvers.EvaluationParams(),
        base_seed=42,
    )
    assert result.schedule == [0, 1, 1, 2]
    assert_valid_schedule(problem, exams, result.schedule)


def test_local_search_kempe_operator_escapes_1_move_and_2_swap_dead_end():
    rooms = [solvers.Room("R0", 10), solvers.Room("R1", 10)]
    codes = ["R0", "R1"]
    exams = [
        solvers.Exam("E0", 2, [solvers.ExamSection("S0", ["s01"], codes)], [0, DAY]),
        solvers.Exam("E1", 2, [solvers.ExamSection("S1", ["s01", "s12"], codes)], [0, DAY]),
        solvers.Exam("E2", 6, [solvers.ExamSection("S2", ["s12", "s23"], codes)], [0, DAY]),
        solvers.Exam("E3", 6, [solvers.ExamSection("S3", ["s23"], codes)], [10 * DAY]),
    ]
    problem = solvers.ProblemData(exams, rooms)
    evaluation_params = solvers.EvaluationParams()

    # Neither 1-move nor 2-swap can improve [1, 0, 1, 2], so default LS (weight_kempe=0.0) stalls.
    stalled = solvers.improve_slots(
        problem,
        [1, 0, 1, 2],
        solvers.LocalSearch(
            weight_1_move=0.5,
            weight_kempe=0.0,
            weight_2_swap=0.5,
            max_improvements=10,
            patience=100,
        ),
        evaluation_params,
        base_seed=42,
    )
    assert stalled.schedule == [1, 0, 1, 2]

    # With weight_kempe=1.0, Kempe chain moves {E0->0, E1->1, E2->0} strictly improving the penalty.
    improved = solvers.improve_slots(
        problem,
        [1, 0, 1, 2],
        solvers.LocalSearch(
            weight_1_move=0.0,
            weight_kempe=1.0,
            weight_2_swap=0.0,
            max_improvements=10,
            patience=100,
        ),
        evaluation_params,
        base_seed=42,
    )
    assert improved.schedule == [0, 1, 0, 2]
    assert improved.penalty < stalled.penalty
    assert improved.penalty == pytest.approx(
        compute_exact_penalty(
            problem, exams, improved.schedule, evaluation_params.penalty_decay_base
        )
    )


def test_local_search_mixed_kempe_maintains_exact_penalty_and_determinism_on_large_problem(
    large_problem_data,
):
    exams, _, rooms, helper_params = large_problem_data
    problem = solvers.ProblemData(exams, rooms)
    initial = solvers.construct_slots(
        problem,
        solvers.DsaturConstruction(candidate_list_size=2, max_retries=10),
        helper_params.eval,
        base_seed=55,
    )
    assert initial.found

    ls_params = solvers.LocalSearch(
        weight_1_move=0.3, weight_kempe=0.4, weight_2_swap=0.3, max_improvements=200, patience=500
    )
    improved = solvers.improve_slots(
        problem, initial.schedule, ls_params, helper_params.eval, base_seed=99
    )
    repeated = solvers.improve_slots(
        problem, initial.schedule, ls_params, helper_params.eval, base_seed=99
    )

    assert improved.found
    assert improved.penalty <= initial.penalty + 1e-12
    assert improved.schedule == repeated.schedule
    assert improved.penalty == repeated.penalty
    assert_valid_schedule(problem, exams, improved.schedule)
    assert improved.penalty == pytest.approx(
        compute_exact_penalty(
            problem, exams, improved.schedule, helper_params.eval.penalty_decay_base
        )
    )


# --- ACO-specific tests ---


def test_aco_run_one_iteration(large_problem_data):
    exams, _, rooms, helper_params = large_problem_data
    helper_params.aco.num_iterations = 1

    problem = solvers.ProblemData(exams, rooms)
    result = solvers.construct_slots(problem, helper_params.aco, helper_params.eval, base_seed=100)

    assert result.found
    assert result.iterations == 1
    assert_valid_schedule(problem, exams, result.schedule)
    assert result.penalty == pytest.approx(
        compute_exact_penalty(
            problem, exams, result.schedule, helper_params.eval.penalty_decay_base
        )
    )


@pytest.mark.parametrize(
    ("tau_bounds", "alpha", "beta"),
    [
        ((2.0, 3.0), 1000.0, 1.0),
        ((0.01, 0.02), 200.0, 2.0),
        ((0.01, 0.02), 5.0, 200.0),
    ],
)
def test_aco_log_space_weights_handle_extreme_parameters(tau_bounds, alpha, beta):
    exams = [
        solvers.Exam("E0", 3, [solvers.ExamSection("S0", ["shared"], ["R0"])], [0]),
        solvers.Exam("E1", 3, [solvers.ExamSection("S1", ["shared"], ["R0"])], [DAY, 30 * DAY]),
    ]
    problem = solvers.ProblemData(exams, [solvers.Room("R0", 10)])
    aco = solvers.AntColonyOptimization()
    aco.num_ants = 10
    aco.num_iterations = 3
    aco.set_tau_bounds(*tau_bounds)
    aco.alpha = alpha
    aco.beta = beta
    eval_p = solvers.EvaluationParams()

    result = solvers.construct_slots(problem, aco, eval_p, base_seed=42)
    assert result.found
    assert isfinite(result.penalty)
    assert_valid_schedule(problem, exams, result.schedule)
    assert result.penalty == pytest.approx(
        compute_exact_penalty(problem, exams, result.schedule, eval_p.penalty_decay_base)
    )
    if beta >= 200.0:
        assert result.schedule == [0, 2]


def test_aco_log_space_weights_handle_inf_minus_inf_nan():
    exams = [
        solvers.Exam("E0", 3, [solvers.ExamSection("S0", ["shared"], ["R0"])], [0]),
        solvers.Exam("E1", 3, [solvers.ExamSection("S1", ["shared"], ["R0"])], [DAY, 30 * DAY]),
    ]
    problem = solvers.ProblemData(exams, [solvers.Room("R0", 10)])
    aco = solvers.AntColonyOptimization()
    aco.num_ants = 10
    aco.num_iterations = 5
    aco.rho = 0.5
    aco.set_tau_bounds(0.5, 2.0)
    aco.alpha = 1e308
    aco.beta = 1e308
    evaluation_params = solvers.EvaluationParams()

    result = solvers.construct_slots(problem, aco, evaluation_params, base_seed=42)
    assert result.found
    assert isfinite(result.penalty)
    assert_valid_schedule(problem, exams, result.schedule)
    assert result.penalty == pytest.approx(
        compute_exact_penalty(problem, exams, result.schedule, evaluation_params.penalty_decay_base)
    )


def test_aco_solves_tight_graph_coloring_with_multi_section_conflicts():
    rooms = [solvers.Room("R0", 10), solvers.Room("R1", 10)]
    codes = ["R0", "R1"]
    e0 = solvers.Exam(
        "E0",
        2,
        [
            solvers.ExamSection("E0_S1", ["s01"], codes),
            solvers.ExamSection("E0_S2", ["s02"], codes),
        ],
        [0, DAY, 2 * DAY],
    )
    e1 = solvers.Exam(
        "E1",
        3,
        [
            solvers.ExamSection("E1_S1", ["s01"], codes),
            solvers.ExamSection("E1_S2", ["s12", "s12_b"], codes),
        ],
        [0, DAY, 2 * DAY],
    )
    e2 = solvers.Exam(
        "E2",
        4,
        [
            solvers.ExamSection("E2_S1", ["s02", "s12"], codes),
            solvers.ExamSection("E2_S2", ["s12_b"], codes),
        ],
        [0, DAY, 2 * DAY],
    )
    exams = [e0, e1, e2]
    problem = solvers.ProblemData(exams, rooms)
    aco = solvers.AntColonyOptimization()
    aco.num_ants = 10
    aco.num_iterations = 5
    eval_p = solvers.EvaluationParams()

    result = solvers.construct_slots(problem, aco, eval_p, base_seed=7)
    assert result.found
    assert len(set(result.schedule)) == 3
    assert_valid_schedule(problem, exams, result.schedule)
    assert result.penalty == pytest.approx(
        compute_exact_penalty(problem, exams, result.schedule, eval_p.penalty_decay_base)
    )


def test_aco_respects_stage1_room_pool_capacity_even_when_penalty_favors_packing():
    # Two non-conflicting exams share only R0 (1 room) and have slots [0, DAY].
    # Placing them in the same slot gives 0 penalty, but Stage-1 pool capacity forces separation.
    exams = [
        solvers.Exam("E0", 3, [solvers.ExamSection("S0", ["a"], ["R0"])], [0, DAY]),
        solvers.Exam("E1", 3, [solvers.ExamSection("S1", ["b"], ["R0"])], [0, DAY]),
    ]
    problem = solvers.ProblemData(exams, [solvers.Room("R0", 10), solvers.Room("R1", 50)])
    aco = _make_aco_params(num_iterations=5, num_ants=4)

    result = solvers.construct_slots(problem, aco, solvers.EvaluationParams(), base_seed=42)
    assert result.found
    assert len(set(result.schedule)) == 2
    assert_valid_schedule(problem, exams, result.schedule)


def test_scoring_handles_large_64bit_timestamp_gaps_without_overflow():
    far_past = -(10**12)
    far_future = 10**12
    exams = [
        solvers.Exam("E0", 3, [solvers.ExamSection("S0", ["shared"], ["R0"])], [far_past]),
        solvers.Exam("E1", 3, [solvers.ExamSection("S1", ["shared"], ["R0"])], [far_future]),
    ]
    problem = solvers.ProblemData(exams, [solvers.Room("R0", 10)])
    penalty = solvers.evaluate_schedule(problem, [0, 1], solvers.EvaluationParams())
    assert isfinite(penalty)
    assert penalty == pytest.approx(0.0)


def test_max_penalty_days_hard_cutoff_clamps_long_gaps_to_zero():
    timestamps = [0, DAY, 4 * DAY, 6 * DAY]
    exams = [
        solvers.Exam("E0", 3, [solvers.ExamSection("S0", ["shared"], ["R0"])], timestamps),
        solvers.Exam("E1", 2, [solvers.ExamSection("S1", ["shared"], ["R0"])], timestamps),
    ]
    problem = solvers.ProblemData(exams, [solvers.Room("R0", 10)])
    clamped = solvers.EvaluationParams(penalty_decay_base=2.0, max_penalty_days=4.0)
    unbounded = solvers.EvaluationParams(penalty_decay_base=2.0)

    assert solvers.evaluate_schedule(problem, [0, 1], clamped) == pytest.approx(5.0 * (2.0**-1))
    assert solvers.evaluate_schedule(problem, [0, 2], clamped) == 0.0
    assert solvers.evaluate_schedule(problem, [0, 3], clamped) == 0.0
    assert solvers.evaluate_schedule(problem, [0, 1], unbounded) == pytest.approx(2.5)
    assert solvers.evaluate_schedule(problem, [0, 2], unbounded) == pytest.approx(5.0 * (2.0**-4))


def test_max_penalty_days_six_matches_carter_toronto_weight_ratios():
    timestamps = [slot * DAY for slot in range(7)]
    exams = [
        solvers.Exam("E0", 1, [solvers.ExamSection("S0", ["shared"], ["R0"])], timestamps),
        solvers.Exam("E1", 1, [solvers.ExamSection("S1", ["shared"], ["R0"])], timestamps),
    ]
    problem = solvers.ProblemData(exams, [solvers.Room("R0", 10)])
    toronto_params = solvers.EvaluationParams(penalty_decay_base=2.0, max_penalty_days=6.0)

    expected_carter_weights = {1: 16.0, 2: 8.0, 3: 4.0, 4: 2.0, 5: 1.0, 6: 0.0}
    for slot_gap, expected_weight in expected_carter_weights.items():
        raw_penalty = solvers.evaluate_schedule(problem, [0, slot_gap], toronto_params)
        # With credits=1 (conflict_weight=2), multiplying raw_penalty by 16 recovers 2^(5-gap).
        assert 16.0 * raw_penalty == pytest.approx(expected_weight, rel=1e-12, abs=1e-12)


def test_soft_high_load_penalty_formula_and_incremental_delta_parity():
    # Two 10-seat rooms -> global pool limit is (seats=20, rooms=2).
    # Two non-conflicting 10-student exams placed in the same slot hit 100% rooms and 100% seats;
    # placed in separate slots they sit at 50% (below threshold=0.6 -> zero load penalty).
    rooms = [solvers.Room("R0", 10), solvers.Room("R1", 10)]
    timestamps = [0, DAY, 2 * DAY]
    exams = [
        solvers.Exam(
            "E0",
            3,
            [solvers.ExamSection("S0", [f"a{i}" for i in range(10)], ["R0", "R1"])],
            timestamps,
        ),
        solvers.Exam(
            "E1",
            3,
            [solvers.ExamSection("S1", [f"b{i}" for i in range(10)], ["R0", "R1"])],
            timestamps,
        ),
    ]
    problem = solvers.ProblemData(exams, rooms)
    evaluation_params = solvers.EvaluationParams(
        high_load_penalty_weight=100.0,
        high_load_threshold=0.6,
    )

    # Same slot: room_util = 1.0, seat_util = 1.0 -> normalized excess = 1.0 each -> 100 * (1 + 1).
    assert solvers.evaluate_schedule(problem, [0, 0], evaluation_params) == pytest.approx(200.0)
    # Different slots: room_util = 0.5 <= 0.6, seat_util = 0.5 <= 0.6 -> 0.0.
    assert solvers.evaluate_schedule(problem, [0, 1], evaluation_params) == 0.0

    # Verify DSATUR, ACO, and all trajectory improvers (1-move, swap, Kempe) stay bit-consistent
    # with evaluate_schedule when high_load_penalty_weight > 0.
    larger_rooms = [
        solvers.Room("R0", 20, "C0"),
        solvers.Room("R1", 20, "C0"),
        solvers.Room("R2", 20, "C1"),
    ]
    larger_exams = [
        solvers.Exam(
            f"E{i}",
            3,
            [
                solvers.ExamSection(
                    f"S{i}",
                    [f"st_{i}_{k}" for k in range(10)] + ([f"shared_{i % 3}"]),
                    ["R0", "R1"] if i % 2 == 0 else ["R0", "R1", "R2"],
                )
            ],
            [0, DAY, 2 * DAY, 3 * DAY],
        )
        for i in range(6)
    ]
    larger_problem = solvers.ProblemData(larger_exams, larger_rooms)
    weighted_evaluation_params = solvers.EvaluationParams(
        high_load_penalty_weight=50.0,
        high_load_threshold=0.5,
    )

    dsatur_result = solvers.construct_slots(
        larger_problem, solvers.DsaturConstruction(), weighted_evaluation_params, base_seed=42
    )
    assert dsatur_result.found
    assert dsatur_result.penalty == pytest.approx(
        solvers.evaluate_schedule(
            larger_problem, dsatur_result.schedule, weighted_evaluation_params
        )
    )

    aco_result = solvers.construct_slots(
        larger_problem,
        _make_aco_params(num_iterations=3, num_ants=6, max_retries=2),
        weighted_evaluation_params,
        base_seed=42,
    )
    assert aco_result.found
    assert aco_result.penalty == pytest.approx(
        solvers.evaluate_schedule(larger_problem, aco_result.schedule, weighted_evaluation_params)
    )

    for improver in (
        solvers.LocalSearch(
            weight_1_move=0.4, weight_kempe=0.3, weight_2_swap=0.3, max_improvements=10, patience=30
        ),
        solvers.TabuSearch(
            num_iterations=25, weight_1_move=0.4, weight_kempe=0.3, weight_2_swap=0.3
        ),
        solvers.SimulatedAnnealing(
            num_iterations=50, weight_1_move=0.4, weight_kempe=0.3, weight_2_swap=0.3
        ),
    ):
        improved = solvers.improve_slots(
            larger_problem,
            dsatur_result.schedule,
            improver,
            weighted_evaluation_params,
            base_seed=42,
        )
        assert improved.found
        assert improved.penalty == pytest.approx(
            solvers.evaluate_schedule(larger_problem, improved.schedule, weighted_evaluation_params)
        )

    # Verify each move operator (1-move, swap, multi-exam Kempe) independently accepts a
    # high-load-reducing move when proximity penalty is flat (LocalSearch only accepts delta < 0).
    one_move_improved = solvers.improve_slots(
        problem,
        [0, 0],
        solvers.LocalSearch(
            weight_1_move=1.0, weight_kempe=0.0, weight_2_swap=0.0, max_improvements=5, patience=20
        ),
        evaluation_params,
        base_seed=42,
    )
    assert one_move_improved.found
    assert one_move_improved.penalty == pytest.approx(0.0)

    two_pool_rooms = [
        solvers.Room("R0a", 10),
        solvers.Room("R0b", 10),
        solvers.Room("R1a", 10),
        solvers.Room("R1b", 10),
    ]
    two_slots = [0, DAY]
    swap_exams = [
        solvers.Exam(
            "E0",
            3,
            [solvers.ExamSection("S0", [f"a0_{k}" for k in range(10)], ["R0a", "R0b"])],
            two_slots,
        ),
        solvers.Exam(
            "E1",
            3,
            [solvers.ExamSection("S1", [f"a1_{k}" for k in range(10)], ["R0a", "R0b"])],
            two_slots,
        ),
        solvers.Exam(
            "E2",
            3,
            [solvers.ExamSection("S2", [f"b0_{k}" for k in range(10)], ["R1a", "R1b"])],
            two_slots,
        ),
        solvers.Exam(
            "E3",
            3,
            [solvers.ExamSection("S3", [f"b1_{k}" for k in range(10)], ["R1a", "R1b"])],
            two_slots,
        ),
    ]
    swap_problem = solvers.ProblemData(swap_exams, two_pool_rooms)
    assert solvers.evaluate_schedule(swap_problem, [0, 0, 1, 1], evaluation_params) == (
        pytest.approx(400.0)
    )
    swap_improved = solvers.improve_slots(
        swap_problem,
        [0, 0, 1, 1],
        solvers.LocalSearch(
            weight_1_move=0.0, weight_kempe=0.0, weight_2_swap=1.0, max_improvements=5, patience=40
        ),
        evaluation_params,
        base_seed=42,
    )
    assert swap_improved.found
    assert swap_improved.penalty == pytest.approx(0.0)

    # Every exam in slot 0 conflicts with one exam in slot 1, forcing a 2-exam Kempe chain with
    # zero proximity delta and a -400.0 high-load delta.
    kempe_exams = [
        solvers.Exam(
            "E0",
            3,
            [
                solvers.ExamSection(
                    "S0", ["shared_02"] + [f"k0_{k}" for k in range(9)], ["R0a", "R0b"]
                )
            ],
            two_slots,
        ),
        solvers.Exam(
            "E1",
            3,
            [
                solvers.ExamSection(
                    "S1", ["shared_13"] + [f"k1_{k}" for k in range(9)], ["R0a", "R0b"]
                )
            ],
            two_slots,
        ),
        solvers.Exam(
            "E2",
            3,
            [
                solvers.ExamSection(
                    "S2", ["shared_02"] + [f"k2_{k}" for k in range(9)], ["R1a", "R1b"]
                )
            ],
            two_slots,
        ),
        solvers.Exam(
            "E3",
            3,
            [
                solvers.ExamSection(
                    "S3", ["shared_13"] + [f"k3_{k}" for k in range(9)], ["R1a", "R1b"]
                )
            ],
            two_slots,
        ),
    ]
    kempe_problem = solvers.ProblemData(kempe_exams, two_pool_rooms)
    kempe_initial_penalty = solvers.evaluate_schedule(
        kempe_problem, [0, 0, 1, 1], evaluation_params
    )
    assert kempe_initial_penalty == pytest.approx(406.0)
    kempe_improved = solvers.improve_slots(
        kempe_problem,
        [0, 0, 1, 1],
        solvers.LocalSearch(
            weight_1_move=0.0, weight_kempe=1.0, weight_2_swap=0.0, max_improvements=5, patience=40
        ),
        evaluation_params,
        base_seed=42,
    )
    assert kempe_improved.found
    assert kempe_improved.penalty == pytest.approx(6.0)


@pytest.mark.parametrize(("alpha", "beta", "rho"), [(0.0, 2.0, 0.0), (2.0, 0.0, 1.0)])
def test_aco_and_local_search_handle_param_extremes(alpha, beta, rho):
    rooms = [solvers.Room("R0", 10), solvers.Room("R1", 10), solvers.Room("R2", 10)]
    codes = [r.code for r in rooms]
    exams = [
        solvers.Exam(
            "E0",
            3,
            [solvers.ExamSection("S0", ["s01", "s02"], codes)],
            [0, DAY, 3 * DAY],
        ),
        solvers.Exam("E1", 3, [solvers.ExamSection("S1", ["s01"], codes)], [0, DAY, 3 * DAY]),
        solvers.Exam("E2", 3, [solvers.ExamSection("S2", ["s02"], codes)], [0, DAY, 3 * DAY]),
    ]
    problem = solvers.ProblemData(exams, rooms)
    eval_p = solvers.EvaluationParams()
    aco_p = _make_aco_params(
        num_iterations=3, num_ants=8, max_retries=1, alpha=alpha, beta=beta, rho=rho
    )

    first = solvers.construct_slots(problem, aco_p, eval_p, base_seed=42)
    assert first.found
    assert_valid_schedule(problem, exams, first.schedule)

    ls_first = solvers.improve_slots(
        problem, first.schedule, solvers.LocalSearch(), eval_p, base_seed=42
    )
    ls_second = solvers.improve_slots(
        problem, first.schedule, solvers.LocalSearch(), eval_p, base_seed=42
    )
    assert ls_first.schedule == ls_second.schedule
    assert ls_first.penalty == ls_second.penalty
    assert ls_first.penalty <= first.penalty + 1e-12
    assert_valid_schedule(problem, exams, ls_first.schedule)


# --- Local Search ---


def test_local_search_1_move_improves_schedule_and_matches_exact_penalty():
    exams = [
        solvers.Exam("E0", 3, [solvers.ExamSection("S0", ["shared"], ["R0"])], [0]),
        solvers.Exam("E1", 4, [solvers.ExamSection("S1", ["shared"], ["R0"])], [DAY, 10 * DAY]),
    ]
    problem = solvers.ProblemData(exams, [solvers.Room("R0", 10)])
    ls = solvers.LocalSearch()
    ls.set_move_weights(1.0, 0.0, 0.0)
    ls.max_improvements = 10
    ls.patience = 100
    eval_p = solvers.EvaluationParams()

    improved = solvers.improve_slots(problem, [0, 1], ls, eval_p, base_seed=42)
    assert improved.found
    assert improved.schedule == [0, 2]
    assert_valid_schedule(problem, exams, improved.schedule)
    assert improved.penalty == pytest.approx(
        compute_exact_penalty(problem, exams, improved.schedule, eval_p.penalty_decay_base)
    )


def test_local_search_2_swap_improves_conflicting_exams():
    rooms = [solvers.Room("R0", 10), solvers.Room("R1", 10)]
    codes = ["R0", "R1"]
    exams = [
        solvers.Exam("E0", 10, [solvers.ExamSection("S0", ["s01", "s02"], codes)], [0, 9 * DAY]),
        solvers.Exam("E1", 10, [solvers.ExamSection("S1", ["s01"], codes)], [10 * DAY]),
        solvers.Exam("E2", 1, [solvers.ExamSection("S2", ["s02"], codes)], [0, 9 * DAY]),
    ]
    problem = solvers.ProblemData(exams, rooms)
    ls = solvers.LocalSearch()
    ls.set_move_weights(0.0, 1.0, 0.0)
    ls.max_improvements = 10
    ls.patience = 200
    eval_p = solvers.EvaluationParams()

    initial_penalty = compute_exact_penalty(problem, exams, [1, 2, 0], eval_p.penalty_decay_base)
    improved = solvers.improve_slots(problem, [1, 2, 0], ls, eval_p, base_seed=42)

    assert improved.found
    assert improved.schedule == [0, 2, 1]
    assert improved.penalty < initial_penalty
    assert_valid_schedule(problem, exams, improved.schedule)
    assert improved.penalty == pytest.approx(
        compute_exact_penalty(problem, exams, improved.schedule, eval_p.penalty_decay_base)
    )


def test_local_search_2_swap_improves_non_conflicting_exams():
    rooms = [solvers.Room("R0", 10), solvers.Room("R1", 10)]
    codes = ["R0", "R1"]
    exams = [
        solvers.Exam("E0", 1, [solvers.ExamSection("S0", ["s1", "s2"], codes)], [0]),
        solvers.Exam("E1", 10, [solvers.ExamSection("S1", ["s1"], codes)], [DAY, 10 * DAY]),
        solvers.Exam("E2", 1, [solvers.ExamSection("S2", ["s2"], codes)], [DAY, 10 * DAY]),
    ]
    problem = solvers.ProblemData(exams, rooms)
    ls = solvers.LocalSearch()
    ls.set_move_weights(0.0, 1.0, 0.0)
    ls.max_improvements = 10
    ls.patience = 200
    eval_p = solvers.EvaluationParams()

    improved = solvers.improve_slots(problem, [0, 1, 2], ls, eval_p, base_seed=42)
    assert improved.found
    assert improved.schedule == [0, 2, 1]
    assert_valid_schedule(problem, exams, improved.schedule)
    assert improved.penalty == pytest.approx(
        compute_exact_penalty(problem, exams, improved.schedule, eval_p.penalty_decay_base)
    )


def test_local_search_respects_stage1_capacity_in_moves_and_swaps():
    # Move test: E0 (slot 0, 3 students) conflicts with E_anchor (slot 1), so moving E0 to slot 2
    # would reduce penalty, except slot 2 already holds E_cap (3 students) and R0 has 4 seats.
    rooms = [solvers.Room("R0", 4)]
    exams_move = [
        solvers.Exam("E_ANCHOR", 4, [solvers.ExamSection("SA", ["s_anc"], ["R0"])], [0]),
        solvers.Exam(
            "E0",
            4,
            [solvers.ExamSection("S0", ["s_anc", "x1", "x2"], ["R0"])],
            [DAY, 10 * DAY],
        ),
        solvers.Exam(
            "E_CAP",
            1,
            [solvers.ExamSection("SC", ["c1", "c2", "c3"], ["R0"])],
            [10 * DAY],
        ),
    ]
    p_move = solvers.ProblemData(exams_move, rooms)
    ls_move = solvers.LocalSearch()
    ls_move.set_move_weights(1.0, 0.0, 0.0)
    ls_move.max_improvements = 20
    ls_move.patience = 100
    res_move = solvers.improve_slots(
        p_move, [0, 1, 2], ls_move, solvers.EvaluationParams(), base_seed=42
    )
    assert res_move.schedule == [0, 1, 2]

    # Swap test: E0 (slot 0, 2 students, pool {R0}) and E1 (slot 1, 2 students, pool {R1})
    # would improve penalty by swapping, except E2 (slot 1, 2 students, pool {R0}) already fills R0!
    rooms_swap = [solvers.Room("R0", 3), solvers.Room("R1", 3)]
    exams_swap = [
        solvers.Exam(
            "E_ANCHOR",
            5,
            [solvers.ExamSection("SA", ["s0", "s1"], ["R0", "R1"])],
            [10 * DAY],
        ),
        solvers.Exam("E0", 5, [solvers.ExamSection("S0", ["s0", "x0"], ["R0"])], [0, 9 * DAY]),
        solvers.Exam("E1", 1, [solvers.ExamSection("S1", ["s1", "x1"], ["R1"])], [0, 9 * DAY]),
        solvers.Exam("E2", 1, [solvers.ExamSection("S2", ["c0", "c1"], ["R0"])], [9 * DAY]),
    ]
    p_swap = solvers.ProblemData(exams_swap, rooms_swap)
    ls_swap = solvers.LocalSearch()
    ls_swap.set_move_weights(0.0, 1.0, 0.0)
    ls_swap.max_improvements = 20
    ls_swap.patience = 200
    res_swap = solvers.improve_slots(
        p_swap, [2, 0, 1, 1], ls_swap, solvers.EvaluationParams(), base_seed=42
    )
    assert res_swap.schedule == [2, 0, 1, 1]
    assert_valid_schedule(p_swap, exams_swap, res_swap.schedule)


@pytest.mark.parametrize("move_weights", [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0)])
def test_local_search_rejects_flat_zero_delta_moves(move_weights):
    exams = [
        solvers.Exam("E0", 3, [solvers.ExamSection("S0", ["a"], ["R0", "R1"])], [0, DAY]),
        solvers.Exam("E1", 3, [solvers.ExamSection("S1", ["b"], ["R0", "R1"])], [0, DAY]),
    ]
    problem = solvers.ProblemData(exams, [solvers.Room("R0", 10), solvers.Room("R1", 10)])
    ls = solvers.LocalSearch()
    ls.set_move_weights(*move_weights)
    ls.max_improvements = 20
    ls.patience = 50
    eval_p = solvers.EvaluationParams()

    improved = solvers.improve_slots(problem, [0, 1], ls, eval_p, base_seed=123)
    assert improved.schedule == [0, 1]
    assert improved.penalty == 0.0


def test_local_search_maintains_exact_penalty_and_determinism_on_large_problem(
    large_problem_data,
):
    exams, _, rooms, hp = large_problem_data
    hp.aco.num_ants = 20
    hp.aco.num_iterations = 2
    hp.ls.set_move_weights(0.5, 0.5, 0.0)
    hp.ls.max_improvements = 200
    hp.ls.patience = 500

    problem = solvers.ProblemData(exams, rooms)
    initial = solvers.construct_slots(problem, hp.aco, hp.eval, base_seed=77)
    assert initial.found

    improved = solvers.improve_slots(problem, initial.schedule, hp.ls, hp.eval, base_seed=88)
    assert improved.found
    assert improved.penalty <= initial.penalty + 1e-12
    assert len(improved.history) >= 1
    assert improved.history[0].penalty == pytest.approx(initial.penalty)
    assert improved.history[-1].penalty == pytest.approx(improved.penalty)
    assert_valid_schedule(problem, exams, improved.schedule)
    assert improved.penalty == pytest.approx(
        compute_exact_penalty(problem, exams, improved.schedule, hp.eval.penalty_decay_base)
    )

    repeated = solvers.improve_slots(problem, initial.schedule, hp.ls, hp.eval, base_seed=88)
    assert repeated.schedule == improved.schedule
    assert repeated.penalty == improved.penalty
    assert repeated.iterations == improved.iterations


def test_local_search_2_swap_rejects_swaps_violating_third_party_conflicts_or_feasibility():
    rooms = [solvers.Room("R0", 10), solvers.Room("R1", 10)]
    codes = ["R0", "R1"]
    exams_conflict = [
        solvers.Exam("E0", 10, [solvers.ExamSection("S0", ["s02", "s03"], codes)], [0, 9 * DAY]),
        solvers.Exam("E1", 1, [solvers.ExamSection("S1", ["s1_only"], codes)], [0, 9 * DAY]),
        solvers.Exam("E2", 1, [solvers.ExamSection("S2", ["s02"], codes)], [9 * DAY]),
        solvers.Exam("E3", 10, [solvers.ExamSection("S3", ["s03"], codes)], [DAY]),
    ]
    problem_conflict = solvers.ProblemData(exams_conflict, rooms)
    ls = solvers.LocalSearch()
    ls.set_move_weights(0.0, 1.0, 0.0)
    ls.max_improvements = 10
    ls.patience = 200
    eval_p = solvers.EvaluationParams()

    res_conflict = solvers.improve_slots(problem_conflict, [0, 2, 2, 1], ls, eval_p, base_seed=42)
    assert res_conflict.schedule == [0, 2, 2, 1]
    assert_valid_schedule(problem_conflict, exams_conflict, res_conflict.schedule)

    exams_infeasible = [
        solvers.Exam("E0", 10, [solvers.ExamSection("S0", ["s03"], codes)], [0, 9 * DAY]),
        solvers.Exam("E1", 1, [solvers.ExamSection("S1", ["s1_only"], codes)], [9 * DAY]),
        solvers.Exam("E3", 10, [solvers.ExamSection("S3", ["s03"], codes)], [DAY]),
    ]
    problem_infeasible = solvers.ProblemData(exams_infeasible, rooms)
    res_infeasible = solvers.improve_slots(problem_infeasible, [0, 2, 1], ls, eval_p, base_seed=42)
    assert res_infeasible.schedule == [0, 2, 1]
    assert_valid_schedule(problem_infeasible, exams_infeasible, res_infeasible.schedule)


def test_local_search_respects_budget_limits_and_single_exam_swap_edge_case():
    rooms = [solvers.Room("R0", 10), solvers.Room("R1", 10)]
    codes = ["R0", "R1"]
    exams = [
        solvers.Exam("E0", 3, [solvers.ExamSection("S0", ["a"], codes)], [0]),
        solvers.Exam("E1", 3, [solvers.ExamSection("S1", ["a"], codes)], [DAY, 10 * DAY]),
        solvers.Exam("E2", 3, [solvers.ExamSection("S2", ["b"], codes)], [0]),
        solvers.Exam("E3", 3, [solvers.ExamSection("S3", ["b"], codes)], [DAY, 10 * DAY]),
    ]
    problem = solvers.ProblemData(exams, rooms)
    eval_p = solvers.EvaluationParams()

    ls_zero = solvers.LocalSearch()
    ls_zero.max_improvements = 0
    res_zero = solvers.improve_slots(problem, [0, 1, 0, 1], ls_zero, eval_p, base_seed=1)
    assert res_zero.schedule == [0, 1, 0, 1]
    assert res_zero.penalty == pytest.approx(
        compute_exact_penalty(problem, exams, [0, 1, 0, 1], eval_p.penalty_decay_base)
    )

    ls_one = solvers.LocalSearch()
    ls_one.set_move_weights(1.0, 0.0, 0.0)
    ls_one.max_improvements = 1
    ls_one.patience = 200
    res_one = solvers.improve_slots(problem, [0, 1, 0, 1], ls_one, eval_p, base_seed=1)
    changed = sum(a != b for a, b in zip([0, 1, 0, 1], res_one.schedule))
    assert changed == 1
    assert res_one.penalty == pytest.approx(
        compute_exact_penalty(problem, exams, res_one.schedule, eval_p.penalty_decay_base)
    )

    single = solvers.ProblemData(
        [solvers.Exam("ONLY", 3, [solvers.ExamSection("S0", ["x"], ["R0"])], [0, DAY])],
        [solvers.Room("R0", 10)],
    )
    ls_swap = solvers.LocalSearch()
    ls_swap.set_move_weights(0.0, 1.0, 0.0)
    ls_swap.patience = 10
    res_single = solvers.improve_slots(single, [0], ls_swap, eval_p, base_seed=1)
    assert res_single.schedule == [0]
    assert res_single.penalty == 0.0


def test_local_search_respects_time_budget_and_callback_cancellation(
    large_problem_data,
):
    exams, _, rooms, hp = large_problem_data
    problem = solvers.ProblemData(exams, rooms)
    hp.aco.num_ants = 10
    hp.aco.num_iterations = 2
    initial = solvers.construct_slots(problem, hp.aco, hp.eval, base_seed=17)
    assert initial.found

    ls_long = solvers.LocalSearch()
    ls_long.max_improvements = 100_000
    ls_long.patience = 100_000

    timed = solvers.improve_slots(
        problem,
        initial.schedule,
        ls_long,
        hp.eval,
        budget=solvers.SearchBudget(time_limit=1e-4),
        base_seed=17,
    )
    assert timed.stopped_early
    assert_valid_schedule(problem, exams, timed.schedule)

    seen = []

    def stop_immediately(iteration, elapsed, penalty):
        seen.append((iteration, elapsed, penalty))
        return False

    cancelled = solvers.improve_slots(
        problem,
        initial.schedule,
        ls_long,
        hp.eval,
        base_seed=17,
        callback=stop_immediately,
    )
    assert cancelled.stopped_early
    assert len(seen) == 1
    assert_valid_schedule(problem, exams, cancelled.schedule)


def test_multi_section_shared_students_accumulate_exact_conflict_penalty():
    rooms = [solvers.Room("R0", 10), solvers.Room("R1", 10)]
    codes = ["R0", "R1"]
    e0 = solvers.Exam(
        "E0",
        2,
        [
            solvers.ExamSection("E0_S1", ["s1", "s2", "only0"], codes),
            solvers.ExamSection("E0_S2", ["s3", "s4", "s5"], codes),
        ],
        [0],
    )
    e1 = solvers.Exam(
        "E1",
        4,
        [
            solvers.ExamSection("E1_S1", ["s1", "s3"], codes),
            solvers.ExamSection("E1_S2", ["s2", "s4", "s5", "only1"], codes),
        ],
        [DAY],
    )
    problem = solvers.ProblemData([e0, e1], rooms)
    eval_p = solvers.EvaluationParams()

    aco_p = _make_aco_params(num_iterations=1, num_ants=2)
    aco_res = solvers.construct_slots(problem, aco_p, eval_p, base_seed=1)
    assert aco_res.schedule == [0, 1]
    assert aco_res.penalty == pytest.approx(15.0)

    assert solvers.evaluate_schedule(problem, [0, 1], eval_p) == pytest.approx(15.0)


def test_penalty_decay_base_steers_local_search_direction():
    exams = [
        solvers.Exam("E_LEFT", 2, [solvers.ExamSection("SL", ["u0"], ["R0"])], [0]),
        solvers.Exam(
            "E_MID",
            2,
            [solvers.ExamSection("SM", ["u0", "u1", "u2", "u3"], ["R0"])],
            [DAY, 2 * DAY],
        ),
        solvers.Exam(
            "E_RIGHT",
            2,
            [solvers.ExamSection("SR", ["u1", "u2", "u3"], ["R0"])],
            [4 * DAY],
        ),
    ]
    problem = solvers.ProblemData(exams, [solvers.Room("R0", 10)])
    ls = solvers.LocalSearch()
    ls.set_move_weights(1.0, 0.0, 0.0)
    ls.max_improvements = 10
    ls.patience = 100

    slow_decay = solvers.EvaluationParams()
    slow_decay.penalty_decay_base = 1.5
    res_slow = solvers.improve_slots(problem, [0, 2, 3], ls, slow_decay, base_seed=42)
    assert res_slow.schedule == [0, 1, 3]
    assert res_slow.penalty == pytest.approx(56.0 / 9.0)

    fast_decay = solvers.EvaluationParams()
    fast_decay.penalty_decay_base = 4.0
    res_fast = solvers.improve_slots(problem, [0, 1, 3], ls, fast_decay, base_seed=42)
    assert res_fast.schedule == [0, 2, 3]
    assert res_fast.penalty == pytest.approx(1.0)


def test_zero_conflict_exams_with_disjoint_windows_score_zero_penalty():
    exams = [
        solvers.Exam("E0", 3, [solvers.ExamSection("S0", ["a"], ["R0"])], [-2 * DAY]),
        solvers.Exam("E1", 2, [solvers.ExamSection("S1", ["b"], ["R0"])], [0]),
        solvers.Exam("E2", 4, [solvers.ExamSection("S2", ["c"], ["R0"])], [DAY, 2 * DAY]),
        solvers.Exam("E3", 1, [solvers.ExamSection("S3", ["d"], ["R0"])], [5 * DAY]),
    ]
    problem = solvers.ProblemData(exams, [solvers.Room("R0", 10)])
    eval_p = solvers.EvaluationParams()
    aco_p = _make_aco_params(num_iterations=2, num_ants=4)

    aco_res = solvers.construct_slots(problem, aco_p, eval_p, base_seed=7)
    assert aco_res.found
    assert aco_res.penalty == 0.0
    assert_valid_schedule(problem, exams, aco_res.schedule)

    ls_res = solvers.improve_slots(
        problem, aco_res.schedule, solvers.LocalSearch(), eval_p, base_seed=7
    )
    assert ls_res.found
    assert ls_res.penalty == 0.0
    assert_valid_schedule(problem, exams, ls_res.schedule)


def test_local_search_patience_zero_performs_no_improvements():
    exams = [
        solvers.Exam("E0", 3, [solvers.ExamSection("S0", ["shared"], ["R0"])], [0]),
        solvers.Exam("E1", 3, [solvers.ExamSection("S1", ["shared"], ["R0"])], [DAY, 10 * DAY]),
    ]
    problem = solvers.ProblemData(exams, [solvers.Room("R0", 10)])
    ls = solvers.LocalSearch()
    ls.set_move_weights(1.0, 0.0, 0.0)
    ls.max_improvements = 10
    ls.patience = 0
    eval_p = solvers.EvaluationParams()

    res = solvers.improve_slots(problem, [0, 1], ls, eval_p, base_seed=42)
    assert res.schedule == [0, 1]
    assert res.penalty == pytest.approx(3.0)


# --- Tabu Search (improve_slots_tabu) behavioral seam ---


def test_improve_slots_tabu_rejects_invalid_schedule():
    exams = [
        solvers.Exam("E0", 2, [solvers.ExamSection("S0", ["shared"], ["R0"])], [0, DAY]),
        solvers.Exam("E1", 2, [solvers.ExamSection("S1", ["shared"], ["R0"])], [0, DAY]),
    ]
    problem = solvers.ProblemData(exams, [solvers.Room("R0", 10)])
    tabu_params = solvers.TabuSearch(num_iterations=2)
    evaluation_params = solvers.EvaluationParams()

    for bad_schedule, match in (
        ([], "Schedule length"),
        ([0], "Schedule length"),
        ([0, 0], "conflict"),
        ([0, 2], "out-of-range slot"),
    ):
        with pytest.raises(ValueError, match=match):
            solvers.improve_slots(problem, bad_schedule, tabu_params, evaluation_params)


def test_improve_slots_tabu_zero_iterations_returns_initial_schedule():
    exam = solvers.Exam("E0", 3, [solvers.ExamSection("S0", ["a"], ["R0"])], [0])
    problem = solvers.ProblemData([exam], [solvers.Room("R0", 10)])

    result = solvers.improve_slots(
        problem, [0], solvers.TabuSearch(num_iterations=0), solvers.EvaluationParams()
    )

    assert result.found
    assert result.iterations == 0
    assert result.schedule == [0]
    assert len(result.history) == 1


def test_improve_slots_tabu_improves_suboptimal_schedule(large_problem_data):
    exams, _, rooms, helper_params = large_problem_data
    problem = solvers.ProblemData(exams, rooms)
    construction = solvers.construct_slots(
        problem, solvers.DsaturConstruction(), helper_params.eval, base_seed=11
    )
    assert construction.found

    tabu_params = solvers.TabuSearch(num_iterations=40, candidate_list_size=32)
    improved = solvers.improve_slots(
        problem, construction.schedule, tabu_params, helper_params.eval, base_seed=11
    )
    assert improved.found
    assert improved.iterations == 40
    assert improved.penalty < construction.penalty
    assert_valid_schedule(problem, exams, improved.schedule)
    expected = compute_exact_penalty(
        problem, exams, improved.schedule, helper_params.eval.penalty_decay_base
    )
    assert improved.penalty == pytest.approx(expected)


def test_improve_slots_tabu_escapes_strict_local_minimum():
    rooms = [solvers.Room("R0", 30)]
    shared_01 = [f"s{index:02d}" for index in range(10)]
    exams = [
        solvers.Exam("E0", 1, [solvers.ExamSection("S0", [*shared_01, "s10"], ["R0"])], [0]),
        solvers.Exam(
            "E1",
            1,
            [solvers.ExamSection("S1", [*shared_01, "s11"], ["R0"])],
            [DAY, 10 * DAY],
        ),
        solvers.Exam(
            "E2",
            1,
            [solvers.ExamSection("S2", ["s10", "s11"], ["R0"])],
            [2 * DAY, 10 * DAY],
        ),
    ]
    problem = solvers.ProblemData(exams, rooms)
    evaluation_params = solvers.EvaluationParams()
    initial_schedule = [0, 1, 3]

    greedy_params = solvers.LocalSearch(
        weight_1_move=1.0, weight_kempe=0.0, weight_2_swap=0.0, max_improvements=20, patience=100
    )
    greedy_result = solvers.improve_slots(
        problem, initial_schedule, greedy_params, evaluation_params, base_seed=42
    )
    assert greedy_result.schedule == initial_schedule

    tabu_params = solvers.TabuSearch(
        num_iterations=5,
        min_tenure=2,
        max_tenure=2,
        candidate_list_size=32,
        weight_1_move=1.0,
        weight_kempe=0.0,
        weight_2_swap=0.0,
    )
    tabu_result = solvers.improve_slots(
        problem, initial_schedule, tabu_params, evaluation_params, base_seed=42
    )
    assert tabu_result.found
    assert tabu_result.schedule == [0, 3, 2]
    assert tabu_result.penalty < greedy_result.penalty
    expected = compute_exact_penalty(
        problem, exams, [0, 3, 2], evaluation_params.penalty_decay_base
    )
    assert tabu_result.penalty == pytest.approx(expected)


def test_improve_slots_tabu_overrides_tabu_via_aspiration_criterion():
    rooms = [solvers.Room("R0", 120)]
    shared_01 = [f"s{index:03d}" for index in range(100)]
    exams = [
        solvers.Exam(
            "E0",
            1,
            [solvers.ExamSection("S0", [*shared_01, "x02"], ["R0"])],
            [0, 2 * DAY],
        ),
        solvers.Exam(
            "E1",
            1,
            [solvers.ExamSection("S1", [*shared_01, "x12"], ["R0"])],
            [DAY, 10 * DAY],
        ),
        solvers.Exam(
            "E2",
            1,
            [solvers.ExamSection("S2", ["x02", "x12"], ["R0"])],
            [0, DAY, 10 * DAY],
        ),
    ]
    problem = solvers.ProblemData(exams, rooms)
    evaluation_params = solvers.EvaluationParams()

    tabu_params = solvers.TabuSearch(
        num_iterations=5,
        min_tenure=20,
        max_tenure=20,
        candidate_list_size=32,
        weight_1_move=1.0,
        weight_kempe=0.0,
        weight_2_swap=0.0,
    )
    result = solvers.improve_slots(problem, [0, 1, 3], tabu_params, evaluation_params, base_seed=42)
    assert result.found
    assert result.schedule == [0, 3, 1]
    expected = compute_exact_penalty(
        problem, exams, [0, 3, 1], evaluation_params.penalty_decay_base
    )
    assert result.penalty == pytest.approx(expected)


def test_improve_slots_tabu_two_swap_and_kempe_neighborhoods():
    rooms = [solvers.Room("R0", 10)]
    e0_students = [f"a{index}" for index in range(6)]
    e1_students = [f"b{index}" for index in range(6)]
    exams_swap = [
        solvers.Exam("E0", 2, [solvers.ExamSection("S0", e0_students, ["R0"])], [0, DAY]),
        solvers.Exam("E1", 2, [solvers.ExamSection("S1", e1_students, ["R0"])], [0, DAY]),
        solvers.Exam("E2", 2, [solvers.ExamSection("S2", e0_students[:2], ["R0"])], [5 * DAY]),
    ]
    problem_swap = solvers.ProblemData(exams_swap, rooms)
    evaluation_params = solvers.EvaluationParams()

    swap_only = solvers.TabuSearch(
        num_iterations=10,
        min_tenure=2,
        max_tenure=3,
        candidate_list_size=16,
        weight_1_move=0.0,
        weight_kempe=0.0,
        weight_2_swap=1.0,
    )
    swap_result = solvers.improve_slots(
        problem_swap, [1, 0, 2], swap_only, evaluation_params, base_seed=7
    )
    assert swap_result.found
    assert swap_result.schedule == [0, 1, 2]
    assert_valid_schedule(problem_swap, exams_swap, swap_result.schedule)

    # Kempe-chain test: E0 and E1 share a student, blocking 1-moves when their slots swap.
    exams_kempe = [
        solvers.Exam(
            "E0",
            2,
            [solvers.ExamSection("S0", ["bridge", "c0", "c1"], ["R0"])],
            [0, DAY],
        ),
        solvers.Exam("E1", 2, [solvers.ExamSection("S1", ["bridge"], ["R0"])], [0, DAY]),
        solvers.Exam("E2", 2, [solvers.ExamSection("S2", ["c0", "c1"], ["R0"])], [5 * DAY]),
    ]
    problem_kempe = solvers.ProblemData(exams_kempe, [solvers.Room("R0", 20)])
    kempe_only = solvers.TabuSearch(
        num_iterations=10,
        min_tenure=2,
        max_tenure=3,
        candidate_list_size=16,
        weight_1_move=0.0,
        weight_kempe=1.0,
        weight_2_swap=0.0,
    )
    kempe_result = solvers.improve_slots(
        problem_kempe, [1, 0, 2], kempe_only, evaluation_params, base_seed=7
    )
    assert kempe_result.found
    assert kempe_result.schedule == [0, 1, 2]
    assert_valid_schedule(problem_kempe, exams_kempe, kempe_result.schedule)


def test_random_1_move_and_kempe_sampling_exclude_current_slot():
    # 1-move: E0(0) and E1(1) conflict, with feasible [0, DAY, 10*DAY]. Each exam has two
    # conflict-free slots (current slot and slot 2); excluding current guarantees improvement
    # in 1 step even with patience=1.
    move_exams = [
        solvers.Exam("E0", 3, [solvers.ExamSection("S0", ["shared"], ["R0"])], [0, DAY, 10 * DAY]),
        solvers.Exam("E1", 3, [solvers.ExamSection("S1", ["shared"], ["R0"])], [0, DAY, 10 * DAY]),
    ]
    move_problem = solvers.ProblemData(move_exams, [solvers.Room("R0", 10)])
    evaluation_params = solvers.EvaluationParams()
    ls_params = solvers.LocalSearch(
        weight_1_move=1.0, weight_kempe=0.0, weight_2_swap=0.0, max_improvements=1, patience=1
    )

    for seed in range(20):
        result = solvers.improve_slots(
            move_problem, [0, 1], ls_params, evaluation_params, base_seed=seed
        )
        assert result.found
        assert result.iterations == 1
        assert result.schedule in ([2, 1], [0, 2])
        assert not result.stopped_early

    # Kempe-chain: E0(DAY) and E1(0) share "bridge" with feasible [0, DAY], while E2(-DAY) shares
    # "x12" with E1 and has feasible [-DAY, 10*DAY]. Every exam has 2 feasible slots, and every
    # non-current draw produces a strictly improving Kempe move on iteration 1 even with patience=1.
    kempe_rooms = [solvers.Room("R0", 10), solvers.Room("R1", 10)]
    kempe_exams = [
        solvers.Exam("E0", 3, [solvers.ExamSection("S0", ["bridge"], ["R0", "R1"])], [0, DAY]),
        solvers.Exam(
            "E1",
            3,
            [solvers.ExamSection("S1", ["bridge", "x12"], ["R0", "R1"])],
            [0, DAY],
        ),
        solvers.Exam(
            "E2",
            3,
            [solvers.ExamSection("S2", ["x12"], ["R0", "R1"])],
            [-DAY, 10 * DAY],
        ),
    ]
    kempe_problem = solvers.ProblemData(kempe_exams, kempe_rooms)
    kempe_params = solvers.LocalSearch(
        weight_1_move=0.0, weight_kempe=1.0, weight_2_swap=0.0, max_improvements=1, patience=1
    )

    for seed in range(20):
        result = solvers.improve_slots(
            kempe_problem, [2, 1, 0], kempe_params, evaluation_params, base_seed=seed
        )
        assert result.found
        assert result.iterations == 1
        assert result.schedule in ([1, 2, 0], [2, 1, 3])
        assert not result.stopped_early


def test_improve_slots_tabu_kempe_only_maintains_exact_penalty_and_determinism_on_large_problem(
    large_problem_data,
):
    exams, _, rooms, helper_params = large_problem_data
    problem = solvers.ProblemData(exams, rooms)
    construction = solvers.construct_slots(
        problem, solvers.DsaturConstruction(), helper_params.eval, base_seed=23
    )
    assert construction.found

    tabu_params = solvers.TabuSearch(
        num_iterations=25,
        candidate_list_size=32,
        weight_1_move=0.0,
        weight_kempe=1.0,
        weight_2_swap=0.0,
    )
    first = solvers.improve_slots(
        problem, construction.schedule, tabu_params, helper_params.eval, base_seed=91
    )
    second = solvers.improve_slots(
        problem, construction.schedule, tabu_params, helper_params.eval, base_seed=91
    )

    assert first.found
    assert first.iterations == 25
    assert first.schedule == second.schedule
    assert first.penalty == second.penalty
    assert_valid_schedule(problem, exams, first.schedule)
    expected_penalty = compute_exact_penalty(
        problem, exams, first.schedule, helper_params.eval.penalty_decay_base
    )
    assert first.penalty == pytest.approx(expected_penalty)


def test_local_search_does_not_mark_stopped_early_on_final_allowed_improvement():
    evaluation_params = solvers.EvaluationParams()

    single_pair = solvers.ProblemData(
        [
            solvers.Exam("E0", 3, [solvers.ExamSection("S0", ["shared"], ["R0"])], [0]),
            solvers.Exam(
                "E1",
                3,
                [solvers.ExamSection("S1", ["shared"], ["R0"])],
                [DAY, 10 * DAY],
            ),
        ],
        [solvers.Room("R0", 10)],
    )

    def sleep_over_budget(_iteration, _elapsed, _penalty):
        time.sleep(0.015)
        return True

    finished = solvers.improve_slots(
        single_pair,
        [0, 1],
        solvers.LocalSearch(
            weight_1_move=1.0, weight_kempe=0.0, weight_2_swap=0.0, max_improvements=1, patience=100
        ),
        evaluation_params,
        budget=solvers.SearchBudget(time_limit=0.005),
        base_seed=1,
        callback=sleep_over_budget,
    )
    assert finished.schedule == [0, 2]
    assert not finished.stopped_early

    two_pairs = solvers.ProblemData(
        [
            solvers.Exam("E0", 3, [solvers.ExamSection("S0", ["a"], ["R0", "R1"])], [0]),
            solvers.Exam(
                "E1",
                3,
                [solvers.ExamSection("S1", ["a"], ["R0", "R1"])],
                [DAY, 10 * DAY],
            ),
            solvers.Exam("E2", 3, [solvers.ExamSection("S2", ["b"], ["R0", "R1"])], [0]),
            solvers.Exam(
                "E3",
                3,
                [solvers.ExamSection("S3", ["b"], ["R0", "R1"])],
                [DAY, 10 * DAY],
            ),
        ],
        [solvers.Room("R0", 10), solvers.Room("R1", 10)],
    )
    truncated = solvers.improve_slots(
        two_pairs,
        [0, 1, 0, 1],
        solvers.LocalSearch(
            weight_1_move=1.0, weight_kempe=0.0, weight_2_swap=0.0, max_improvements=2, patience=100
        ),
        evaluation_params,
        budget=solvers.SearchBudget(time_limit=0.005),
        base_seed=1,
        callback=sleep_over_budget,
    )
    assert truncated.stopped_early
    assert truncated.iterations == 1


@pytest.mark.parametrize("num_workers", [1, 2])
def test_aco_checks_budget_inside_ant_retry_loops(num_workers):
    infeasible = solvers.ProblemData(
        [
            solvers.Exam("E0", 3, [solvers.ExamSection("S0", ["shared"], ["R0"])], [0]),
            solvers.Exam("E1", 3, [solvers.ExamSection("S1", ["shared"], ["R0"])], [0]),
        ],
        [solvers.Room("R0", 10)],
    )
    aco_params = solvers.AntColonyOptimization(
        num_iterations=10, num_ants=8, max_retries=50_000, num_workers=num_workers
    )
    result = solvers.construct_slots(
        infeasible,
        aco_params,
        solvers.EvaluationParams(),
        budget=solvers.SearchBudget(time_limit=0.01),
        base_seed=42,
    )
    assert not result.found
    assert result.stopped_early
    assert result.iterations == 0
    assert result.elapsed_seconds < 2.0


def test_time_bounded_none_caps_across_slot_constructors(large_problem_data):
    # Stage-1b improvers are covered uniformly in test_slot_improvers.py.
    exams, _, rooms, helper_params = large_problem_data
    problem = solvers.ProblemData(exams, rooms)
    budget = solvers.SearchBudget(time_limit=0.015)

    constructed = solvers.construct_slots(
        problem,
        solvers.DsaturConstruction(max_retries=None),
        helper_params.eval,
        budget=budget,
        base_seed=17,
    )
    assert constructed.found
    assert_valid_schedule(problem, exams, constructed.schedule)

    infeasible = solvers.ProblemData(
        [
            solvers.Exam("E0", 3, [solvers.ExamSection("S0", ["shared"], ["R0"])], [0]),
            solvers.Exam("E1", 3, [solvers.ExamSection("S1", ["shared"], ["R0"])], [0]),
        ],
        [solvers.Room("R0", 10)],
    )
    unbounded_infeasible = solvers.construct_slots(
        infeasible,
        solvers.DsaturConstruction(max_retries=None),
        helper_params.eval,
        budget=solvers.SearchBudget(time_limit=0.005),
        base_seed=17,
    )
    assert not unbounded_infeasible.found
    assert unbounded_infeasible.stopped_early

    aco_result = solvers.construct_slots(
        problem,
        solvers.AntColonyOptimization(num_iterations=None, num_ants=6, num_workers=1),
        helper_params.eval,
        budget=budget,
        base_seed=17,
    )
    assert aco_result.found
    assert aco_result.stopped_early
    assert_valid_schedule(problem, exams, aco_result.schedule)


def test_trajectory_improvers_throttle_progress_callbacks():
    optimal_problem = solvers.ProblemData(
        [
            solvers.Exam("E0", 3, [solvers.ExamSection("S0", ["a"], ["R0", "R1"])], [0]),
            solvers.Exam("E1", 3, [solvers.ExamSection("S1", ["b"], ["R0", "R1"])], [DAY]),
        ],
        [solvers.Room("R0", 10), solvers.Room("R1", 10)],
    )
    evaluation_params = solvers.EvaluationParams()

    tabu_callbacks = []
    solvers.improve_slots(
        optimal_problem,
        [0, 1],
        solvers.TabuSearch(num_iterations=300, candidate_list_size=4),
        evaluation_params,
        base_seed=7,
        callback=lambda iteration, _elapsed, _penalty: tabu_callbacks.append(iteration),
    )
    assert tabu_callbacks == [64, 128, 192, 256]

    for improver in (
        solvers.LocalSearch(max_improvements=10, patience=2500),
        solvers.SimulatedAnnealing(num_iterations=2500),
        solvers.LateAcceptance(num_iterations=2500),
        solvers.GreatDeluge(num_iterations=2500),
    ):
        throttled_callbacks: list[int] = []
        solvers.improve_slots(
            optimal_problem,
            [0, 1],
            improver,
            evaluation_params,
            base_seed=7,
            callback=lambda iteration, _elapsed, _penalty, events=throttled_callbacks: (
                events.append(iteration)
            ),
        )
        assert throttled_callbacks == [1024, 2048]


def test_construct_slots_greedy_fast_path_is_deterministic_on_large_problem(
    large_problem_data,
):
    exams, _, rooms, helper_params = large_problem_data
    problem = solvers.ProblemData(exams, rooms)
    params = solvers.DsaturConstruction(candidate_list_size=1, max_retries=10)

    first = solvers.construct_slots(problem, params, helper_params.eval, base_seed=31)
    second = solvers.construct_slots(problem, params, helper_params.eval, base_seed=31)

    assert first.found
    assert second.found
    assert first.iterations == 1
    assert first.schedule == second.schedule
    assert first.penalty == second.penalty
    assert_valid_schedule(problem, exams, first.schedule)
    expected = compute_exact_penalty(
        problem, exams, first.schedule, helper_params.eval.penalty_decay_base
    )
    assert first.penalty == pytest.approx(expected)


def test_aco_reports_last_incumbent_to_callback_under_tight_budget(large_problem_data):
    exams, _, rooms, helper_params = large_problem_data
    problem = solvers.ProblemData(exams, rooms)
    reported_penalties = []

    result = solvers.construct_slots(
        problem,
        solvers.AntColonyOptimization(num_iterations=400, num_ants=48, num_workers=1),
        helper_params.eval,
        budget=solvers.SearchBudget(time_limit=0.025),
        base_seed=42,
        callback=lambda _iteration, _elapsed, best: reported_penalties.append(best),
    )

    assert result.found
    assert result.stopped_early
    assert reported_penalties
    assert reported_penalties[-1] == result.penalty


def test_tabu_handles_int_max_tenure_without_overflow():
    rooms = [solvers.Room("R0", 20)]
    exams = [
        solvers.Exam("E0", 2, [solvers.ExamSection("S0", ["shared"], ["R0"])], [0]),
        solvers.Exam("E1", 2, [solvers.ExamSection("S1", ["shared"], ["R0"])], [DAY, 5 * DAY]),
    ]
    problem = solvers.ProblemData(exams, rooms)
    int_max = (2**31) - 1
    tabu_params = solvers.TabuSearch(
        num_iterations=5,
        min_tenure=int_max,
        max_tenure=int_max,
        candidate_list_size=16,
        weight_1_move=1.0,
        weight_kempe=0.0,
        weight_2_swap=0.0,
    )

    result = solvers.improve_slots(
        problem, [0, 1], tabu_params, solvers.EvaluationParams(), base_seed=42
    )
    assert result.found
    assert result.schedule == [0, 2]
    assert result.iterations == 5


def test_tabu_full_kempe_chain_tabu_determinism(large_problem_data):
    exams, _, rooms, helper_params = large_problem_data
    problem = solvers.ProblemData(exams, rooms)
    initial = solvers.construct_slots(
        problem,
        solvers.DsaturConstruction(candidate_list_size=3, max_retries=20),
        helper_params.eval,
        base_seed=19,
    )
    assert initial.found

    params = solvers.TabuSearch(
        num_iterations=60,
        min_tenure=5,
        max_tenure=10,
        candidate_list_size=32,
        weight_1_move=0.5,
        weight_kempe=0.3,
        weight_2_swap=0.2,
    )
    first = solvers.improve_slots(
        problem, initial.schedule, params, helper_params.eval, base_seed=77
    )
    second = solvers.improve_slots(
        problem, initial.schedule, params, helper_params.eval, base_seed=77
    )
    assert first.found
    assert first.iterations == 60
    assert first.schedule == second.schedule
    assert first.penalty == second.penalty
    assert first.penalty <= initial.penalty + 1e-12
    assert_valid_schedule(problem, exams, first.schedule)
    assert first.penalty == pytest.approx(
        compute_exact_penalty(problem, exams, first.schedule, helper_params.eval.penalty_decay_base)
    )


def test_tabu_all_tabu_fallback_and_periodic_penalty_recompute():
    # Two-slot single-exam problem forces all-tabu fallback on consecutive steps,
    # and running >4096 steps exercises the periodic exact penalty recomputation.
    rooms = [solvers.Room("R0", 10)]
    exams = [
        solvers.Exam("E0", 2, [solvers.ExamSection("S0", ["s0"], ["R0"])], [0, DAY]),
        solvers.Exam("E1", 2, [solvers.ExamSection("S1", ["s0"], ["R0"])], [2 * DAY]),
    ]
    problem = solvers.ProblemData(exams, rooms)
    evaluation_params = solvers.EvaluationParams(penalty_decay_base=2.0)

    result = solvers.improve_slots(
        problem,
        [1, 2],
        solvers.TabuSearch(
            num_iterations=4200,
            min_tenure=10,
            max_tenure=10,
            candidate_list_size=8,
            weight_1_move=1.0,
            weight_kempe=0.0,
            weight_2_swap=0.0,
        ),
        evaluation_params,
        base_seed=42,
    )
    assert result.found
    assert result.iterations == 4200
    assert result.schedule == [0, 2]
    assert result.penalty == pytest.approx(
        compute_exact_penalty(problem, exams, result.schedule, evaluation_params.penalty_decay_base)
    )
    assert_valid_schedule(problem, exams, result.schedule)


def test_aco_score_available_slots_handles_extreme_beta_and_zero_beta_without_nan():
    rooms = [solvers.Room("R0", 20)]
    # E1 has two symmetric feasible slots at equal distance from E0 (identical delta > 0 and tau).
    # With beta=1e308, beta * log(eta) overflows to -inf for every slot; without a finite
    # log-sum-exp fallback, exp(-inf - -inf) produces NaN weights and sample_slot degenerates
    # into always picking available_slots.back().
    exams = [
        solvers.Exam("E0", 10, [solvers.ExamSection("S0", ["shared"], ["R0"])], [5 * DAY]),
        solvers.Exam(
            "E1",
            10,
            [solvers.ExamSection("S1", ["shared"], ["R0"])],
            [4 * DAY, 6 * DAY],
        ),
    ]
    problem = solvers.ProblemData(exams, rooms)
    evaluation_params = solvers.EvaluationParams(penalty_decay_base=2.0)

    chosen_slots = set()
    for seed in range(20):
        result = solvers.construct_slots(
            problem,
            solvers.AntColonyOptimization(
                num_iterations=1, num_ants=1, alpha=1.0, beta=1e308, num_workers=1
            ),
            evaluation_params,
            base_seed=seed,
        )
        assert result.found
        assert_valid_schedule(problem, exams, result.schedule)
        chosen_slots.add(result.schedule[1])
    assert chosen_slots == {0, 2}

    zero_beta_result = solvers.construct_slots(
        problem,
        solvers.AntColonyOptimization(
            num_iterations=3, num_ants=4, alpha=1.0, beta=0.0, num_workers=1
        ),
        evaluation_params,
        base_seed=42,
    )
    assert zero_beta_result.found
    assert_valid_schedule(problem, exams, zero_beta_result.schedule)


def test_stage_1_penalty_resynchronization_parity_across_all_solvers():
    rooms = [
        solvers.Room("R0", 20, "C0"),
        solvers.Room("R1", 20, "C0"),
        solvers.Room("R2", 20, "C1"),
    ]
    exams = [
        solvers.Exam(
            f"E{index}",
            3,
            [
                solvers.ExamSection(
                    f"S{index}",
                    [f"student_{index}_{student_index}" for student_index in range(11)]
                    + [f"shared_{index % 3}"],
                    ["R0", "R1"] if index % 2 == 0 else ["R0", "R1", "R2"],
                )
            ],
            [0, DAY, 2 * DAY, 3 * DAY],
        )
        for index in range(8)
    ]
    problem = solvers.ProblemData(exams, rooms)

    for evaluation_params in (
        solvers.EvaluationParams(high_load_penalty_weight=0.0),
        solvers.EvaluationParams(high_load_penalty_weight=50.0, high_load_threshold=0.5),
    ):
        dsatur_result = solvers.construct_slots(
            problem, solvers.DsaturConstruction(), evaluation_params, base_seed=42
        )
        aco_result = solvers.construct_slots(
            problem,
            _make_aco_params(num_iterations=3, num_ants=6, max_retries=2, num_workers=1),
            evaluation_params,
            base_seed=42,
        )
        results = [dsatur_result, aco_result]
        for improver in (
            solvers.LocalSearch(
                weight_1_move=0.4,
                weight_kempe=0.3,
                weight_2_swap=0.3,
                max_improvements=15,
                patience=40,
            ),
            # TabuSearch applies a move every iteration, crossing RECOMPUTE_PENALTY_INTERVAL (4096).
            solvers.TabuSearch(
                num_iterations=4500,
                weight_1_move=0.4,
                weight_kempe=0.3,
                weight_2_swap=0.3,
            ),
            solvers.SimulatedAnnealing(
                num_iterations=100,
                cooling_rate=0.99,
                weight_1_move=0.4,
                weight_kempe=0.3,
                weight_2_swap=0.3,
            ),
            solvers.LateAcceptance(
                num_iterations=50,
                weight_1_move=0.4,
                weight_kempe=0.3,
                weight_2_swap=0.3,
            ),
            solvers.GreatDeluge(
                num_iterations=50,
                weight_1_move=0.4,
                weight_kempe=0.3,
                weight_2_swap=0.3,
            ),
        ):
            results.append(
                solvers.improve_slots(
                    problem,
                    dsatur_result.schedule,
                    improver,
                    evaluation_params,
                    base_seed=42,
                )
            )

        if evaluation_params.high_load_penalty_weight > 0.0:
            diagnostics = solvers.diagnose_schedule(
                problem, dsatur_result.schedule, evaluation_params
            )
            assert diagnostics.high_load_penalty > 0.0

        for result in results:
            assert result.found
            solvers.validate_schedule(problem, result.schedule)
            exact_penalty = solvers.evaluate_schedule(problem, result.schedule, evaluation_params)
            assert result.penalty == pytest.approx(exact_penalty)
            assert len(result.history) >= 1
            history_penalties = [point.penalty for point in result.history]
            assert all(
                left >= right for left, right in zip(history_penalties, history_penalties[1:])
            )
            assert history_penalties[-1] == pytest.approx(exact_penalty)


def test_kempe_chain_delta_parity_with_many_distinct_room_pools():
    num_pools_restricted = 72
    rooms = [solvers.Room(f"R{room_index}", 20) for room_index in range(num_pools_restricted)]
    exams = [
        solvers.Exam(
            f"E{exam_index}",
            3,
            [
                solvers.ExamSection(
                    f"S{exam_index}",
                    [f"student_{exam_index}_{student_index}" for student_index in range(10)]
                    + [f"edge_{exam_index}", f"edge_{(exam_index + 1) % num_pools_restricted}"],
                    [f"R{exam_index}", f"R{(exam_index + 1) % num_pools_restricted}"],
                )
            ],
            [0, DAY, 2 * DAY, 3 * DAY],
        )
        for exam_index in range(num_pools_restricted)
    ]
    problem = solvers.ProblemData(exams, rooms)
    assert problem.num_room_pools > 64

    for evaluation_params in (
        solvers.EvaluationParams(high_load_penalty_weight=0.0),
        solvers.EvaluationParams(high_load_penalty_weight=100.0, high_load_threshold=0.25),
    ):
        initial = solvers.construct_slots(
            problem, solvers.DsaturConstruction(), evaluation_params, base_seed=17
        )
        assert initial.found
        if evaluation_params.high_load_penalty_weight > 0.0:
            diagnostics = solvers.diagnose_schedule(problem, initial.schedule, evaluation_params)
            assert diagnostics.high_load_penalty > 0.0

        for improver in (
            solvers.LocalSearch(
                weight_1_move=0.0,
                weight_kempe=1.0,
                weight_2_swap=0.0,
                max_improvements=15,
                patience=40,
            ),
            solvers.TabuSearch(
                num_iterations=30,
                weight_1_move=0.0,
                weight_kempe=1.0,
                weight_2_swap=0.0,
            ),
            solvers.SimulatedAnnealing(
                num_iterations=60,
                cooling_rate=0.95,
                weight_1_move=0.0,
                weight_kempe=1.0,
                weight_2_swap=0.0,
            ),
            solvers.LateAcceptance(
                num_iterations=60,
                weight_1_move=0.0,
                weight_kempe=1.0,
                weight_2_swap=0.0,
            ),
            solvers.GreatDeluge(
                num_iterations=60,
                weight_1_move=0.0,
                weight_kempe=1.0,
                weight_2_swap=0.0,
            ),
        ):
            result = solvers.improve_slots(
                problem,
                initial.schedule,
                improver,
                evaluation_params,
                base_seed=42,
            )
            assert result.found
            solvers.validate_schedule(problem, result.schedule)
            exact_penalty = solvers.evaluate_schedule(problem, result.schedule, evaluation_params)
            assert result.penalty == pytest.approx(exact_penalty)
            history_penalties = [point.penalty for point in result.history]
            assert all(
                left >= right for left, right in zip(history_penalties, history_penalties[1:])
            )
            assert history_penalties[-1] == pytest.approx(exact_penalty)


def test_aco_normalized_heuristic_is_scale_invariant_and_handles_uniform_deltas():
    timestamps = [0, 21600, 86400, 108000, 172800, 194400, 259200, 280800, 345600, 367200]
    rooms = [solvers.Room("R0", 100, "XT"), solvers.Room("R1", 100, "XT")]

    def build_scaled(credit_multiplier: int) -> solvers.ProblemData:
        exams = [
            solvers.Exam(
                f"E{index}",
                (1 + (index % 4)) * credit_multiplier,
                [
                    solvers.ExamSection(
                        f"E{index}_S0",
                        [f"S{(index + offset) % 10}" for offset in range(5)],
                        ["R0", "R1"],
                    )
                ],
                timestamps,
            )
            for index in range(12)
        ]
        return solvers.ProblemData(exams, rooms)

    evaluation_params = solvers.EvaluationParams(high_load_penalty_weight=0.0)
    aco_params = solvers.AntColonyOptimization(
        num_iterations=15, num_ants=8, num_workers=1, heuristic_smoothing=0.1
    )

    base_result = solvers.construct_slots(
        build_scaled(1), aco_params, evaluation_params, base_seed=42
    )
    scaled_result = solvers.construct_slots(
        build_scaled(7), aco_params, evaluation_params, base_seed=42
    )
    assert base_result.found is True
    assert scaled_result.found is True
    assert scaled_result.schedule == base_result.schedule
    assert scaled_result.penalty == pytest.approx(7.0 * base_result.penalty, rel=1e-9)

    # Edge case: delta_max == delta_min (disjoint exams -> all deltas are 0.0).
    uniform_exams = [
        solvers.Exam(
            f"U{index}",
            3,
            [solvers.ExamSection(f"U{index}_S0", [f"U_STU_{index}"], ["R0", "R1"])],
            timestamps[:4],
        )
        for index in range(6)
    ]
    uniform_problem = solvers.ProblemData(uniform_exams, rooms)
    uniform_result = solvers.construct_slots(
        uniform_problem,
        solvers.AntColonyOptimization(num_iterations=10, num_ants=4, num_workers=1),
        evaluation_params,
        base_seed=42,
    )
    assert uniform_result.found is True
    assert isfinite(uniform_result.penalty)
    assert uniform_result.penalty == pytest.approx(0.0, abs=1e-12)


def test_aco_cached_proximity_delta_matches_exact_evaluation_across_retries():
    # Tight 4-slot graph with active high-load penalty where ant construction can hit dead-ends
    # and retry inside run_ant_retries; verifies cached proximity_delta resets cleanly per attempt.
    timestamps = [0, 21600, 86400, 108000]
    rooms = [solvers.Room("R0", 12, "XT"), solvers.Room("R1", 12, "XT")]
    exams = [
        solvers.Exam(
            f"T{index}",
            2 + (index % 3),
            [
                solvers.ExamSection(
                    f"T{index}_S0",
                    [f"S{(index + offset) % 6}" for offset in range(3)],
                    ["R0", "R1"],
                )
            ],
            timestamps,
        )
        for index in range(6)
    ]
    problem = solvers.ProblemData(exams, rooms)
    evaluation_params = solvers.EvaluationParams(
        high_load_penalty_weight=15.0,
        high_load_threshold=0.5,
    )
    result = solvers.construct_slots(
        problem,
        solvers.AntColonyOptimization(num_iterations=12, num_ants=8, max_retries=50, num_workers=1),
        evaluation_params,
        base_seed=7,
    )
    assert result.found is True
    exact_penalty = solvers.evaluate_schedule(problem, result.schedule, evaluation_params)
    diagnostics = solvers.diagnose_schedule(problem, result.schedule, evaluation_params)
    assert result.penalty == pytest.approx(exact_penalty, abs=1e-12)
    assert result.proximity_penalty == pytest.approx(diagnostics.proximity_penalty, abs=1e-12)
    assert result.high_load_penalty == pytest.approx(diagnostics.high_load_penalty, abs=1e-12)

    # With high beta and alpha=0, construction strongly favors minimum-delta slots on every step,
    # making the constructed schedule sensitive to per-step proximity_delta drift across retries.
    greedy_like = solvers.construct_slots(
        problem,
        solvers.AntColonyOptimization(
            num_iterations=5,
            num_ants=6,
            alpha=0.0,
            beta=50.0,
            max_retries=50,
            num_workers=1,
        ),
        evaluation_params,
        base_seed=7,
    )
    assert greedy_like.found is True
    assert greedy_like.penalty == pytest.approx(
        solvers.evaluate_schedule(problem, greedy_like.schedule, evaluation_params),
        abs=1e-12,
    )


@pytest.mark.parametrize(
    "intensifier",
    [
        solvers.LocalSearch(max_improvements=50, patience=200),
        solvers.TabuSearch(num_iterations=10, candidate_list_size=16),
        solvers.SimulatedAnnealing(num_iterations=250, initial_temp=10.0, cooling_rate=None),
        solvers.LateAcceptance(num_iterations=250, history_length=50),
        solvers.GreatDeluge(num_iterations=250, initial_level_factor=1.05),
    ],
    ids=["ls", "ts", "sa", "lahc", "gd"],
)
def test_memetic_aco_improves_over_pure_aco_deterministically_and_keeps_pure_aco_isolated(
    large_problem_data,
    intensifier,
):
    exams, _, rooms, _ = large_problem_data
    problem = solvers.ProblemData(exams, rooms)

    pure_aco = solvers.AntColonyOptimization(num_iterations=12, num_ants=8, num_workers=1)
    assert pure_aco.intensifier is None

    memetic_aco = solvers.AntColonyOptimization(
        num_iterations=12,
        num_ants=8,
        num_workers=1,
        intensifier=intensifier,
    )
    evaluation_params = solvers.EvaluationParams()

    pure_result = solvers.solve_slots(problem, pure_aco, evaluation_params, base_seed=42)
    memetic_direct = solvers.construct_slots(problem, memetic_aco, evaluation_params, base_seed=42)
    memetic_first = solvers.solve_slots(problem, memetic_aco, evaluation_params, base_seed=42)
    memetic_second = solvers.solve_slots(problem, memetic_aco, evaluation_params, base_seed=42)

    assert pure_result.found is True
    assert memetic_direct.found is True
    assert memetic_first.found is True
    assert memetic_direct.schedule == memetic_first.schedule
    assert memetic_direct.penalty == pytest.approx(memetic_first.penalty, abs=1e-12)
    assert memetic_first.schedule == memetic_second.schedule
    assert memetic_first.penalty == pytest.approx(memetic_second.penalty, abs=1e-12)
    assert memetic_first.penalty < pure_result.penalty
    exact_memetic_penalty = solvers.evaluate_schedule(
        problem, memetic_first.schedule, evaluation_params
    )
    assert memetic_first.penalty == pytest.approx(exact_memetic_penalty, abs=1e-9)

    # Memetic ACO honors shared SearchBudget when num_iterations is unbounded.
    budgeted = solvers.construct_slots(
        problem,
        solvers.AntColonyOptimization(
            num_iterations=None,
            num_ants=4,
            num_workers=1,
            intensifier=intensifier,
        ),
        evaluation_params,
        budget=solvers.SearchBudget(time_limit=0.05),
        base_seed=42,
    )
    assert budgeted.found is True
    assert budgeted.stopped_early is True

    # Memetic ACO honors callback cancellation after the first iteration.
    seen_iterations: list[int] = []

    def stop_after_first(iteration: int, _elapsed_seconds: float, _penalty: float) -> bool:
        seen_iterations.append(iteration)
        return False

    cancelled = solvers.construct_slots(
        problem,
        solvers.AntColonyOptimization(
            num_iterations=10,
            num_ants=4,
            num_workers=1,
            intensifier=intensifier,
        ),
        evaluation_params,
        base_seed=42,
        callback=stop_after_first,
    )
    assert cancelled.found is True
    assert cancelled.stopped_early is True
    assert seen_iterations == [1]


@pytest.mark.parametrize(
    "unbounded_intensifier",
    [
        solvers.LocalSearch(max_improvements=None, patience=None),
        solvers.LocalSearch(max_improvements=10, patience=None),
        solvers.TabuSearch(num_iterations=None),
        solvers.SimulatedAnnealing(num_iterations=None),
        solvers.LateAcceptance(num_iterations=None),
        solvers.GreatDeluge(num_iterations=None),
    ],
    ids=["ls_both_none", "ls_patience_none", "ts", "sa", "lahc", "gd"],
)
def test_aco_rejects_unbounded_intensifier_even_with_budget_or_callback(
    large_problem_data,
    unbounded_intensifier,
):
    exams, _, rooms, _ = large_problem_data
    problem = solvers.ProblemData(exams, rooms)
    aco = solvers.AntColonyOptimization(
        num_iterations=2,
        num_ants=2,
        num_workers=1,
        intensifier=unbounded_intensifier,
    )
    budget = solvers.SearchBudget(time_limit=1.0)

    with pytest.raises(ValueError, match=r"ACO\.intensifier"):
        solvers.cetp_solvers.validate_stopping_condition(aco, budget, True)
    with pytest.raises(ValueError, match=r"ACO\.intensifier"):
        solvers.prepare_timetable_plan(aco, budget=budget, has_callback=True)
    with pytest.raises(ValueError, match=r"ACO\.intensifier"):
        solvers.construct_slots(
            problem,
            aco,
            solvers.EvaluationParams(),
            budget=budget,
            base_seed=42,
            callback=lambda _iteration, _elapsed_seconds, _penalty: True,
        )


def test_aco_accepts_zero_max_improvements_local_search_intensifier(large_problem_data):
    exams, _, rooms, _ = large_problem_data
    problem = solvers.ProblemData(exams, rooms)
    evaluation_params = solvers.EvaluationParams()
    pure_aco = solvers.AntColonyOptimization(num_iterations=2, num_ants=2, num_workers=1)
    aco = solvers.AntColonyOptimization(
        num_iterations=2,
        num_ants=2,
        num_workers=1,
        intensifier=solvers.LocalSearch(max_improvements=0, patience=None),
    )
    pure_result = solvers.construct_slots(problem, pure_aco, evaluation_params, base_seed=42)
    result = solvers.construct_slots(problem, aco, evaluation_params, base_seed=42)
    assert result.found is True
    assert result.schedule == pure_result.schedule
    assert result.penalty == pytest.approx(pure_result.penalty, abs=1e-12)


def test_aco_in_place_intensifier_restores_best_incumbent_after_uphill_walk(large_problem_data):
    exams, _, rooms, _ = large_problem_data
    problem = solvers.ProblemData(exams, rooms)
    evaluation_params = solvers.EvaluationParams()
    pure_aco = solvers.AntColonyOptimization(num_iterations=1, num_ants=1, num_workers=1)
    uphill_aco = solvers.AntColonyOptimization(
        num_iterations=1,
        num_ants=1,
        num_workers=1,
        intensifier=solvers.SimulatedAnnealing(
            num_iterations=200,
            initial_temp=1e9,
            min_temp=1e8,
            cooling_rate=0.9999,
        ),
    )

    pure_result = solvers.construct_slots(problem, pure_aco, evaluation_params, base_seed=42)
    result = solvers.construct_slots(problem, uphill_aco, evaluation_params, base_seed=42)

    assert pure_result.found is True
    assert result.found is True
    assert result.penalty <= pure_result.penalty + 1e-9
    exact_penalty = solvers.evaluate_schedule(problem, result.schedule, evaluation_params)
    assert result.penalty == pytest.approx(exact_penalty, abs=1e-9)


def test_aco_in_place_intensifier_propagates_budget_expiry_inside_intensifier(large_problem_data):
    exams, _, rooms, _ = large_problem_data
    problem = solvers.ProblemData(exams, rooms)
    evaluation_params = solvers.EvaluationParams()
    aco = solvers.AntColonyOptimization(
        num_iterations=1,
        num_ants=1,
        num_workers=1,
        intensifier=solvers.SimulatedAnnealing(
            num_iterations=10_000_000,
            initial_temp=10.0,
            cooling_rate=None,
        ),
    )

    result = solvers.construct_slots(
        problem,
        aco,
        evaluation_params,
        budget=solvers.SearchBudget(time_limit=0.05),
        base_seed=42,
    )

    assert result.found is True
    assert result.stopped_early is True
    assert result.iterations == 1


def test_dsatur_greedy_tie_breaking_and_cached_delta_with_high_load():
    # Symmetric slots at equal distance from E0 must be sampled uniformly across seeds.
    symmetric_rooms = [solvers.Room("R0", 20)]
    symmetric_exams = [
        solvers.Exam("E0", 10, [solvers.ExamSection("S0", ["shared"], ["R0"])], [5 * DAY]),
        solvers.Exam(
            "E1",
            10,
            [solvers.ExamSection("S1", ["shared"], ["R0"])],
            [4 * DAY, 6 * DAY],
        ),
    ]
    symmetric_problem = solvers.ProblemData(symmetric_exams, symmetric_rooms)
    symmetric_evaluation_params = solvers.EvaluationParams(penalty_decay_base=2.0)

    chosen_slots = set()
    for seed in range(20):
        result = solvers.construct_slots(
            symmetric_problem,
            solvers.DsaturConstruction(candidate_list_size=1),
            symmetric_evaluation_params,
            base_seed=seed,
        )
        assert result.found is True
        assert_valid_schedule(symmetric_problem, symmetric_exams, result.schedule)
        exact_penalty = solvers.evaluate_schedule(
            symmetric_problem, result.schedule, symmetric_evaluation_params
        )
        assert result.penalty == pytest.approx(exact_penalty, abs=1e-12)
        chosen_slots.add(result.schedule[1])
    assert chosen_slots == {0, 2}

    # Tight 4-slot graph with active high-load penalty exercises cached proximity_delta
    # combined with high-load delta for both greedy (size=1) and RCL (size=3) modes.
    timestamps = [0, 21600, 86400, 108000]
    tight_rooms = [solvers.Room("R0", 12, "XT"), solvers.Room("R1", 12, "XT")]
    tight_exams = [
        solvers.Exam(
            f"T{index}",
            2 + (index % 3),
            [
                solvers.ExamSection(
                    f"T{index}_S0",
                    [f"S{(index + offset) % 6}" for offset in range(3)],
                    ["R0", "R1"],
                )
            ],
            timestamps,
        )
        for index in range(6)
    ]
    tight_problem = solvers.ProblemData(tight_exams, tight_rooms)
    high_load_evaluation_params = solvers.EvaluationParams(
        high_load_penalty_weight=15.0,
        high_load_threshold=0.5,
    )

    for candidate_list_size in (1, 3):
        result = solvers.construct_slots(
            tight_problem,
            solvers.DsaturConstruction(candidate_list_size=candidate_list_size, max_retries=50),
            high_load_evaluation_params,
            base_seed=7,
        )
        assert result.found is True
        assert_valid_schedule(tight_problem, tight_exams, result.schedule)
        exact_penalty = solvers.evaluate_schedule(
            tight_problem, result.schedule, high_load_evaluation_params
        )
        diagnostics = solvers.diagnose_schedule(
            tight_problem, result.schedule, high_load_evaluation_params
        )
        assert diagnostics.high_load_penalty > 0.0
        assert result.penalty == pytest.approx(exact_penalty, abs=1e-12)
        assert result.proximity_penalty == pytest.approx(diagnostics.proximity_penalty, abs=1e-12)
        assert result.high_load_penalty == pytest.approx(diagnostics.high_load_penalty, abs=1e-12)
