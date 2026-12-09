"""Slot-solver contract suite plus Construction, Evaluator, SlotState, ACO, and LS tests."""

import time
from dataclasses import dataclass
from math import inf, isfinite

import pytest

import solvers
from tests.solvers.helpers import DAY, assert_valid_schedule, compute_exact_penalty


@dataclass(frozen=True)
class SlotSolverSpec:
    solve_fn: object
    fast_params: object
    multi_iter_params: object
    long_params: object
    infeasible_params: object
    expected_multi_iters: int | None
    expected_long_max_iters: int
    expected_infeasible_iters: int
    supports_stochastic_feasible: bool


def _make_aco_params(num_iters=15, num_ants=20, **overrides):
    params = solvers.AcoParams()
    params.num_iters = num_iters
    params.num_ants = num_ants
    for key, value in overrides.items():
        setattr(params, key, value)
    return params


SLOT_SOLVERS = [
    pytest.param(
        SlotSolverSpec(
            solve_fn=solvers.solve_slots_aco,
            fast_params=lambda: solvers.AcoParams(num_iters=4, num_ants=12),
            multi_iter_params=lambda: solvers.AcoParams(num_iters=6, num_ants=15),
            long_params=lambda: solvers.AcoParams(num_iters=10_000, num_ants=20),
            infeasible_params=lambda: solvers.AcoParams(num_iters=2, num_ants=2),
            expected_multi_iters=6,
            expected_long_max_iters=10_000,
            expected_infeasible_iters=2,
            supports_stochastic_feasible=True,
        ),
        id="aco",
    ),
    pytest.param(
        SlotSolverSpec(
            solve_fn=solvers.construct_slots,
            fast_params=lambda: solvers.ConstructionParams(
                candidate_list_size=1, max_retries=10
            ),
            multi_iter_params=lambda: solvers.ConstructionParams(
                candidate_list_size=3, max_retries=10
            ),
            long_params=lambda: solvers.ConstructionParams(
                candidate_list_size=1, max_retries=100_000
            ),
            infeasible_params=lambda: solvers.ConstructionParams(
                candidate_list_size=1, max_retries=2
            ),
            expected_multi_iters=None,
            expected_long_max_iters=100_000,
            expected_infeasible_iters=2,
            supports_stochastic_feasible=True,
        ),
        id="construction",
    ),
]


# --- Parameterized slot-solver contract tests (extend SLOT_SOLVERS for new metaheuristics) ---


@pytest.mark.parametrize("spec", SLOT_SOLVERS)
def test_slot_solver_valid_schedule_and_exact_penalty(spec, large_problem_data):
    exams, _, rooms, hp = large_problem_data
    problem = solvers.ProblemData(exams, rooms)

    result = spec.solve_fn(problem, spec.fast_params(), hp.eval, base_seed=777)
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

    result_a = spec.solve_fn(problem, params, hp.eval, base_seed=12345)
    result_b = spec.solve_fn(problem, params, hp.eval, base_seed=12345)

    assert result_a.found and result_b.found
    assert result_a.penalty == result_b.penalty
    assert result_a.schedule == result_b.schedule
    assert result_a.iterations == result_b.iterations


@pytest.mark.parametrize("spec", SLOT_SOLVERS)
def test_slot_solver_stochasticity_with_different_seeds(spec, large_problem_data):
    if not spec.supports_stochastic_feasible:
        pytest.skip("Solver is deterministic across seeds")
    exams, _, rooms, hp = large_problem_data
    problem = solvers.ProblemData(exams, rooms)
    params = spec.multi_iter_params()

    result_a = spec.solve_fn(problem, params, hp.eval, base_seed=111)
    result_b = spec.solve_fn(problem, params, hp.eval, base_seed=222)

    assert result_a.found and result_b.found
    assert (result_a.penalty, result_a.schedule) != (
        result_b.penalty,
        result_b.schedule,
    )


@pytest.mark.parametrize("spec", SLOT_SOLVERS)
def test_slot_solver_history_is_monotone_and_matches_result(spec, large_problem_data):
    exams, _, rooms, hp = large_problem_data
    problem = solvers.ProblemData(exams, rooms)
    params = spec.multi_iter_params()
    callback_events = []

    def python_callback(iteration, elapsed, best_cost):
        callback_events.append((iteration, elapsed, best_cost))

    result = spec.solve_fn(
        problem, params, hp.eval, base_seed=999, callback=python_callback
    )

    assert result.found
    iterations, elapsed_times, callback_penalties = zip(*callback_events)
    if spec.expected_multi_iters is not None:
        assert iterations == tuple(range(1, spec.expected_multi_iters + 1))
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
    if spec.expected_multi_iters is None:
        # Constructive solver terminates in 1 iteration on feasible instances; test budget on retries.
        exams = [
            solvers.Exam("E0", 3, [solvers.ExamSection("S0", ["shared"], ["R0"])], [0]),
            solvers.Exam("E1", 3, [solvers.ExamSection("S1", ["shared"], ["R0"])], [0]),
        ]
        problem = solvers.ProblemData(exams, [solvers.Room("R0", 10)])
        eval_params = solvers.EvalParams()
    else:
        exams, _, rooms, helper_params = large_problem_data
        problem = solvers.ProblemData(exams, rooms)
        eval_params = helper_params.eval

    params = spec.long_params()
    budget = solvers.SearchBudget(time_limit=1e-4)

    result = spec.solve_fn(problem, params, eval_params, budget=budget, base_seed=42)
    assert result.stopped_early
    assert result.iterations < spec.expected_long_max_iters


@pytest.mark.parametrize("spec", SLOT_SOLVERS)
def test_slot_solver_callback_cancellation_and_none_return(spec, large_problem_data):
    exams, _, rooms, hp = large_problem_data
    problem = solvers.ProblemData(exams, rooms)
    params = spec.multi_iter_params()

    seen_continue = []

    def continue_callback(iteration, elapsed, penalty):
        seen_continue.append(iteration)
        return None

    full = spec.solve_fn(
        problem, params, hp.eval, base_seed=7, callback=continue_callback
    )
    assert not full.stopped_early
    assert seen_continue == list(range(1, full.iterations + 1))

    if spec.expected_multi_iters is None:
        # Use infeasible multi-retry run to test mid-search cancellation on constructive solvers.
        infeasible = solvers.ProblemData(
            [
                solvers.Exam(
                    "E0", 3, [solvers.ExamSection("S0", ["shared"], ["R0"])], [0]
                ),
                solvers.Exam(
                    "E1", 3, [solvers.ExamSection("S1", ["shared"], ["R0"])], [0]
                ),
            ],
            [solvers.Room("R0", 10)],
        )
        seen_cancel = []

        def cancel_infeasible_callback(iteration, elapsed, penalty):
            seen_cancel.append(iteration)
            return iteration < 2

        cancelled = spec.solve_fn(
            infeasible,
            solvers.ConstructionParams(max_retries=5),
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

    cancelled = spec.solve_fn(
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
    eval_params = solvers.EvalParams()

    def failing_callback(iteration, elapsed, penalty):
        raise RuntimeError("callback failed")

    with pytest.raises(RuntimeError, match="callback failed"):
        spec.solve_fn(problem, params, eval_params, callback=failing_callback)

    recovered = spec.solve_fn(problem, params, eval_params)
    assert recovered.found
    assert recovered.schedule == [0]


@pytest.mark.parametrize("spec", SLOT_SOLVERS)
@pytest.mark.parametrize("case", ["conflict", "capacity_seats", "capacity_pool"])
def test_slot_solver_reports_not_found_on_infeasible_problems(spec, case):
    if case == "conflict":
        exams = [
            solvers.Exam(
                "E0", 3, [solvers.ExamSection("S0", ["shared"], ["R0", "R1"])], [0]
            ),
            solvers.Exam(
                "E1", 3, [solvers.ExamSection("S1", ["shared"], ["R0", "R1"])], [0]
            ),
        ]
        rooms = [solvers.Room("R0", 10), solvers.Room("R1", 10)]
    elif case == "capacity_seats":
        exams = [
            solvers.Exam(
                "E0", 3, [solvers.ExamSection("S0", ["a0", "a1", "a2"], ["R0"])], [0]
            ),
            solvers.Exam(
                "E1", 3, [solvers.ExamSection("S1", ["b0", "b1", "b2"], ["R0"])], [0]
            ),
        ]
        rooms = [solvers.Room("R0", 4)]
    else:
        exams = [
            solvers.Exam("E0", 3, [solvers.ExamSection("S0", ["a"], ["R0"])], [0]),
            solvers.Exam("E1", 3, [solvers.ExamSection("S1", ["b"], ["R0"])], [0]),
        ]
        rooms = [solvers.Room("R0", 10), solvers.Room("R1", 100)]

    problem = solvers.ProblemData(exams, rooms)
    params = spec.infeasible_params()
    progress = []

    result = spec.solve_fn(
        problem,
        params,
        solvers.EvalParams(),
        callback=lambda iteration, _elapsed, penalty: progress.append(
            (iteration, penalty)
        ),
    )
    assert not result.found
    assert result.schedule == []
    assert result.penalty == inf
    assert result.history == []
    assert progress == [(i, inf) for i in range(1, spec.expected_infeasible_iters + 1)]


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
        solvers.Exam(
            "E1", 3, [solvers.ExamSection("S1", ["s01"], codes)], [0, DAY, 3 * DAY]
        ),
        solvers.Exam(
            "E2", 3, [solvers.ExamSection("S2", ["s02"], codes)], [0, DAY, 3 * DAY]
        ),
    ]
    problem = solvers.ProblemData(exams, rooms)
    params = spec.fast_params()
    eval_params = solvers.EvalParams()

    first = spec.solve_fn(problem, params, eval_params, base_seed=base_seed)
    second = spec.solve_fn(problem, params, eval_params, base_seed=base_seed)
    assert (
        first.found
        and first.schedule == second.schedule
        and first.penalty == second.penalty
    )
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
    params = solvers.ConstructionParams(candidate_list_size=1, max_retries=1)
    eval_params = solvers.EvalParams()

    chosen_schedules = {
        tuple(
            solvers.construct_slots(
                problem, params, eval_params, base_seed=seed
            ).schedule
        )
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
    eval_params = solvers.EvalParams()

    greedy_schedules = {
        tuple(
            solvers.construct_slots(
                problem,
                solvers.ConstructionParams(candidate_list_size=1, max_retries=1),
                eval_params,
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
                solvers.ConstructionParams(candidate_list_size=2, max_retries=1),
                eval_params,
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
        solvers.Exam(
            "E2", 6, [solvers.ExamSection("S2", ["s12", "s23"], codes)], [0, DAY]
        ),
        solvers.Exam("E3", 6, [solvers.ExamSection("S3", ["s23"], codes)], [10 * DAY]),
    ]
    problem = solvers.ProblemData(exams, rooms)
    result = solvers.improve_slots(
        problem,
        [1, 0, 1, 2],
        solvers.LsParams(
            prob_1_move=0.0, prob_kempe=1.0, max_improvements=10, patience=100
        ),
        solvers.EvalParams(),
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
        solvers.Exam(
            "E1", 6, [solvers.ExamSection("S1", ["s01", "s12"], ["R1"])], [0, DAY]
        ),
        solvers.Exam("E2", 1, [solvers.ExamSection("S2", ["s2"], ["R0"])], [DAY]),
        solvers.Exam("E3", 6, [solvers.ExamSection("S3", ["s12"], ["R1"])], [10 * DAY]),
    ]
    problem = solvers.ProblemData(exams, rooms)
    result = solvers.improve_slots(
        problem,
        [0, 1, 1, 2],
        solvers.LsParams(
            prob_1_move=0.0, prob_kempe=1.0, max_improvements=10, patience=100
        ),
        solvers.EvalParams(),
        base_seed=42,
    )
    assert result.schedule == [0, 1, 1, 2]
    assert_valid_schedule(problem, exams, result.schedule)


def test_local_search_kempe_operator_escapes_1_move_and_2_swap_dead_end():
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
    eval_params = solvers.EvalParams()

    # Neither 1-move nor 2-swap can improve [1, 0, 1, 2], so default LS (prob_kempe=0.0) stalls.
    stalled = solvers.improve_slots(
        problem,
        [1, 0, 1, 2],
        solvers.LsParams(
            prob_1_move=0.5, prob_kempe=0.0, max_improvements=10, patience=100
        ),
        eval_params,
        base_seed=42,
    )
    assert stalled.schedule == [1, 0, 1, 2]

    # With prob_kempe=1.0, Kempe chain moves {E0->0, E1->1, E2->0} strictly improving the penalty.
    improved = solvers.improve_slots(
        problem,
        [1, 0, 1, 2],
        solvers.LsParams(
            prob_1_move=0.0, prob_kempe=1.0, max_improvements=10, patience=100
        ),
        eval_params,
        base_seed=42,
    )
    assert improved.schedule == [0, 1, 0, 2]
    assert improved.penalty < stalled.penalty
    assert improved.penalty == pytest.approx(
        compute_exact_penalty(
            problem, exams, improved.schedule, eval_params.penalty_decay_base
        )
    )


def test_local_search_mixed_kempe_maintains_exact_penalty_and_determinism_on_large_problem(
    large_problem_data,
):
    exams, _, rooms, helper_params = large_problem_data
    problem = solvers.ProblemData(exams, rooms)
    initial = solvers.construct_slots(
        problem,
        solvers.ConstructionParams(candidate_list_size=2, max_retries=10),
        helper_params.eval,
        base_seed=55,
    )
    assert initial.found

    ls_params = solvers.LsParams(
        prob_1_move=0.3, prob_kempe=0.4, max_improvements=200, patience=500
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
    exams, _, rooms, hp = large_problem_data
    hp.aco.num_iters = 1

    problem = solvers.ProblemData(exams, rooms)
    result = solvers.solve_slots_aco(problem, hp.aco, hp.eval, base_seed=100)

    assert result.found
    assert isinstance(result.penalty, float)
    assert result.penalty >= 0.0
    assert result.iterations == 1


@pytest.mark.parametrize(
    "tau_bounds,alpha,beta",
    [
        ((2.0, 3.0), 1000.0, 1.0),
        ((0.01, 0.02), 200.0, 2.0),
        ((0.01, 0.02), 5.0, 200.0),
    ],
)
def test_aco_log_space_weights_handle_extreme_parameters(tau_bounds, alpha, beta):
    exams = [
        solvers.Exam("E0", 3, [solvers.ExamSection("S0", ["shared"], ["R0"])], [0]),
        solvers.Exam(
            "E1", 3, [solvers.ExamSection("S1", ["shared"], ["R0"])], [DAY, 30 * DAY]
        ),
    ]
    problem = solvers.ProblemData(exams, [solvers.Room("R0", 10)])
    aco = solvers.AcoParams()
    aco.num_ants = 10
    aco.num_iters = 3
    aco.set_tau_bounds(*tau_bounds)
    aco.alpha = alpha
    aco.beta = beta
    eval_p = solvers.EvalParams()

    result = solvers.solve_slots_aco(problem, aco, eval_p, base_seed=42)
    assert result.found
    assert isfinite(result.penalty)
    assert_valid_schedule(problem, exams, result.schedule)
    assert result.penalty == pytest.approx(
        compute_exact_penalty(
            problem, exams, result.schedule, eval_p.penalty_decay_base
        )
    )
    if beta >= 200.0:
        assert result.schedule == [0, 2]


def test_aco_log_space_weights_handle_inf_minus_inf_nan():
    exams = [
        solvers.Exam("E0", 3, [solvers.ExamSection("S0", ["shared"], ["R0"])], [0]),
        solvers.Exam(
            "E1", 3, [solvers.ExamSection("S1", ["shared"], ["R0"])], [DAY, 30 * DAY]
        ),
    ]
    problem = solvers.ProblemData(exams, [solvers.Room("R0", 10)])
    aco = solvers.AcoParams()
    aco.num_ants = 10
    aco.num_iters = 5
    aco.rho = 0.5
    aco.set_tau_bounds(0.5, 2.0)
    aco.alpha = 1e308
    aco.beta = 1e308
    eval_params = solvers.EvalParams()

    result = solvers.solve_slots_aco(problem, aco, eval_params, base_seed=42)
    assert result.found
    assert isfinite(result.penalty)
    assert_valid_schedule(problem, exams, result.schedule)
    assert result.penalty == pytest.approx(
        compute_exact_penalty(
            problem, exams, result.schedule, eval_params.penalty_decay_base
        )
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
    aco = solvers.AcoParams()
    aco.num_ants = 10
    aco.num_iters = 5
    eval_p = solvers.EvalParams()

    result = solvers.solve_slots_aco(problem, aco, eval_p, base_seed=7)
    assert result.found
    assert len(set(result.schedule)) == 3
    assert_valid_schedule(problem, exams, result.schedule)
    assert result.penalty == pytest.approx(
        compute_exact_penalty(
            problem, exams, result.schedule, eval_p.penalty_decay_base
        )
    )


def test_aco_respects_stage1_room_pool_capacity_even_when_penalty_favors_packing():
    # Two non-conflicting exams share only R0 (1 room) and have slots [0, DAY].
    # Placing them in the same slot gives 0 penalty, but Stage-1 pool capacity forces separation.
    exams = [
        solvers.Exam("E0", 3, [solvers.ExamSection("S0", ["a"], ["R0"])], [0, DAY]),
        solvers.Exam("E1", 3, [solvers.ExamSection("S1", ["b"], ["R0"])], [0, DAY]),
    ]
    problem = solvers.ProblemData(
        exams, [solvers.Room("R0", 10), solvers.Room("R1", 50)]
    )
    aco = _make_aco_params(num_iters=5, num_ants=4)

    result = solvers.solve_slots_aco(problem, aco, solvers.EvalParams(), base_seed=42)
    assert result.found
    assert len(set(result.schedule)) == 2
    assert_valid_schedule(problem, exams, result.schedule)


def test_scoring_handles_large_64bit_timestamp_gaps_without_overflow():
    far_past = -(10**12)
    far_future = 10**12
    exams = [
        solvers.Exam(
            "E0", 3, [solvers.ExamSection("S0", ["shared"], ["R0"])], [far_past]
        ),
        solvers.Exam(
            "E1", 3, [solvers.ExamSection("S1", ["shared"], ["R0"])], [far_future]
        ),
    ]
    problem = solvers.ProblemData(exams, [solvers.Room("R0", 10)])
    penalty = solvers.evaluate_schedule(problem, [0, 1], solvers.EvalParams())
    assert isfinite(penalty)
    assert penalty == pytest.approx(0.0)


@pytest.mark.parametrize("alpha,beta,rho", [(0.0, 2.0, 0.0), (2.0, 0.0, 1.0)])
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
        solvers.Exam(
            "E1", 3, [solvers.ExamSection("S1", ["s01"], codes)], [0, DAY, 3 * DAY]
        ),
        solvers.Exam(
            "E2", 3, [solvers.ExamSection("S2", ["s02"], codes)], [0, DAY, 3 * DAY]
        ),
    ]
    problem = solvers.ProblemData(exams, rooms)
    eval_p = solvers.EvalParams()
    aco_p = _make_aco_params(
        num_iters=3, num_ants=8, max_retries=1, alpha=alpha, beta=beta, rho=rho
    )

    first = solvers.solve_slots_aco(problem, aco_p, eval_p, base_seed=42)
    assert first.found
    assert_valid_schedule(problem, exams, first.schedule)

    ls_first = solvers.improve_slots(
        problem, first.schedule, solvers.LsParams(), eval_p, base_seed=42
    )
    ls_second = solvers.improve_slots(
        problem, first.schedule, solvers.LsParams(), eval_p, base_seed=42
    )
    assert (
        ls_first.schedule == ls_second.schedule
        and ls_first.penalty == ls_second.penalty
    )
    assert ls_first.penalty <= first.penalty + 1e-12
    assert_valid_schedule(problem, exams, ls_first.schedule)


# --- Local Search ---


def test_local_search_1_move_improves_schedule_and_matches_exact_penalty():
    exams = [
        solvers.Exam("E0", 3, [solvers.ExamSection("S0", ["shared"], ["R0"])], [0]),
        solvers.Exam(
            "E1", 4, [solvers.ExamSection("S1", ["shared"], ["R0"])], [DAY, 10 * DAY]
        ),
    ]
    problem = solvers.ProblemData(exams, [solvers.Room("R0", 10)])
    ls = solvers.LsParams()
    ls.prob_1_move = 1.0
    ls.max_improvements = 10
    ls.patience = 100
    eval_p = solvers.EvalParams()

    improved = solvers.improve_slots(problem, [0, 1], ls, eval_p, base_seed=42)
    assert improved.found
    assert improved.schedule == [0, 2]
    assert_valid_schedule(problem, exams, improved.schedule)
    assert improved.penalty == pytest.approx(
        compute_exact_penalty(
            problem, exams, improved.schedule, eval_p.penalty_decay_base
        )
    )


def test_local_search_2_swap_improves_conflicting_exams():
    rooms = [solvers.Room("R0", 10), solvers.Room("R1", 10)]
    codes = ["R0", "R1"]
    exams = [
        solvers.Exam(
            "E0", 10, [solvers.ExamSection("S0", ["s01", "s02"], codes)], [0, 9 * DAY]
        ),
        solvers.Exam("E1", 10, [solvers.ExamSection("S1", ["s01"], codes)], [10 * DAY]),
        solvers.Exam(
            "E2", 1, [solvers.ExamSection("S2", ["s02"], codes)], [0, 9 * DAY]
        ),
    ]
    problem = solvers.ProblemData(exams, rooms)
    ls = solvers.LsParams()
    ls.prob_1_move = 0.0
    ls.max_improvements = 10
    ls.patience = 200
    eval_p = solvers.EvalParams()

    initial_penalty = compute_exact_penalty(
        problem, exams, [1, 2, 0], eval_p.penalty_decay_base
    )
    improved = solvers.improve_slots(problem, [1, 2, 0], ls, eval_p, base_seed=42)

    assert improved.found
    assert improved.schedule == [0, 2, 1]
    assert improved.penalty < initial_penalty
    assert_valid_schedule(problem, exams, improved.schedule)
    assert improved.penalty == pytest.approx(
        compute_exact_penalty(
            problem, exams, improved.schedule, eval_p.penalty_decay_base
        )
    )


def test_local_search_2_swap_improves_non_conflicting_exams():
    rooms = [solvers.Room("R0", 10), solvers.Room("R1", 10)]
    codes = ["R0", "R1"]
    exams = [
        solvers.Exam("E0", 1, [solvers.ExamSection("S0", ["s1", "s2"], codes)], [0]),
        solvers.Exam(
            "E1", 10, [solvers.ExamSection("S1", ["s1"], codes)], [DAY, 10 * DAY]
        ),
        solvers.Exam(
            "E2", 1, [solvers.ExamSection("S2", ["s2"], codes)], [DAY, 10 * DAY]
        ),
    ]
    problem = solvers.ProblemData(exams, rooms)
    ls = solvers.LsParams()
    ls.prob_1_move = 0.0
    ls.max_improvements = 10
    ls.patience = 200
    eval_p = solvers.EvalParams()

    improved = solvers.improve_slots(problem, [0, 1, 2], ls, eval_p, base_seed=42)
    assert improved.found
    assert improved.schedule == [0, 2, 1]
    assert_valid_schedule(problem, exams, improved.schedule)
    assert improved.penalty == pytest.approx(
        compute_exact_penalty(
            problem, exams, improved.schedule, eval_p.penalty_decay_base
        )
    )


def test_local_search_respects_stage1_capacity_in_moves_and_swaps():
    # Move test: E0 (slot 0, 3 students) conflicts with E_anchor (slot 1), so moving E0 to slot 2
    # would reduce penalty, except slot 2 already holds E_cap (3 students) and R0 has 4 seats.
    rooms = [solvers.Room("R0", 4)]
    exams_move = [
        solvers.Exam(
            "E_ANCHOR", 4, [solvers.ExamSection("SA", ["s_anc"], ["R0"])], [0]
        ),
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
    ls_move = solvers.LsParams()
    ls_move.prob_1_move = 1.0
    ls_move.max_improvements = 20
    ls_move.patience = 100
    res_move = solvers.improve_slots(
        p_move, [0, 1, 2], ls_move, solvers.EvalParams(), base_seed=42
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
        solvers.Exam(
            "E0", 5, [solvers.ExamSection("S0", ["s0", "x0"], ["R0"])], [0, 9 * DAY]
        ),
        solvers.Exam(
            "E1", 1, [solvers.ExamSection("S1", ["s1", "x1"], ["R1"])], [0, 9 * DAY]
        ),
        solvers.Exam(
            "E2", 1, [solvers.ExamSection("S2", ["c0", "c1"], ["R0"])], [9 * DAY]
        ),
    ]
    p_swap = solvers.ProblemData(exams_swap, rooms_swap)
    ls_swap = solvers.LsParams()
    ls_swap.prob_1_move = 0.0
    ls_swap.max_improvements = 20
    ls_swap.patience = 200
    res_swap = solvers.improve_slots(
        p_swap, [2, 0, 1, 1], ls_swap, solvers.EvalParams(), base_seed=42
    )
    assert res_swap.schedule == [2, 0, 1, 1]
    assert_valid_schedule(p_swap, exams_swap, res_swap.schedule)


@pytest.mark.parametrize("prob_1_move", [1.0, 0.0])
def test_local_search_rejects_flat_zero_delta_moves(prob_1_move):
    exams = [
        solvers.Exam(
            "E0", 3, [solvers.ExamSection("S0", ["a"], ["R0", "R1"])], [0, DAY]
        ),
        solvers.Exam(
            "E1", 3, [solvers.ExamSection("S1", ["b"], ["R0", "R1"])], [0, DAY]
        ),
    ]
    problem = solvers.ProblemData(
        exams, [solvers.Room("R0", 10), solvers.Room("R1", 10)]
    )
    ls = solvers.LsParams()
    ls.prob_1_move = prob_1_move
    ls.max_improvements = 20
    ls.patience = 50
    eval_p = solvers.EvalParams()

    improved = solvers.improve_slots(problem, [0, 1], ls, eval_p, base_seed=123)
    assert improved.schedule == [0, 1]
    assert improved.penalty == 0.0


def test_local_search_maintains_exact_penalty_and_determinism_on_large_problem(
    large_problem_data,
):
    exams, _, rooms, hp = large_problem_data
    hp.aco.num_ants = 20
    hp.aco.num_iters = 2
    hp.ls.prob_1_move = 0.5
    hp.ls.max_improvements = 200
    hp.ls.patience = 500

    problem = solvers.ProblemData(exams, rooms)
    initial = solvers.solve_slots_aco(problem, hp.aco, hp.eval, base_seed=77)
    assert initial.found

    improved = solvers.improve_slots(
        problem, initial.schedule, hp.ls, hp.eval, base_seed=88
    )
    assert improved.found
    assert improved.penalty <= initial.penalty + 1e-12
    assert len(improved.history) >= 1
    assert improved.history[0].penalty == pytest.approx(initial.penalty)
    assert improved.history[-1].penalty == pytest.approx(improved.penalty)
    assert_valid_schedule(problem, exams, improved.schedule)
    assert improved.penalty == pytest.approx(
        compute_exact_penalty(
            problem, exams, improved.schedule, hp.eval.penalty_decay_base
        )
    )

    repeated = solvers.improve_slots(
        problem, initial.schedule, hp.ls, hp.eval, base_seed=88
    )
    assert repeated.schedule == improved.schedule
    assert repeated.penalty == improved.penalty
    assert repeated.iterations == improved.iterations


def test_local_search_2_swap_rejects_swaps_violating_third_party_conflicts_or_feasibility():
    rooms = [solvers.Room("R0", 10), solvers.Room("R1", 10)]
    codes = ["R0", "R1"]
    exams_conflict = [
        solvers.Exam(
            "E0", 10, [solvers.ExamSection("S0", ["s02", "s03"], codes)], [0, 9 * DAY]
        ),
        solvers.Exam(
            "E1", 1, [solvers.ExamSection("S1", ["s1_only"], codes)], [0, 9 * DAY]
        ),
        solvers.Exam("E2", 1, [solvers.ExamSection("S2", ["s02"], codes)], [9 * DAY]),
        solvers.Exam("E3", 10, [solvers.ExamSection("S3", ["s03"], codes)], [DAY]),
    ]
    problem_conflict = solvers.ProblemData(exams_conflict, rooms)
    ls = solvers.LsParams()
    ls.prob_1_move = 0.0
    ls.max_improvements = 10
    ls.patience = 200
    eval_p = solvers.EvalParams()

    res_conflict = solvers.improve_slots(
        problem_conflict, [0, 2, 2, 1], ls, eval_p, base_seed=42
    )
    assert res_conflict.schedule == [0, 2, 2, 1]
    assert_valid_schedule(problem_conflict, exams_conflict, res_conflict.schedule)

    exams_infeasible = [
        solvers.Exam(
            "E0", 10, [solvers.ExamSection("S0", ["s03"], codes)], [0, 9 * DAY]
        ),
        solvers.Exam(
            "E1", 1, [solvers.ExamSection("S1", ["s1_only"], codes)], [9 * DAY]
        ),
        solvers.Exam("E3", 10, [solvers.ExamSection("S3", ["s03"], codes)], [DAY]),
    ]
    problem_infeasible = solvers.ProblemData(exams_infeasible, rooms)
    res_infeasible = solvers.improve_slots(
        problem_infeasible, [0, 2, 1], ls, eval_p, base_seed=42
    )
    assert res_infeasible.schedule == [0, 2, 1]
    assert_valid_schedule(problem_infeasible, exams_infeasible, res_infeasible.schedule)


def test_local_search_respects_budget_limits_and_single_exam_swap_edge_case():
    rooms = [solvers.Room("R0", 10), solvers.Room("R1", 10)]
    codes = ["R0", "R1"]
    exams = [
        solvers.Exam("E0", 3, [solvers.ExamSection("S0", ["a"], codes)], [0]),
        solvers.Exam(
            "E1", 3, [solvers.ExamSection("S1", ["a"], codes)], [DAY, 10 * DAY]
        ),
        solvers.Exam("E2", 3, [solvers.ExamSection("S2", ["b"], codes)], [0]),
        solvers.Exam(
            "E3", 3, [solvers.ExamSection("S3", ["b"], codes)], [DAY, 10 * DAY]
        ),
    ]
    problem = solvers.ProblemData(exams, rooms)
    eval_p = solvers.EvalParams()

    ls_zero = solvers.LsParams()
    ls_zero.max_improvements = 0
    res_zero = solvers.improve_slots(
        problem, [0, 1, 0, 1], ls_zero, eval_p, base_seed=1
    )
    assert res_zero.schedule == [0, 1, 0, 1]
    assert res_zero.penalty == pytest.approx(
        compute_exact_penalty(problem, exams, [0, 1, 0, 1], eval_p.penalty_decay_base)
    )

    ls_one = solvers.LsParams()
    ls_one.prob_1_move = 1.0
    ls_one.max_improvements = 1
    ls_one.patience = 200
    res_one = solvers.improve_slots(problem, [0, 1, 0, 1], ls_one, eval_p, base_seed=1)
    changed = sum(a != b for a, b in zip([0, 1, 0, 1], res_one.schedule))
    assert changed == 1
    assert res_one.penalty == pytest.approx(
        compute_exact_penalty(
            problem, exams, res_one.schedule, eval_p.penalty_decay_base
        )
    )

    single = solvers.ProblemData(
        [solvers.Exam("ONLY", 3, [solvers.ExamSection("S0", ["x"], ["R0"])], [0, DAY])],
        [solvers.Room("R0", 10)],
    )
    ls_swap = solvers.LsParams()
    ls_swap.prob_1_move = 0.0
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
    hp.aco.num_iters = 2
    initial = solvers.solve_slots_aco(problem, hp.aco, hp.eval, base_seed=17)
    assert initial.found

    ls_long = solvers.LsParams()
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
    eval_p = solvers.EvalParams()

    aco_p = _make_aco_params(num_iters=1, num_ants=2)
    aco_res = solvers.solve_slots_aco(problem, aco_p, eval_p, base_seed=1)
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
    ls = solvers.LsParams()
    ls.prob_1_move = 1.0
    ls.max_improvements = 10
    ls.patience = 100

    slow_decay = solvers.EvalParams()
    slow_decay.penalty_decay_base = 1.5
    res_slow = solvers.improve_slots(problem, [0, 2, 3], ls, slow_decay, base_seed=42)
    assert res_slow.schedule == [0, 1, 3]
    assert res_slow.penalty == pytest.approx(56.0 / 9.0)

    fast_decay = solvers.EvalParams()
    fast_decay.penalty_decay_base = 4.0
    res_fast = solvers.improve_slots(problem, [0, 1, 3], ls, fast_decay, base_seed=42)
    assert res_fast.schedule == [0, 2, 3]
    assert res_fast.penalty == pytest.approx(1.0)


def test_zero_conflict_exams_with_disjoint_windows_score_zero_penalty():
    exams = [
        solvers.Exam("E0", 3, [solvers.ExamSection("S0", ["a"], ["R0"])], [-2 * DAY]),
        solvers.Exam("E1", 2, [solvers.ExamSection("S1", ["b"], ["R0"])], [0]),
        solvers.Exam(
            "E2", 4, [solvers.ExamSection("S2", ["c"], ["R0"])], [DAY, 2 * DAY]
        ),
        solvers.Exam("E3", 1, [solvers.ExamSection("S3", ["d"], ["R0"])], [5 * DAY]),
    ]
    problem = solvers.ProblemData(exams, [solvers.Room("R0", 10)])
    eval_p = solvers.EvalParams()
    aco_p = _make_aco_params(num_iters=2, num_ants=4)

    aco_res = solvers.solve_slots_aco(problem, aco_p, eval_p, base_seed=7)
    assert aco_res.found
    assert aco_res.penalty == 0.0
    assert_valid_schedule(problem, exams, aco_res.schedule)

    ls_res = solvers.improve_slots(
        problem, aco_res.schedule, solvers.LsParams(), eval_p, base_seed=7
    )
    assert ls_res.found
    assert ls_res.penalty == 0.0
    assert_valid_schedule(problem, exams, ls_res.schedule)


def test_local_search_patience_zero_performs_no_improvements():
    exams = [
        solvers.Exam("E0", 3, [solvers.ExamSection("S0", ["shared"], ["R0"])], [0]),
        solvers.Exam(
            "E1", 3, [solvers.ExamSection("S1", ["shared"], ["R0"])], [DAY, 10 * DAY]
        ),
    ]
    problem = solvers.ProblemData(exams, [solvers.Room("R0", 10)])
    ls = solvers.LsParams()
    ls.prob_1_move = 1.0
    ls.max_improvements = 10
    ls.patience = 0
    eval_p = solvers.EvalParams()

    res = solvers.improve_slots(problem, [0, 1], ls, eval_p, base_seed=42)
    assert res.schedule == [0, 1]
    assert res.penalty == pytest.approx(3.0)


# --- Tabu Search (improve_slots_tabu) behavioral seam ---


def test_improve_slots_tabu_rejects_invalid_schedule():
    exams = [
        solvers.Exam(
            "E0", 2, [solvers.ExamSection("S0", ["shared"], ["R0"])], [0, DAY]
        ),
        solvers.Exam(
            "E1", 2, [solvers.ExamSection("S1", ["shared"], ["R0"])], [0, DAY]
        ),
    ]
    problem = solvers.ProblemData(exams, [solvers.Room("R0", 10)])
    tabu_params = solvers.TabuParams(num_iters=2)
    eval_params = solvers.EvalParams()

    for bad_schedule in ([], [0], [0, 0], [0, 2]):
        with pytest.raises(ValueError):
            solvers.improve_slots_tabu(problem, bad_schedule, tabu_params, eval_params)


def test_improve_slots_tabu_zero_iterations_returns_initial_schedule():
    exam = solvers.Exam("E0", 3, [solvers.ExamSection("S0", ["a"], ["R0"])], [0])
    problem = solvers.ProblemData([exam], [solvers.Room("R0", 10)])

    result = solvers.improve_slots_tabu(
        problem, [0], solvers.TabuParams(num_iters=0), solvers.EvalParams()
    )

    assert result.found
    assert result.iterations == 0
    assert result.schedule == [0]
    assert len(result.history) == 1


def test_improve_slots_tabu_improves_suboptimal_schedule(large_problem_data):
    exams, _, rooms, helper_params = large_problem_data
    problem = solvers.ProblemData(exams, rooms)
    construction = solvers.construct_slots(
        problem, solvers.ConstructionParams(), helper_params.eval, base_seed=11
    )
    assert construction.found

    tabu_params = solvers.TabuParams(num_iters=40, candidate_list_size=32)
    improved = solvers.improve_slots_tabu(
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
        solvers.Exam(
            "E0", 1, [solvers.ExamSection("S0", [*shared_01, "s10"], ["R0"])], [0]
        ),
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
    eval_params = solvers.EvalParams()
    initial_schedule = [0, 1, 3]

    greedy_params = solvers.LsParams(
        prob_1_move=1.0, prob_kempe=0.0, max_improvements=20, patience=100
    )
    greedy_result = solvers.improve_slots(
        problem, initial_schedule, greedy_params, eval_params, base_seed=42
    )
    assert greedy_result.schedule == initial_schedule

    tabu_params = solvers.TabuParams(
        num_iters=5,
        min_tenure=2,
        max_tenure=2,
        candidate_list_size=0,
        prob_1_move=1.0,
        prob_kempe=0.0,
    )
    tabu_result = solvers.improve_slots_tabu(
        problem, initial_schedule, tabu_params, eval_params, base_seed=42
    )
    assert tabu_result.found
    assert tabu_result.schedule == [0, 3, 2]
    assert tabu_result.penalty < greedy_result.penalty
    expected = compute_exact_penalty(
        problem, exams, [0, 3, 2], eval_params.penalty_decay_base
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
    eval_params = solvers.EvalParams()

    tabu_params = solvers.TabuParams(
        num_iters=5,
        min_tenure=20,
        max_tenure=20,
        candidate_list_size=0,
        prob_1_move=1.0,
        prob_kempe=0.0,
    )
    result = solvers.improve_slots_tabu(
        problem, [0, 1, 3], tabu_params, eval_params, base_seed=42
    )
    assert result.found
    assert result.schedule == [0, 3, 1]
    expected = compute_exact_penalty(
        problem, exams, [0, 3, 1], eval_params.penalty_decay_base
    )
    assert result.penalty == pytest.approx(expected)


def test_improve_slots_tabu_two_swap_and_kempe_neighborhoods():
    rooms = [solvers.Room("R0", 10)]
    e0_students = [f"a{index}" for index in range(6)]
    e1_students = [f"b{index}" for index in range(6)]
    exams_swap = [
        solvers.Exam(
            "E0", 2, [solvers.ExamSection("S0", e0_students, ["R0"])], [0, DAY]
        ),
        solvers.Exam(
            "E1", 2, [solvers.ExamSection("S1", e1_students, ["R0"])], [0, DAY]
        ),
        solvers.Exam(
            "E2", 2, [solvers.ExamSection("S2", e0_students[:2], ["R0"])], [5 * DAY]
        ),
    ]
    problem_swap = solvers.ProblemData(exams_swap, rooms)
    eval_params = solvers.EvalParams()

    swap_only = solvers.TabuParams(
        num_iters=10,
        min_tenure=2,
        max_tenure=3,
        candidate_list_size=16,
        prob_1_move=0.0,
        prob_kempe=0.0,
    )
    swap_result = solvers.improve_slots_tabu(
        problem_swap, [1, 0, 2], swap_only, eval_params, base_seed=7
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
        solvers.Exam(
            "E1", 2, [solvers.ExamSection("S1", ["bridge"], ["R0"])], [0, DAY]
        ),
        solvers.Exam(
            "E2", 2, [solvers.ExamSection("S2", ["c0", "c1"], ["R0"])], [5 * DAY]
        ),
    ]
    problem_kempe = solvers.ProblemData(exams_kempe, [solvers.Room("R0", 20)])
    kempe_only = solvers.TabuParams(
        num_iters=10,
        min_tenure=2,
        max_tenure=3,
        candidate_list_size=16,
        prob_1_move=0.0,
        prob_kempe=1.0,
    )
    kempe_result = solvers.improve_slots_tabu(
        problem_kempe, [1, 0, 2], kempe_only, eval_params, base_seed=7
    )
    assert kempe_result.found
    assert kempe_result.schedule == [0, 1, 2]
    assert_valid_schedule(problem_kempe, exams_kempe, kempe_result.schedule)


def test_random_1_move_and_kempe_sampling_exclude_current_slot():
    # 1-move: E0(0) and E1(1) conflict, with feasible [0, DAY, 10*DAY]. Each exam has two
    # conflict-free slots (current slot and slot 2); excluding current guarantees improvement
    # in 1 step even with patience=1.
    move_exams = [
        solvers.Exam(
            "E0", 3, [solvers.ExamSection("S0", ["shared"], ["R0"])], [0, DAY, 10 * DAY]
        ),
        solvers.Exam(
            "E1", 3, [solvers.ExamSection("S1", ["shared"], ["R0"])], [0, DAY, 10 * DAY]
        ),
    ]
    move_problem = solvers.ProblemData(move_exams, [solvers.Room("R0", 10)])
    eval_params = solvers.EvalParams()
    ls_params = solvers.LsParams(
        prob_1_move=1.0, prob_kempe=0.0, max_improvements=1, patience=1
    )

    for seed in range(20):
        result = solvers.improve_slots(
            move_problem, [0, 1], ls_params, eval_params, base_seed=seed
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
        solvers.Exam(
            "E0", 3, [solvers.ExamSection("S0", ["bridge"], ["R0", "R1"])], [0, DAY]
        ),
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
    kempe_params = solvers.LsParams(
        prob_1_move=0.0, prob_kempe=1.0, max_improvements=1, patience=1
    )

    for seed in range(20):
        result = solvers.improve_slots(
            kempe_problem, [2, 1, 0], kempe_params, eval_params, base_seed=seed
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
        problem, solvers.ConstructionParams(), helper_params.eval, base_seed=23
    )
    assert construction.found

    tabu_params = solvers.TabuParams(
        num_iters=25, candidate_list_size=32, prob_1_move=0.0, prob_kempe=1.0
    )
    first = solvers.improve_slots_tabu(
        problem, construction.schedule, tabu_params, helper_params.eval, base_seed=91
    )
    second = solvers.improve_slots_tabu(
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
    eval_params = solvers.EvalParams()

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
        solvers.LsParams(prob_1_move=1.0, max_improvements=1, patience=100),
        eval_params,
        budget=solvers.SearchBudget(time_limit=0.005),
        base_seed=1,
        callback=sleep_over_budget,
    )
    assert finished.schedule == [0, 2]
    assert not finished.stopped_early

    two_pairs = solvers.ProblemData(
        [
            solvers.Exam(
                "E0", 3, [solvers.ExamSection("S0", ["a"], ["R0", "R1"])], [0]
            ),
            solvers.Exam(
                "E1",
                3,
                [solvers.ExamSection("S1", ["a"], ["R0", "R1"])],
                [DAY, 10 * DAY],
            ),
            solvers.Exam(
                "E2", 3, [solvers.ExamSection("S2", ["b"], ["R0", "R1"])], [0]
            ),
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
        solvers.LsParams(prob_1_move=1.0, max_improvements=2, patience=100),
        eval_params,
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
    aco_params = solvers.AcoParams(
        num_iters=10, num_ants=8, max_retries=50_000, num_workers=num_workers
    )
    result = solvers.solve_slots_aco(
        infeasible,
        aco_params,
        solvers.EvalParams(),
        budget=solvers.SearchBudget(time_limit=0.01),
        base_seed=42,
    )
    assert not result.found
    assert result.stopped_early
    assert result.iterations == 0
    assert result.elapsed_seconds < 0.25


def test_time_bounded_none_caps_across_all_slot_solvers(large_problem_data):
    exams, _, rooms, helper_params = large_problem_data
    problem = solvers.ProblemData(exams, rooms)
    budget = solvers.SearchBudget(time_limit=0.015)

    constructed = solvers.construct_slots(
        problem,
        solvers.ConstructionParams(max_retries=None),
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
        solvers.ConstructionParams(max_retries=None),
        helper_params.eval,
        budget=solvers.SearchBudget(time_limit=0.005),
        base_seed=17,
    )
    assert not unbounded_infeasible.found
    assert unbounded_infeasible.stopped_early

    aco_res = solvers.solve_slots_aco(
        problem,
        solvers.AcoParams(num_iters=None, num_ants=6, num_workers=1),
        helper_params.eval,
        budget=budget,
        base_seed=17,
    )
    assert aco_res.found
    assert aco_res.stopped_early
    assert_valid_schedule(problem, exams, aco_res.schedule)

    ls_res = solvers.improve_slots(
        problem,
        constructed.schedule,
        solvers.LsParams(max_improvements=None, patience=None),
        helper_params.eval,
        budget=budget,
        base_seed=17,
    )
    assert ls_res.found
    assert ls_res.stopped_early
    assert_valid_schedule(problem, exams, ls_res.schedule)

    tabu_res = solvers.improve_slots_tabu(
        problem,
        constructed.schedule,
        solvers.TabuParams(num_iters=None, candidate_list_size=16),
        helper_params.eval,
        budget=budget,
        base_seed=17,
    )
    assert tabu_res.found
    assert tabu_res.stopped_early
    assert_valid_schedule(problem, exams, tabu_res.schedule)

    callback_only_iters = []

    def cancel_tabu(iteration: int, _elapsed: float, _penalty: float) -> bool:
        callback_only_iters.append(iteration)
        return False

    tabu_callback = solvers.improve_slots_tabu(
        problem,
        constructed.schedule,
        solvers.TabuParams(num_iters=None, candidate_list_size=8),
        helper_params.eval,
        base_seed=17,
        callback=cancel_tabu,
    )
    assert tabu_callback.stopped_early
    assert len(callback_only_iters) == 1


def test_trajectory_improvers_throttle_progress_callbacks():
    optimal_problem = solvers.ProblemData(
        [
            solvers.Exam(
                "E0", 3, [solvers.ExamSection("S0", ["a"], ["R0", "R1"])], [0]
            ),
            solvers.Exam(
                "E1", 3, [solvers.ExamSection("S1", ["b"], ["R0", "R1"])], [DAY]
            ),
        ],
        [solvers.Room("R0", 10), solvers.Room("R1", 10)],
    )
    eval_params = solvers.EvalParams()

    tabu_callbacks = []
    solvers.improve_slots_tabu(
        optimal_problem,
        [0, 1],
        solvers.TabuParams(num_iters=300, candidate_list_size=4),
        eval_params,
        base_seed=7,
        callback=lambda iteration, _elapsed, _penalty: tabu_callbacks.append(iteration),
    )
    assert tabu_callbacks == [64, 128, 192, 256]

    ls_callbacks = []
    solvers.improve_slots(
        optimal_problem,
        [0, 1],
        solvers.LsParams(max_improvements=10, patience=2500),
        eval_params,
        base_seed=7,
        callback=lambda iteration, _elapsed, _penalty: ls_callbacks.append(iteration),
    )
    assert ls_callbacks == [1024, 2048]


def test_construct_slots_greedy_fast_path_is_deterministic_on_large_problem(
    large_problem_data,
):
    exams, _, rooms, helper_params = large_problem_data
    problem = solvers.ProblemData(exams, rooms)
    params = solvers.ConstructionParams(candidate_list_size=1, max_retries=10)

    first = solvers.construct_slots(problem, params, helper_params.eval, base_seed=31)
    second = solvers.construct_slots(problem, params, helper_params.eval, base_seed=31)

    assert first.found and second.found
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

    result = solvers.solve_slots_aco(
        problem,
        solvers.AcoParams(num_iters=400, num_ants=48, num_workers=1),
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
        solvers.Exam(
            "E1", 2, [solvers.ExamSection("S1", ["shared"], ["R0"])], [DAY, 5 * DAY]
        ),
    ]
    problem = solvers.ProblemData(exams, rooms)
    int_max = (2**31) - 1
    tabu_params = solvers.TabuParams(
        num_iters=5, min_tenure=int_max, max_tenure=int_max, candidate_list_size=0
    )

    result = solvers.improve_slots_tabu(
        problem, [0, 1], tabu_params, solvers.EvalParams(), base_seed=42
    )
    assert result.found
    assert result.schedule == [0, 2]
    assert result.iterations == 5


def test_local_search_systematic_reaches_local_optimum_and_terminates_without_patience():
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

    # Systematic mode with patience=None and no time_limit terminates cleanly at a local optimum.
    result = solvers.improve_slots(
        problem,
        [1, 0, 1, 2],
        solvers.LsParams(
            prob_1_move=1.0,
            prob_kempe=0.0,
            max_improvements=None,
            patience=None,
            systematic=True,
        ),
        evaluation_params,
        base_seed=42,
    )
    assert result.found
    assert not result.stopped_early
    assert result.schedule == [1, 0, 1, 2]

    # Enabling prob_kempe > 0 in systematic mode escapes the 1-move dead-end via Kempe pass.
    escaped = solvers.improve_slots(
        problem,
        [1, 0, 1, 2],
        solvers.LsParams(
            prob_1_move=0.5,
            prob_kempe=0.5,
            max_improvements=None,
            patience=None,
            systematic=True,
        ),
        evaluation_params,
        base_seed=42,
    )
    assert escaped.found
    assert not escaped.stopped_early
    assert escaped.schedule == [0, 1, 0, 2]
    assert escaped.penalty < result.penalty
    assert_valid_schedule(problem, exams, escaped.schedule)


def test_tabu_diversification_and_full_kempe_chain_tabu_enforcement(large_problem_data):
    exams, _, rooms, helper_params = large_problem_data
    problem = solvers.ProblemData(exams, rooms)
    initial = solvers.construct_slots(
        problem,
        solvers.ConstructionParams(candidate_list_size=3, max_retries=20),
        helper_params.eval,
        base_seed=19,
    )
    assert initial.found

    params = solvers.TabuParams(
        num_iters=60,
        min_tenure=5,
        max_tenure=10,
        candidate_list_size=32,
        prob_1_move=0.5,
        prob_kempe=0.3,
        diversification_patience=15,
    )
    first = solvers.improve_slots_tabu(
        problem, initial.schedule, params, helper_params.eval, base_seed=77
    )
    second = solvers.improve_slots_tabu(
        problem, initial.schedule, params, helper_params.eval, base_seed=77
    )
    assert first.found
    assert first.iterations == 60
    assert first.schedule == second.schedule
    assert first.penalty == second.penalty
    assert first.penalty <= initial.penalty + 1e-12
    assert_valid_schedule(problem, exams, first.schedule)
    assert first.penalty == pytest.approx(
        compute_exact_penalty(
            problem, exams, first.schedule, helper_params.eval.penalty_decay_base
        )
    )


def test_aco_incumbent_stagnation_reset_and_hybrid_local_search(large_problem_data):
    exams, _, rooms, helper_params = large_problem_data
    problem = solvers.ProblemData(exams, rooms)

    pure_params = solvers.AcoParams(num_iters=4, num_ants=8, num_workers=1)
    hybrid_params = solvers.AcoParams(
        num_iters=4,
        num_ants=8,
        num_workers=1,
        incumbent_prob=0.5,
        stagnation_limit=2,
        local_search_steps=100,
    )
    pure = solvers.solve_slots_aco(
        problem, pure_params, helper_params.eval, base_seed=42
    )
    hybrid_first = solvers.solve_slots_aco(
        problem, hybrid_params, helper_params.eval, base_seed=42
    )
    hybrid_second = solvers.solve_slots_aco(
        problem, hybrid_params, helper_params.eval, base_seed=42
    )

    assert pure.found and hybrid_first.found
    assert hybrid_first.schedule == hybrid_second.schedule
    assert hybrid_first.penalty == hybrid_second.penalty
    assert hybrid_first.penalty <= pure.penalty + 1e-12
    assert_valid_schedule(problem, exams, hybrid_first.schedule)
    assert hybrid_first.penalty == pytest.approx(
        compute_exact_penalty(
            problem, exams, hybrid_first.schedule, helper_params.eval.penalty_decay_base
        )
    )


def test_local_search_systematic_supports_pure_2_swap_mode():
    rooms = [solvers.Room("R0", 10), solvers.Room("R1", 10)]
    codes = ["R0", "R1"]
    exams = [
        solvers.Exam(
            "E0", 10, [solvers.ExamSection("S0", ["s01", "s02"], codes)], [0, 9 * DAY]
        ),
        solvers.Exam("E1", 10, [solvers.ExamSection("S1", ["s01"], codes)], [10 * DAY]),
        solvers.Exam(
            "E2", 1, [solvers.ExamSection("S2", ["s02"], codes)], [0, 9 * DAY]
        ),
    ]
    problem = solvers.ProblemData(exams, rooms)
    evaluation_params = solvers.EvalParams()

    result = solvers.improve_slots(
        problem,
        [1, 2, 0],
        solvers.LsParams(
            prob_1_move=0.0,
            prob_kempe=0.0,
            max_improvements=None,
            patience=None,
            systematic=True,
        ),
        evaluation_params,
        base_seed=42,
    )
    assert result.found
    assert not result.stopped_early
    assert result.schedule == [0, 2, 1]
    assert_valid_schedule(problem, exams, result.schedule)


def test_tabu_reactive_tenure_delta_table_and_disabled_kempe_diversification(
    large_problem_data,
):
    exams, _, rooms, helper_params = large_problem_data
    problem = solvers.ProblemData(exams, rooms)
    initial = solvers.construct_slots(
        problem,
        solvers.ConstructionParams(candidate_list_size=3, max_retries=20),
        helper_params.eval,
        base_seed=19,
    )
    assert initial.found

    # Exhaustive 1-move uses the O(1) incremental delta table and reactive tenure.
    exhaustive_params = solvers.TabuParams(
        num_iters=30,
        min_tenure=4,
        max_tenure=8,
        candidate_list_size=0,
        prob_1_move=1.0,
        prob_kempe=0.0,
        diversification_patience=10,
        reactive_tenure=True,
        guided_prob=0.5,
    )
    first = solvers.improve_slots_tabu(
        problem, initial.schedule, exhaustive_params, helper_params.eval, base_seed=42
    )
    second = solvers.improve_slots_tabu(
        problem, initial.schedule, exhaustive_params, helper_params.eval, base_seed=42
    )
    assert first.found
    assert first.iterations == 30
    assert first.schedule == second.schedule
    assert first.penalty == second.penalty
    assert first.penalty <= initial.penalty + 1e-12
    assert_valid_schedule(problem, exams, first.schedule)
    assert first.penalty == pytest.approx(
        compute_exact_penalty(
            problem, exams, first.schedule, helper_params.eval.penalty_decay_base
        )
    )


def test_local_search_systematic_reaches_kempe_pass_with_more_than_100_exams():
    # 105 isolated exams that cannot improve via 1-move + 4-exam Kempe chain dead-end.
    rooms = [solvers.Room(f"R{index}", 10) for index in range(110)]
    codes = [room.code for room in rooms]
    exams = [
        solvers.Exam(f"PAD{index}", 1, [solvers.ExamSection(f"PS{index}", [f"p{index}"], codes)], [0])
        for index in range(105)
    ]
    exams.extend(
        [
            solvers.Exam("E0", 2, [solvers.ExamSection("S0", ["s01"], codes)], [0, DAY]),
            solvers.Exam(
                "E1", 2, [solvers.ExamSection("S1", ["s01", "s12"], codes)], [0, DAY]
            ),
            solvers.Exam(
                "E2", 2, [solvers.ExamSection("S2", ["s12", "s23"], codes)], [0, DAY]
            ),
            solvers.Exam("E3", 2, [solvers.ExamSection("S3", ["s23"], codes)], [10 * DAY]),
        ]
    )
    problem = solvers.ProblemData(exams, rooms)
    evaluation_params = solvers.EvalParams(penalty_decay_base=2.0)
    initial_schedule = [0] * 105 + [1, 0, 1, 2]

    # Default patience=100 must NOT abort systematic mode before reaching the Kempe pass.
    result = solvers.improve_slots(
        problem,
        initial_schedule,
        solvers.LsParams(
            prob_1_move=0.5,
            prob_kempe=0.5,
            max_improvements=None,
            systematic=True,
        ),
        evaluation_params,
        base_seed=42,
    )
    assert result.found
    assert not result.stopped_early
    assert result.schedule[105:] == [0, 1, 0, 2]
    assert_valid_schedule(problem, exams, result.schedule)


def test_tabu_all_tabu_fallback_and_delta_table_rebuild():
    # Two-slot single-exam problem forces all-tabu fallback on consecutive exhaustive steps,
    # and running >4096 steps exercises the periodic O(1) delta-table rebuild.
    rooms = [solvers.Room("R0", 10)]
    exams = [
        solvers.Exam("E0", 2, [solvers.ExamSection("S0", ["s0"], ["R0"])], [0, DAY]),
        solvers.Exam("E1", 2, [solvers.ExamSection("S1", ["s0"], ["R0"])], [2 * DAY]),
    ]
    problem = solvers.ProblemData(exams, rooms)
    evaluation_params = solvers.EvalParams(penalty_decay_base=2.0)

    result = solvers.improve_slots_tabu(
        problem,
        [1, 2],
        solvers.TabuParams(
            num_iters=4200,
            min_tenure=10,
            max_tenure=10,
            candidate_list_size=0,
            prob_1_move=1.0,
            prob_kempe=0.0,
        ),
        evaluation_params,
        base_seed=42,
    )
    assert result.found
    assert result.iterations == 4200
    assert result.schedule == [0, 2]
    assert result.penalty == pytest.approx(
        compute_exact_penalty(
            problem, exams, result.schedule, evaluation_params.penalty_decay_base
        )
    )
    assert_valid_schedule(problem, exams, result.schedule)


def test_tabu_handles_int_max_tenure_with_reactive_tenure_without_overflow():
    rooms = [solvers.Room("R0", 20)]
    exams = [
        solvers.Exam("E0", 2, [solvers.ExamSection("S0", ["shared"], ["R0"])], [0]),
        solvers.Exam(
            "E1", 2, [solvers.ExamSection("S1", ["shared"], ["R0"])], [DAY, 5 * DAY]
        ),
    ]
    problem = solvers.ProblemData(exams, rooms)
    int_max = (2**31) - 1
    tabu_params = solvers.TabuParams(
        num_iters=5,
        min_tenure=int_max,
        max_tenure=int_max,
        candidate_list_size=0,
        reactive_tenure=True,
    )

    result = solvers.improve_slots_tabu(
        problem, [0, 1], tabu_params, solvers.EvalParams(), base_seed=42
    )
    assert result.found
    assert result.schedule == [0, 2]
    assert result.iterations == 5


def test_tabu_reactive_tenure_detects_initial_cycle_and_escapes():
    # With min_tenure=max_tenure=0, exhaustive 1-move cycles [3,1,0,1] <-> [2,1,0,1] forever.
    # Observing the initial schedule at iteration 0 lets reactive_tenure detect the return to
    # [3,1,0,1] on iteration 2, increase tenure >= 1, forbid E0 -> 3 on iteration 4, and reach
    # the strictly better basin [0, 3, 0, 1] by iteration 5.
    rooms = [solvers.Room("R0", 20), solvers.Room("R1", 20)]
    room_codes = ["R0", "R1"]
    exams = [
        solvers.Exam(
            "E0",
            10,
            [solvers.ExamSection("S0", ["a1", "a2", "a3", "s03"], room_codes)],
            [0, 8 * DAY, 9 * DAY],
        ),
        solvers.Exam(
            "E1",
            10,
            [solvers.ExamSection("S1", ["a1", "a2", "a3", "s12"], room_codes)],
            [DAY, 9 * DAY],
        ),
        solvers.Exam(
            "E2",
            10,
            [solvers.ExamSection("S2", ["s12"], room_codes)],
            [0],
        ),
        solvers.Exam(
            "E3",
            1,
            [solvers.ExamSection("S3", ["s03"], room_codes)],
            [DAY],
        ),
    ]
    problem = solvers.ProblemData(exams, rooms)
    evaluation_params = solvers.EvalParams(penalty_decay_base=2.0)

    fixed_tenure = solvers.improve_slots_tabu(
        problem,
        [3, 1, 0, 1],
        solvers.TabuParams(
            num_iters=5,
            min_tenure=0,
            max_tenure=0,
            candidate_list_size=0,
            prob_1_move=1.0,
            prob_kempe=0.0,
            reactive_tenure=False,
        ),
        evaluation_params,
        base_seed=42,
    )
    reactive = solvers.improve_slots_tabu(
        problem,
        [3, 1, 0, 1],
        solvers.TabuParams(
            num_iters=5,
            min_tenure=0,
            max_tenure=0,
            candidate_list_size=0,
            prob_1_move=1.0,
            prob_kempe=0.0,
            reactive_tenure=True,
        ),
        evaluation_params,
        base_seed=42,
    )
    assert fixed_tenure.schedule == [3, 1, 0, 1]
    assert reactive.schedule == [0, 3, 0, 1]
    assert reactive.penalty < fixed_tenure.penalty - 4.0
    assert_valid_schedule(problem, exams, reactive.schedule)


def test_aco_score_available_slots_handles_extreme_beta_and_zero_beta_without_nan():
    rooms = [solvers.Room("R0", 20)]
    # E1 has two symmetric feasible slots at equal distance from E0 (identical delta > 0 and tau).
    # With beta=1e308, beta * log(eta) overflows to -inf for every slot; without a finite
    # log-sum-exp fallback, exp(-inf - -inf) produces NaN weights and sample_slot degenerates
    # into always picking available_slots.back().
    exams = [
        solvers.Exam(
            "E0", 10, [solvers.ExamSection("S0", ["shared"], ["R0"])], [5 * DAY]
        ),
        solvers.Exam(
            "E1",
            10,
            [solvers.ExamSection("S1", ["shared"], ["R0"])],
            [4 * DAY, 6 * DAY],
        ),
    ]
    problem = solvers.ProblemData(exams, rooms)
    evaluation_params = solvers.EvalParams(penalty_decay_base=2.0)

    chosen_slots = set()
    for seed in range(20):
        result = solvers.solve_slots_aco(
            problem,
            solvers.AcoParams(
                num_iters=1, num_ants=1, alpha=1.0, beta=1e308, num_workers=1
            ),
            evaluation_params,
            base_seed=seed,
        )
        assert result.found
        assert_valid_schedule(problem, exams, result.schedule)
        chosen_slots.add(result.schedule[1])
    assert chosen_slots == {0, 2}

    zero_beta_result = solvers.solve_slots_aco(
        problem,
        solvers.AcoParams(num_iters=3, num_ants=4, alpha=1.0, beta=0.0, num_workers=1),
        evaluation_params,
        base_seed=42,
    )
    assert zero_beta_result.found
    assert_valid_schedule(problem, exams, zero_beta_result.schedule)


def test_local_search_systematic_respects_guided_prob_for_exam_ordering():
    rooms = [solvers.Room("R0", 100), solvers.Room("R1", 100)]
    small_students = ["small_0"]
    large_students = [f"large_{index}" for index in range(20)]
    exams = [
        solvers.Exam(
            "E_small_anchor",
            1,
            [solvers.ExamSection("S0", small_students, ["R0"])],
            [0],
        ),
        solvers.Exam(
            "E_small_movable",
            1,
            [solvers.ExamSection("S1", small_students, ["R0"])],
            [DAY, 6 * DAY],
        ),
        solvers.Exam(
            "E_large_anchor",
            1,
            [solvers.ExamSection("S2", large_students, ["R1"])],
            [0],
        ),
        solvers.Exam(
            "E_large_movable",
            1,
            [solvers.ExamSection("S3", large_students, ["R1"])],
            [DAY, 6 * DAY],
        ),
    ]
    problem = solvers.ProblemData(exams, rooms)
    evaluation_params = solvers.EvalParams(penalty_decay_base=2.0)

    # With max_improvements=1 and guided_prob=1.0, systematic mode must sort exams by descending
    # exam penalty so E_large_movable is always improved before E_small_movable regardless of seed.
    for seed in range(15):
        result = solvers.improve_slots(
            problem,
            [0, 1, 0, 1],
            solvers.LsParams(
                max_improvements=1,
                prob_1_move=1.0,
                prob_kempe=0.0,
                guided_prob=1.0,
                systematic=True,
            ),
            evaluation_params,
            base_seed=seed,
        )
        assert result.found
        assert result.schedule == [0, 1, 0, 2]
        assert_valid_schedule(problem, exams, result.schedule)
