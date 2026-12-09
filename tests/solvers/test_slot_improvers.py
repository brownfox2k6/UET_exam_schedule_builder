"""Parameterized behavioral contract suite for all slot improvers."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pytest

import solvers
from tests.solvers.helpers import (
    DAY,
    assert_allocation,
    assert_valid_schedule,
    compute_exact_penalty,
    make_exam,
    measure_background_ticks_during,
)


@dataclass(frozen=True)
class SlotImproverSpec:
    """Declarative test specification registered in `SLOT_IMPROVERS`."""

    improve_function: solvers.SlotImprover[Any]
    fast_params: Callable[[], Any]
    stochastic_params: Callable[[], Any]
    long_params: Callable[[], Any]
    unbounded_params: Callable[[], Any]
    expected_fast_iterations: int | None
    expected_long_max_iterations: int


SLOT_IMPROVERS = [
    pytest.param(
        SlotImproverSpec(
            improve_function=solvers.improve_slots,
            fast_params=lambda: solvers.LsParams(
                prob_1_move=0.5, prob_kempe=0.2, max_improvements=40, patience=150
            ),
            stochastic_params=lambda: solvers.LsParams(
                prob_1_move=0.5, prob_kempe=0.2, max_improvements=60, patience=200
            ),
            long_params=lambda: solvers.LsParams(
                max_improvements=100_000, patience=100_000
            ),
            unbounded_params=lambda: solvers.LsParams(
                prob_1_move=0.5,
                prob_kempe=0.2,
                max_improvements=None,
                patience=None,
            ),
            expected_fast_iterations=None,
            expected_long_max_iterations=200_000,
        ),
        id="local_search",
    ),
    pytest.param(
        SlotImproverSpec(
            improve_function=solvers.improve_slots_tabu,
            fast_params=lambda: solvers.TabuParams(
                num_iters=25, candidate_list_size=24
            ),
            stochastic_params=lambda: solvers.TabuParams(
                num_iters=30, candidate_list_size=24
            ),
            long_params=lambda: solvers.TabuParams(
                num_iters=100_000, candidate_list_size=32
            ),
            unbounded_params=lambda: solvers.TabuParams(
                num_iters=None, candidate_list_size=24
            ),
            expected_fast_iterations=25,
            expected_long_max_iterations=100_000,
        ),
        id="tabu_search",
    ),
    pytest.param(
        SlotImproverSpec(
            improve_function=solvers.improve_slots_sa,
            fast_params=lambda: solvers.SaParams(
                num_iters=1500, initial_temp=50.0, cooling_rate=0.995, min_temp=0.01
            ),
            stochastic_params=lambda: solvers.SaParams(
                num_iters=1500, initial_temp=50.0, cooling_rate=0.995, min_temp=0.01
            ),
            long_params=lambda: solvers.SaParams(
                num_iters=10_000_000,
                initial_temp=50.0,
                cooling_rate=0.9999,
                min_temp=0.01,
            ),
            unbounded_params=lambda: solvers.SaParams(
                num_iters=None,
                initial_temp=50.0,
                cooling_rate=0.9995,
                min_temp=0.01,
            ),
            expected_fast_iterations=1500,
            expected_long_max_iterations=10_000_000,
        ),
        id="simulated_annealing",
    ),
    pytest.param(
        SlotImproverSpec(
            improve_function=solvers.improve_slots_lahc,
            fast_params=lambda: solvers.LahcParams(num_iters=1500, history_length=50),
            stochastic_params=lambda: solvers.LahcParams(
                num_iters=1500, history_length=50
            ),
            long_params=lambda: solvers.LahcParams(
                num_iters=10_000_000, history_length=50
            ),
            unbounded_params=lambda: solvers.LahcParams(
                num_iters=None, history_length=50
            ),
            expected_fast_iterations=1500,
            expected_long_max_iterations=10_000_000,
        ),
        id="late_acceptance",
    ),
    pytest.param(
        SlotImproverSpec(
            improve_function=solvers.improve_slots_gd,
            fast_params=lambda: solvers.GdParams(
                num_iters=1500, initial_level_factor=1.1, flexibility=0.2
            ),
            stochastic_params=lambda: solvers.GdParams(
                num_iters=1500, initial_level_factor=1.1, flexibility=0.2
            ),
            long_params=lambda: solvers.GdParams(
                num_iters=10_000_000, initial_level_factor=1.1, flexibility=0.2
            ),
            unbounded_params=lambda: solvers.GdParams(
                num_iters=None, initial_level_factor=1.1, flexibility=0.2
            ),
            expected_fast_iterations=1500,
            expected_long_max_iterations=10_000_000,
        ),
        id="great_deluge",
    ),
]


def _build_initial_schedule(exams, rooms, eval_params, seed: int = 55):
    problem = solvers.ProblemData(exams, rooms)
    initial = solvers.construct_slots(
        problem,
        solvers.ConstructionParams(candidate_list_size=5, max_retries=20),
        eval_params,
        base_seed=seed,
    )
    assert initial.found
    return problem, initial


@pytest.mark.parametrize("spec", SLOT_IMPROVERS)
def test_slot_improver_rejects_invalid_schedules(spec):
    eval_params = solvers.EvalParams()
    params = spec.fast_params()

    conflict_problem = solvers.ProblemData(
        [
            solvers.Exam(
                "E0", 3, [solvers.ExamSection("S0", ["shared"], ["R0"])], [0, DAY]
            ),
            solvers.Exam("E1", 3, [solvers.ExamSection("S1", ["shared"], ["R0"])], [0]),
        ],
        [solvers.Room("R0", 20)],
    )
    for bad_schedule in ([], [0], [-1, 0], [0, 5], [0, 1], [0, 0]):
        with pytest.raises(ValueError):
            spec.improve_function(conflict_problem, bad_schedule, params, eval_params)

    seat_capacity_problem = solvers.ProblemData(
        [
            make_exam(0, 6, ["R0"], [0, DAY]),
            make_exam(1, 6, ["R0"], [0, DAY]),
        ],
        [solvers.Room("R0", 10)],
    )
    with pytest.raises(ValueError):
        spec.improve_function(seat_capacity_problem, [0, 0], params, eval_params)

    room_count_problem = solvers.ProblemData(
        [
            make_exam(0, 3, ["R0"], [0, DAY]),
            make_exam(1, 3, ["R0"], [0, DAY]),
        ],
        [solvers.Room("R0", 10)],
    )
    with pytest.raises(ValueError):
        spec.improve_function(room_count_problem, [0, 0], params, eval_params)


@pytest.mark.parametrize("spec", SLOT_IMPROVERS)
def test_slot_improver_valid_schedule_and_exact_penalty(spec, large_problem_data):
    exams, _, rooms, helper_params = large_problem_data
    problem, initial = _build_initial_schedule(exams, rooms, helper_params.eval)

    result = spec.improve_function(
        problem, initial.schedule, spec.fast_params(), helper_params.eval, base_seed=777
    )
    assert result.found
    assert result.iterations >= 1
    assert result.elapsed_seconds >= 0.0
    assert not result.stopped_early
    if spec.expected_fast_iterations is not None:
        assert result.iterations == spec.expected_fast_iterations
    assert result.penalty <= initial.penalty + 1e-12
    assert_valid_schedule(problem, exams, result.schedule)
    expected_penalty = compute_exact_penalty(
        problem, exams, result.schedule, helper_params.eval.penalty_decay_base
    )
    assert result.penalty == pytest.approx(expected_penalty)


@pytest.mark.parametrize("spec", SLOT_IMPROVERS)
def test_slot_improver_accepts_default_parameters(spec):
    exams = [
        make_exam(0, 4, ["R0", "R1"], [0, DAY]),
        make_exam(1, 4, ["R0", "R1"], [0, DAY]),
    ]
    problem = solvers.ProblemData(
        exams, [solvers.Room("R0", 10), solvers.Room("R1", 10)]
    )

    result = spec.improve_function(problem, [0, 1])
    assert result.found
    assert result.elapsed_seconds >= 0.0
    assert_valid_schedule(problem, exams, result.schedule)
    expected_penalty = compute_exact_penalty(
        problem, exams, result.schedule, solvers.EvalParams().penalty_decay_base
    )
    assert result.penalty == pytest.approx(expected_penalty)


@pytest.mark.parametrize("spec", SLOT_IMPROVERS)
def test_slot_improver_determinism_without_time_limit(spec, large_problem_data):
    exams, _, rooms, helper_params = large_problem_data
    problem, initial = _build_initial_schedule(exams, rooms, helper_params.eval)
    params = spec.fast_params()

    first = spec.improve_function(
        problem, initial.schedule, params, helper_params.eval, base_seed=12345
    )
    second = spec.improve_function(
        problem, initial.schedule, params, helper_params.eval, base_seed=12345
    )

    assert first.found and second.found
    assert first.schedule == second.schedule
    assert first.penalty == second.penalty
    assert first.iterations == second.iterations
    assert [point.penalty for point in first.history] == [
        point.penalty for point in second.history
    ]


@pytest.mark.parametrize("spec", SLOT_IMPROVERS)
def test_slot_improver_stochasticity_with_different_seeds(spec, large_problem_data):
    exams, _, rooms, helper_params = large_problem_data
    problem, initial = _build_initial_schedule(exams, rooms, helper_params.eval)
    params = spec.stochastic_params()

    first = spec.improve_function(
        problem, initial.schedule, params, helper_params.eval, base_seed=111
    )
    second = spec.improve_function(
        problem, initial.schedule, params, helper_params.eval, base_seed=222
    )

    assert first.found and second.found
    assert (first.penalty, first.schedule) != (second.penalty, second.schedule)


@pytest.mark.parametrize("spec", SLOT_IMPROVERS)
def test_slot_improver_history_is_monotone_and_matches_result(spec, large_problem_data):
    exams, _, rooms, helper_params = large_problem_data
    problem, initial = _build_initial_schedule(exams, rooms, helper_params.eval)
    callback_events = []

    def record_progress(iteration, elapsed, best_penalty):
        callback_events.append((iteration, elapsed, best_penalty))

    result = spec.improve_function(
        problem,
        initial.schedule,
        spec.fast_params(),
        helper_params.eval,
        base_seed=999,
        callback=record_progress,
    )

    assert result.found
    assert result.history
    history_times = [point.elapsed_seconds for point in result.history]
    history_penalties = [point.penalty for point in result.history]
    assert history_times[0] >= 0.0
    assert history_times == sorted(history_times)
    assert history_times[-1] <= result.elapsed_seconds
    assert all(
        earlier > later
        for earlier, later in zip(history_penalties, history_penalties[1:])
    )
    assert history_penalties[0] == pytest.approx(initial.penalty)
    assert history_penalties[-1] == result.penalty

    assert callback_events
    callback_iterations, callback_times, callback_penalties = zip(*callback_events)
    assert 1 <= callback_iterations[0]
    assert callback_iterations[-1] <= result.iterations
    assert all(
        earlier < later
        for earlier, later in zip(callback_iterations, callback_iterations[1:])
    )
    assert callback_times[0] >= 0.0
    assert callback_times == tuple(sorted(callback_times))
    assert callback_times[-1] <= result.elapsed_seconds
    assert callback_penalties == tuple(sorted(callback_penalties, reverse=True))
    assert callback_penalties[-1] == result.penalty


@pytest.mark.parametrize("spec", SLOT_IMPROVERS)
def test_slot_improver_callback_continuation_cancellation_and_exception(
    spec, large_problem_data
):
    exams, _, rooms, helper_params = large_problem_data
    problem, initial = _build_initial_schedule(exams, rooms, helper_params.eval)

    baseline = spec.improve_function(
        problem, initial.schedule, spec.fast_params(), helper_params.eval, base_seed=7
    )
    seen_continue = []

    def continue_callback(iteration, _elapsed, _penalty):
        seen_continue.append(iteration)
        return None

    with_none_return = spec.improve_function(
        problem,
        initial.schedule,
        spec.fast_params(),
        helper_params.eval,
        base_seed=7,
        callback=continue_callback,
    )
    assert seen_continue
    assert all(1 <= step <= with_none_return.iterations for step in seen_continue)
    assert not with_none_return.stopped_early
    assert with_none_return.schedule == baseline.schedule
    assert with_none_return.penalty == baseline.penalty
    assert with_none_return.iterations == baseline.iterations

    seen_cancel = []

    def cancel_immediately(iteration, _elapsed, _penalty):
        seen_cancel.append(iteration)
        return False

    cancelled = spec.improve_function(
        problem,
        initial.schedule,
        spec.unbounded_params(),
        helper_params.eval,
        base_seed=7,
        callback=cancel_immediately,
    )
    assert cancelled.stopped_early
    assert len(seen_cancel) == 1
    assert cancelled.iterations == seen_cancel[0]
    assert cancelled.found
    assert_valid_schedule(problem, exams, cancelled.schedule)
    assert cancelled.penalty == pytest.approx(
        compute_exact_penalty(
            problem, exams, cancelled.schedule, helper_params.eval.penalty_decay_base
        )
    )

    def failing_callback(_iteration, _elapsed, _penalty):
        raise RuntimeError("improver callback failed")

    with pytest.raises(RuntimeError, match="improver callback failed"):
        spec.improve_function(
            problem,
            initial.schedule,
            spec.unbounded_params(),
            helper_params.eval,
            base_seed=7,
            callback=failing_callback,
        )

    recovered = spec.improve_function(
        problem, initial.schedule, spec.fast_params(), helper_params.eval, base_seed=7
    )
    assert recovered.found
    assert recovered.schedule == baseline.schedule


@pytest.mark.parametrize("spec", SLOT_IMPROVERS)
def test_slot_improver_respects_time_budget_and_unbounded_guard(
    spec, large_problem_data
):
    exams, _, rooms, helper_params = large_problem_data
    problem, initial = _build_initial_schedule(exams, rooms, helper_params.eval)

    bounded_long = spec.improve_function(
        problem,
        initial.schedule,
        spec.long_params(),
        helper_params.eval,
        budget=solvers.SearchBudget(time_limit=1e-4),
        base_seed=42,
    )
    assert bounded_long.found
    assert bounded_long.stopped_early
    assert bounded_long.iterations < spec.expected_long_max_iterations
    assert_valid_schedule(problem, exams, bounded_long.schedule)
    assert bounded_long.penalty == pytest.approx(
        compute_exact_penalty(
            problem, exams, bounded_long.schedule, helper_params.eval.penalty_decay_base
        )
    )

    bounded_unbounded = spec.improve_function(
        problem,
        initial.schedule,
        spec.unbounded_params(),
        helper_params.eval,
        budget=solvers.SearchBudget(time_limit=0.015),
        base_seed=42,
    )
    assert bounded_unbounded.found
    assert bounded_unbounded.stopped_early
    assert_valid_schedule(problem, exams, bounded_unbounded.schedule)
    assert bounded_unbounded.penalty == pytest.approx(
        compute_exact_penalty(
            problem,
            exams,
            bounded_unbounded.schedule,
            helper_params.eval.penalty_decay_base,
        )
    )

    with pytest.raises(ValueError, match="time_limit or a cancellation callback"):
        spec.improve_function(
            problem, initial.schedule, spec.unbounded_params(), helper_params.eval
        )


@pytest.mark.parametrize("spec", SLOT_IMPROVERS)
@pytest.mark.parametrize("base_seed", [0, 2**64 - 1])
def test_slot_improver_handles_64bit_boundary_seeds(spec, base_seed):
    rooms = [solvers.Room("R0", 10), solvers.Room("R1", 10), solvers.Room("R2", 10)]
    codes = [room.code for room in rooms]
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
    eval_params = solvers.EvalParams()

    first = spec.improve_function(
        problem, [0, 1, 2], spec.fast_params(), eval_params, base_seed=base_seed
    )
    second = spec.improve_function(
        problem, [0, 1, 2], spec.fast_params(), eval_params, base_seed=base_seed
    )
    assert first.found and first.schedule == second.schedule
    assert first.penalty == second.penalty
    assert_valid_schedule(problem, exams, first.schedule)
    assert first.penalty == pytest.approx(
        compute_exact_penalty(
            problem, exams, first.schedule, eval_params.penalty_decay_base
        )
    )


@pytest.mark.parametrize("spec", SLOT_IMPROVERS)
@pytest.mark.parametrize(
    ("slot_constructor", "make_slot_params"),
    [
        pytest.param(
            solvers.construct_slots,
            lambda: solvers.ConstructionParams(candidate_list_size=3, max_retries=20),
            id="construct",
        ),
        pytest.param(
            solvers.solve_slots_aco,
            lambda: solvers.AcoParams(num_iters=3, num_ants=10),
            id="aco",
        ),
    ],
)
def test_slot_improver_composes_with_solve_timetable(
    spec, slot_constructor, make_slot_params, large_problem_data
):
    exams, _, rooms, helper_params = large_problem_data
    problem = solvers.ProblemData(exams, rooms)
    slot_params = make_slot_params()

    stage_1a = slot_constructor(problem, slot_params, helper_params.eval, base_seed=42)
    stage_1b = spec.improve_function(
        problem, stage_1a.schedule, spec.fast_params(), helper_params.eval, base_seed=42
    )

    timetable = solvers.solve_timetable(
        problem,
        slot_constructor,
        slot_params,
        helper_params.eval,
        improver=spec.improve_function,
        improver_params=spec.fast_params(),
        room_params=helper_params.room_assignment,
        base_seed=42,
    )
    assert timetable.slots.found
    assert timetable.slots.schedule == stage_1b.schedule
    assert timetable.slots.penalty == stage_1b.penalty
    assert timetable.slots.iterations == stage_1a.iterations + stage_1b.iterations
    assert_valid_schedule(problem, exams, timetable.slots.schedule)
    assert timetable.slots.penalty == pytest.approx(
        compute_exact_penalty(
            problem,
            exams,
            timetable.slots.schedule,
            helper_params.eval.penalty_decay_base,
        )
    )
    history_times = [point.elapsed_seconds for point in timetable.slots.history]
    history_penalties = [point.penalty for point in timetable.slots.history]
    assert history_times
    assert history_times[0] >= 0.0
    assert history_times == sorted(history_times)
    assert all(
        earlier > later
        for earlier, later in zip(history_penalties, history_penalties[1:])
    )
    assert timetable.rooms is not None
    assert timetable.rooms.found
    assert timetable.rooms.elapsed_seconds >= 0.0
    assert_allocation(
        timetable.rooms,
        timetable.slots.schedule,
        exams,
        [room.capacity for room in rooms],
        [room.location for room in rooms],
        [room.code for room in rooms],
    )

    stage_1a_cancelled_iterations = []

    def cancel_stage_1a(iteration: int, _elapsed: float, _penalty: float) -> bool:
        stage_1a_cancelled_iterations.append(iteration)
        return False

    cancelled_stage_1a = solvers.solve_timetable(
        problem,
        slot_constructor,
        slot_params,
        helper_params.eval,
        improver=spec.improve_function,
        improver_params=spec.fast_params(),
        room_params=helper_params.room_assignment,
        base_seed=42,
        callback=cancel_stage_1a,
    )
    assert stage_1a_cancelled_iterations == [1]
    assert cancelled_stage_1a.slots.found
    assert cancelled_stage_1a.slots.stopped_early
    assert cancelled_stage_1a.slots.iterations == 1
    assert cancelled_stage_1a.rooms is not None
    assert cancelled_stage_1a.rooms.found

    stage_1b_seen_iterations = []

    def cancel_stage_1b(iteration: int, _elapsed: float, _penalty: float) -> bool:
        stage_1b_seen_iterations.append(iteration)
        return iteration <= stage_1a.iterations

    cancelled_stage_1b = solvers.solve_timetable(
        problem,
        slot_constructor,
        slot_params,
        helper_params.eval,
        improver=spec.improve_function,
        improver_params=spec.unbounded_params(),
        room_params=helper_params.room_assignment,
        base_seed=42,
        callback=cancel_stage_1b,
    )
    assert stage_1b_seen_iterations[-1] > stage_1a.iterations
    assert cancelled_stage_1b.slots.found
    assert cancelled_stage_1b.slots.stopped_early
    assert cancelled_stage_1b.slots.iterations == stage_1b_seen_iterations[-1]
    assert cancelled_stage_1b.rooms is not None
    assert cancelled_stage_1b.rooms.found

    budget_limited = solvers.solve_timetable(
        problem,
        slot_constructor,
        slot_params,
        helper_params.eval,
        improver=spec.improve_function,
        improver_params=spec.unbounded_params(),
        room_params=helper_params.room_assignment,
        improver_budget=solvers.SearchBudget(time_limit=1e-4),
        base_seed=42,
    )
    assert budget_limited.slots.found
    assert budget_limited.slots.stopped_early
    assert budget_limited.rooms is not None
    assert budget_limited.rooms.found


@pytest.mark.parametrize("spec", SLOT_IMPROVERS)
def test_slot_improver_releases_gil(spec, large_problem_data):
    exams, _, rooms, helper_params = large_problem_data
    problem, initial = _build_initial_schedule(exams, rooms, helper_params.eval)
    budget = solvers.SearchBudget(time_limit=0.05)

    result, ticks = measure_background_ticks_during(
        lambda: spec.improve_function(
            problem,
            initial.schedule,
            spec.unbounded_params(),
            helper_params.eval,
            budget=budget,
            base_seed=42,
        )
    )
    assert result.found
    assert result.stopped_early
    assert ticks >= 100


@pytest.mark.parametrize("spec", SLOT_IMPROVERS)
def test_slot_improver_rejects_non_callable_callback_immediately(spec):
    exams = [
        make_exam(0, 4, ["R0", "R1"], [0, DAY]),
        make_exam(1, 4, ["R0", "R1"], [0, DAY]),
    ]
    problem = solvers.ProblemData(
        exams, [solvers.Room("R0", 10), solvers.Room("R1", 10)]
    )

    with pytest.raises(TypeError, match="callable"):
        spec.improve_function(
            problem,
            [0, 1],
            spec.unbounded_params(),
            solvers.EvalParams(),
            budget=solvers.SearchBudget(),
            callback=123,
        )


def test_slot_constructors_reject_non_callable_callback_immediately():
    exams = [make_exam(0, 4, ["R0"], [0])]
    problem = solvers.ProblemData(exams, [solvers.Room("R0", 10)])

    with pytest.raises(TypeError, match="callable"):
        solvers.construct_slots(
            problem,
            solvers.ConstructionParams(max_retries=None),
            solvers.EvalParams(),
            callback=123,
        )

    with pytest.raises(TypeError, match="callable"):
        solvers.solve_slots_aco(
            problem,
            solvers.AcoParams(num_iters=None),
            solvers.EvalParams(),
            callback=123,
        )


def test_systematic_local_search_zero_max_improvements_and_guided_swap_only(
    large_problem_data,
):
    exams, _, rooms, helper_params = large_problem_data
    problem, initial = _build_initial_schedule(exams, rooms, helper_params.eval)

    zero_budget = solvers.improve_slots(
        problem,
        initial.schedule,
        solvers.LsParams(systematic=True, max_improvements=0),
        helper_params.eval,
        base_seed=42,
    )
    assert zero_budget.found
    assert zero_budget.iterations == 0
    assert not zero_budget.stopped_early
    assert zero_budget.schedule == initial.schedule
    assert zero_budget.penalty == pytest.approx(initial.penalty)

    guided_swap_only = solvers.improve_slots(
        problem,
        initial.schedule,
        solvers.LsParams(
            systematic=True,
            prob_1_move=0.0,
            prob_kempe=0.0,
            guided_prob=1.0,
            max_improvements=5,
        ),
        helper_params.eval,
        base_seed=42,
    )
    assert guided_swap_only.found
    assert guided_swap_only.penalty <= initial.penalty + 1e-12
    assert_valid_schedule(problem, exams, guided_swap_only.schedule)
