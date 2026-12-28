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

    fast_params: Callable[[], Any]
    stochastic_params: Callable[[], Any]
    long_params: Callable[[], Any]
    unbounded_params: Callable[[], Any]
    expected_fast_iterations: int | None
    expected_long_max_iterations: int


SLOT_IMPROVERS = [
    pytest.param(
        SlotImproverSpec(
            fast_params=lambda: solvers.LocalSearch(
                weight_1_move=0.5,
                weight_kempe=0.2,
                weight_2_swap=0.3,
                max_improvements=40,
                patience=150,
            ),
            stochastic_params=lambda: solvers.LocalSearch(
                weight_1_move=0.5,
                weight_kempe=0.2,
                weight_2_swap=0.3,
                max_improvements=60,
                patience=200,
            ),
            long_params=lambda: solvers.LocalSearch(max_improvements=100_000, patience=100_000),
            unbounded_params=lambda: solvers.LocalSearch(
                weight_1_move=0.5,
                weight_kempe=0.2,
                weight_2_swap=0.3,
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
            fast_params=lambda: solvers.TabuSearch(num_iterations=25, candidate_list_size=24),
            stochastic_params=lambda: solvers.TabuSearch(num_iterations=30, candidate_list_size=24),
            long_params=lambda: solvers.TabuSearch(num_iterations=100_000, candidate_list_size=32),
            unbounded_params=lambda: solvers.TabuSearch(
                num_iterations=None, candidate_list_size=24
            ),
            expected_fast_iterations=25,
            expected_long_max_iterations=100_000,
        ),
        id="tabu_search",
    ),
    pytest.param(
        SlotImproverSpec(
            fast_params=lambda: solvers.SimulatedAnnealing(
                num_iterations=1500,
                initial_temperature=50.0,
                cooling_rate=0.995,
                min_temperature=0.01,
            ),
            stochastic_params=lambda: solvers.SimulatedAnnealing(
                num_iterations=1500,
                initial_temperature=50.0,
                cooling_rate=0.995,
                min_temperature=0.01,
            ),
            long_params=lambda: solvers.SimulatedAnnealing(
                num_iterations=10_000_000,
                initial_temperature=50.0,
                cooling_rate=0.9999,
                min_temperature=0.01,
            ),
            unbounded_params=lambda: solvers.SimulatedAnnealing(
                num_iterations=None,
                initial_temperature=50.0,
                cooling_rate=0.9995,
                min_temperature=0.01,
            ),
            expected_fast_iterations=1500,
            expected_long_max_iterations=10_000_000,
        ),
        id="simulated_annealing",
    ),
    pytest.param(
        SlotImproverSpec(
            fast_params=lambda: solvers.LateAcceptance(num_iterations=1500, history_length=50),
            stochastic_params=lambda: solvers.LateAcceptance(
                num_iterations=1500, history_length=50
            ),
            long_params=lambda: solvers.LateAcceptance(
                num_iterations=10_000_000, history_length=50
            ),
            unbounded_params=lambda: solvers.LateAcceptance(num_iterations=None, history_length=50),
            expected_fast_iterations=1500,
            expected_long_max_iterations=10_000_000,
        ),
        id="late_acceptance",
    ),
    pytest.param(
        SlotImproverSpec(
            fast_params=lambda: solvers.GreatDeluge(num_iterations=1500, initial_level_factor=1.1),
            stochastic_params=lambda: solvers.GreatDeluge(
                num_iterations=1500, initial_level_factor=1.1
            ),
            long_params=lambda: solvers.GreatDeluge(
                num_iterations=10_000_000, initial_level_factor=1.1
            ),
            unbounded_params=lambda: solvers.GreatDeluge(
                num_iterations=None, initial_level_factor=1.1
            ),
            expected_fast_iterations=1500,
            expected_long_max_iterations=10_000_000,
        ),
        id="great_deluge",
    ),
]


def _build_initial_schedule(exams, rooms, evaluation_params, seed: int = 55):
    problem = solvers.ProblemData(exams, rooms)
    initial = solvers.construct_slots(
        problem,
        solvers.DsaturConstruction(candidate_list_size=5, max_retries=20),
        evaluation_params,
        base_seed=seed,
    )
    assert initial.is_found
    return problem, initial


@pytest.mark.parametrize("spec", SLOT_IMPROVERS)
def test_slot_improver_rejects_invalid_schedules(spec):
    evaluation_params = solvers.EvaluationParams()
    params = spec.fast_params()

    conflict_problem = solvers.ProblemData(
        [
            solvers.Exam("E0", 3, [solvers.ExamSection("S0", ["shared"], ["R0"])], [0, DAY]),
            solvers.Exam("E1", 3, [solvers.ExamSection("S1", ["shared"], ["R0"])], [0]),
        ],
        [solvers.Room("R0", 20)],
    )
    for bad_schedule, match in (
        ([], "Schedule length"),
        ([0], "Schedule length"),
        ([-1, 0], "out-of-range slot"),
        ([0, 5], "out-of-range slot"),
        ([0, 1], "ineligible slot"),
        ([0, 0], "conflict"),
    ):
        with pytest.raises(ValueError, match=match):
            solvers.improve_slots(conflict_problem, bad_schedule, params, evaluation_params)

    seat_capacity_problem = solvers.ProblemData(
        [
            make_exam(0, 6, ["R0"], [0, DAY]),
            make_exam(1, 6, ["R0"], [0, DAY]),
        ],
        [solvers.Room("R0", 10)],
    )
    with pytest.raises(ValueError, match="total room capacity"):
        solvers.improve_slots(seat_capacity_problem, [0, 0], params, evaluation_params)

    room_count_problem = solvers.ProblemData(
        [
            make_exam(0, 3, ["R0", "R1"], [0, DAY]),
            make_exam(1, 3, ["R0", "R1"], [0, DAY]),
            make_exam(2, 3, ["R0", "R1"], [0, DAY]),
        ],
        [solvers.Room("R0", 5), solvers.Room("R1", 20)],
    )
    with pytest.raises(ValueError, match="more rooms than available"):
        solvers.improve_slots(room_count_problem, [0, 0, 0], params, evaluation_params)


@pytest.mark.parametrize("spec", SLOT_IMPROVERS)
def test_slot_improver_valid_schedule_and_exact_penalty(spec, large_problem_data):
    exams, _, rooms, helper_params = large_problem_data
    problem, initial = _build_initial_schedule(exams, rooms, helper_params.eval)

    result = solvers.improve_slots(
        problem, initial.schedule, spec.fast_params(), helper_params.eval, base_seed=777
    )
    assert result.is_found
    assert result.iterations >= 1
    assert result.elapsed_seconds >= 0.0
    assert not result.is_stopped_early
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
    problem = solvers.ProblemData(exams, [solvers.Room("R0", 10), solvers.Room("R1", 10)])

    result = solvers.improve_slots(problem, [0, 1], type(spec.fast_params())())
    assert result.is_found
    assert result.elapsed_seconds >= 0.0
    assert_valid_schedule(problem, exams, result.schedule)
    expected_penalty = compute_exact_penalty(
        problem, exams, result.schedule, solvers.EvaluationParams().penalty_decay_base
    )
    assert result.penalty == pytest.approx(expected_penalty)


@pytest.mark.parametrize("spec", SLOT_IMPROVERS)
def test_slot_improver_determinism_without_time_limit(spec, large_problem_data):
    exams, _, rooms, helper_params = large_problem_data
    problem, initial = _build_initial_schedule(exams, rooms, helper_params.eval)
    params = spec.fast_params()

    first = solvers.improve_slots(
        problem, initial.schedule, params, helper_params.eval, base_seed=12345
    )
    second = solvers.improve_slots(
        problem, initial.schedule, params, helper_params.eval, base_seed=12345
    )

    assert first.is_found
    assert second.is_found
    assert first.schedule == second.schedule
    assert first.penalty == second.penalty
    assert first.iterations == second.iterations
    assert [point.penalty for point in first.history] == [point.penalty for point in second.history]


@pytest.mark.parametrize("spec", SLOT_IMPROVERS)
def test_slot_improver_stochasticity_with_different_seeds(spec, large_problem_data):
    exams, _, rooms, helper_params = large_problem_data
    problem, initial = _build_initial_schedule(exams, rooms, helper_params.eval)
    params = spec.stochastic_params()

    first = solvers.improve_slots(
        problem, initial.schedule, params, helper_params.eval, base_seed=111
    )
    second = solvers.improve_slots(
        problem, initial.schedule, params, helper_params.eval, base_seed=222
    )

    assert first.is_found
    assert second.is_found
    assert (first.penalty, first.schedule) != (second.penalty, second.schedule)


@pytest.mark.parametrize("spec", SLOT_IMPROVERS)
def test_slot_improver_history_is_monotone_and_matches_result(spec, large_problem_data):
    exams, _, rooms, helper_params = large_problem_data
    problem, initial = _build_initial_schedule(exams, rooms, helper_params.eval)
    callback_events = []

    def record_progress(iteration, elapsed, best_penalty):
        callback_events.append((iteration, elapsed, best_penalty))

    result = solvers.improve_slots(
        problem,
        initial.schedule,
        spec.fast_params(),
        helper_params.eval,
        base_seed=999,
        callback=record_progress,
    )

    assert result.is_found
    assert result.history
    history_times = [point.elapsed_seconds for point in result.history]
    history_penalties = [point.penalty for point in result.history]
    assert history_times[0] >= 0.0
    assert history_times == sorted(history_times)
    assert history_times[-1] <= result.elapsed_seconds
    assert all(earlier > later for earlier, later in zip(history_penalties, history_penalties[1:]))
    assert history_penalties[0] == pytest.approx(initial.penalty)
    assert history_penalties[-1] == result.penalty

    assert callback_events
    callback_iterations, callback_times, callback_penalties = zip(*callback_events)
    assert 1 <= callback_iterations[0]
    assert callback_iterations[-1] <= result.iterations
    assert all(
        earlier < later for earlier, later in zip(callback_iterations, callback_iterations[1:])
    )
    assert callback_times[0] >= 0.0
    assert callback_times == tuple(sorted(callback_times))
    assert callback_times[-1] <= result.elapsed_seconds
    assert callback_penalties == tuple(sorted(callback_penalties, reverse=True))
    assert callback_penalties[-1] == result.penalty


@pytest.mark.parametrize("spec", SLOT_IMPROVERS)
def test_slot_improver_callback_continuation_cancellation_and_exception(spec, large_problem_data):
    exams, _, rooms, helper_params = large_problem_data
    problem, initial = _build_initial_schedule(exams, rooms, helper_params.eval)

    baseline = solvers.improve_slots(
        problem, initial.schedule, spec.fast_params(), helper_params.eval, base_seed=7
    )
    seen_continue = []

    def continue_callback(iteration, _elapsed, _penalty):
        seen_continue.append(iteration)
        return None

    with_none_return = solvers.improve_slots(
        problem,
        initial.schedule,
        spec.fast_params(),
        helper_params.eval,
        base_seed=7,
        callback=continue_callback,
    )
    assert seen_continue
    assert all(1 <= step <= with_none_return.iterations for step in seen_continue)
    assert not with_none_return.is_stopped_early
    assert with_none_return.schedule == baseline.schedule
    assert with_none_return.penalty == baseline.penalty
    assert with_none_return.iterations == baseline.iterations

    seen_cancel = []

    def cancel_immediately(iteration, _elapsed, _penalty):
        seen_cancel.append(iteration)
        return False

    cancelled = solvers.improve_slots(
        problem,
        initial.schedule,
        spec.unbounded_params(),
        helper_params.eval,
        base_seed=7,
        callback=cancel_immediately,
    )
    assert cancelled.is_stopped_early
    assert len(seen_cancel) == 1
    assert cancelled.iterations == seen_cancel[0]
    assert cancelled.is_found
    assert_valid_schedule(problem, exams, cancelled.schedule)
    assert cancelled.penalty == pytest.approx(
        compute_exact_penalty(
            problem, exams, cancelled.schedule, helper_params.eval.penalty_decay_base
        )
    )

    def failing_callback(_iteration, _elapsed, _penalty):
        raise RuntimeError("improver callback failed")

    with pytest.raises(RuntimeError, match="improver callback failed"):
        solvers.improve_slots(
            problem,
            initial.schedule,
            spec.unbounded_params(),
            helper_params.eval,
            base_seed=7,
            callback=failing_callback,
        )

    recovered = solvers.improve_slots(
        problem, initial.schedule, spec.fast_params(), helper_params.eval, base_seed=7
    )
    assert recovered.is_found
    assert recovered.schedule == baseline.schedule


@pytest.mark.parametrize("spec", SLOT_IMPROVERS)
def test_slot_improver_respects_time_budget_and_unbounded_guard(spec, large_problem_data):
    exams, _, rooms, helper_params = large_problem_data
    problem, initial = _build_initial_schedule(exams, rooms, helper_params.eval)

    bounded_long = solvers.improve_slots(
        problem,
        initial.schedule,
        spec.long_params(),
        helper_params.eval,
        budget=solvers.SearchBudget(time_limit=1e-4),
        base_seed=42,
    )
    assert bounded_long.is_found
    assert bounded_long.is_stopped_early
    assert bounded_long.iterations < spec.expected_long_max_iterations
    assert_valid_schedule(problem, exams, bounded_long.schedule)
    assert bounded_long.penalty == pytest.approx(
        compute_exact_penalty(
            problem, exams, bounded_long.schedule, helper_params.eval.penalty_decay_base
        )
    )

    bounded_unbounded = solvers.improve_slots(
        problem,
        initial.schedule,
        spec.unbounded_params(),
        helper_params.eval,
        budget=solvers.SearchBudget(time_limit=0.015),
        base_seed=42,
    )
    assert bounded_unbounded.is_found
    assert bounded_unbounded.is_stopped_early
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
        solvers.improve_slots(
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
        solvers.Exam("E1", 3, [solvers.ExamSection("S1", ["s01"], codes)], [0, DAY, 3 * DAY]),
        solvers.Exam("E2", 3, [solvers.ExamSection("S2", ["s02"], codes)], [0, DAY, 3 * DAY]),
    ]
    problem = solvers.ProblemData(exams, rooms)
    evaluation_params = solvers.EvaluationParams()

    first = solvers.improve_slots(
        problem, [0, 1, 2], spec.fast_params(), evaluation_params, base_seed=base_seed
    )
    second = solvers.improve_slots(
        problem, [0, 1, 2], spec.fast_params(), evaluation_params, base_seed=base_seed
    )
    assert first.is_found
    assert first.schedule == second.schedule
    assert first.penalty == second.penalty
    assert_valid_schedule(problem, exams, first.schedule)
    assert first.penalty == pytest.approx(
        compute_exact_penalty(problem, exams, first.schedule, evaluation_params.penalty_decay_base)
    )


TIMETABLE_CONSTRUCTORS = [
    pytest.param(
        lambda: solvers.DsaturConstruction(candidate_list_size=3, max_retries=20),
        id="construct",
    ),
    pytest.param(
        lambda: solvers.AntColonyOptimization(num_iterations=3, num_ants=10),
        id="aco",
    ),
]


@pytest.mark.parametrize("spec", SLOT_IMPROVERS)
@pytest.mark.parametrize("make_constructor", TIMETABLE_CONSTRUCTORS)
def test_slot_improver_composes_with_solve_timetable(spec, make_constructor, large_problem_data):
    exams, _, rooms, helper_params = large_problem_data
    problem = solvers.ProblemData(exams, rooms)
    constructor = make_constructor()

    stage_1a = solvers.construct_slots(problem, constructor, helper_params.eval, base_seed=42)
    stage_1b = solvers.improve_slots(
        problem, stage_1a.schedule, spec.fast_params(), helper_params.eval, base_seed=42
    )

    timetable = solvers.solve_timetable(
        problem,
        constructor,
        helper_params.eval,
        improver=spec.fast_params(),
        room_params=helper_params.room_assignment,
        base_seed=42,
    )
    assert timetable.slots.is_found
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
    assert all(earlier > later for earlier, later in zip(history_penalties, history_penalties[1:]))
    assert timetable.rooms is not None
    assert timetable.rooms.is_found
    assert timetable.rooms.elapsed_seconds >= 0.0
    assert_allocation(
        timetable.rooms,
        timetable.slots.schedule,
        exams,
        [room.capacity for room in rooms],
        [room.campus for room in rooms],
        [room.code for room in rooms],
    )


@pytest.mark.parametrize("spec", SLOT_IMPROVERS)
@pytest.mark.parametrize("make_constructor", TIMETABLE_CONSTRUCTORS)
def test_slot_improver_solve_timetable_cancels_in_stage_1a(
    spec, make_constructor, large_problem_data
):
    exams, _, rooms, helper_params = large_problem_data
    problem = solvers.ProblemData(exams, rooms)
    stage_1a_cancelled_iterations = []

    def cancel_stage_1a(iteration: int, _elapsed: float, _penalty: float) -> bool:
        stage_1a_cancelled_iterations.append(iteration)
        return False

    cancelled_stage_1a = solvers.solve_timetable(
        problem,
        make_constructor(),
        helper_params.eval,
        improver=spec.fast_params(),
        room_params=helper_params.room_assignment,
        base_seed=42,
        callback=cancel_stage_1a,
    )
    assert stage_1a_cancelled_iterations == [1]
    assert cancelled_stage_1a.slots.is_found
    assert cancelled_stage_1a.slots.is_stopped_early
    assert cancelled_stage_1a.slots.iterations == 1
    assert cancelled_stage_1a.rooms is not None
    assert cancelled_stage_1a.rooms.is_found


@pytest.mark.parametrize("spec", SLOT_IMPROVERS)
@pytest.mark.parametrize("make_constructor", TIMETABLE_CONSTRUCTORS)
def test_slot_improver_solve_timetable_cancels_in_stage_1b(
    spec, make_constructor, large_problem_data
):
    exams, _, rooms, helper_params = large_problem_data
    problem = solvers.ProblemData(exams, rooms)
    constructor = make_constructor()
    stage_1a = solvers.construct_slots(problem, constructor, helper_params.eval, base_seed=42)
    stage_1b_seen_iterations = []

    def cancel_stage_1b(iteration: int, _elapsed: float, _penalty: float) -> bool:
        stage_1b_seen_iterations.append(iteration)
        return iteration <= stage_1a.iterations

    cancelled_stage_1b = solvers.solve_timetable(
        problem,
        constructor,
        helper_params.eval,
        improver=spec.unbounded_params(),
        room_params=helper_params.room_assignment,
        base_seed=42,
        callback=cancel_stage_1b,
    )
    assert stage_1b_seen_iterations[-1] > stage_1a.iterations
    assert cancelled_stage_1b.slots.is_found
    assert cancelled_stage_1b.slots.is_stopped_early
    assert cancelled_stage_1b.slots.iterations == stage_1b_seen_iterations[-1]
    assert cancelled_stage_1b.rooms is not None
    assert cancelled_stage_1b.rooms.is_found


@pytest.mark.parametrize("spec", SLOT_IMPROVERS)
@pytest.mark.parametrize("make_constructor", TIMETABLE_CONSTRUCTORS)
def test_slot_improver_solve_timetable_respects_improver_budget(
    spec, make_constructor, large_problem_data
):
    exams, _, rooms, helper_params = large_problem_data
    problem = solvers.ProblemData(exams, rooms)

    budget_limited = solvers.solve_timetable(
        problem,
        make_constructor(),
        helper_params.eval,
        improver=spec.unbounded_params(),
        room_params=helper_params.room_assignment,
        improver_budget=solvers.SearchBudget(time_limit=1e-4),
        base_seed=42,
    )
    assert budget_limited.slots.is_found
    assert budget_limited.slots.is_stopped_early
    assert budget_limited.rooms is not None
    assert budget_limited.rooms.is_found


@pytest.mark.parametrize("spec", SLOT_IMPROVERS)
def test_slot_improver_releases_gil(spec, large_problem_data):
    exams, _, rooms, helper_params = large_problem_data
    problem, initial = _build_initial_schedule(exams, rooms, helper_params.eval)
    budget = solvers.SearchBudget(time_limit=0.05)

    result, ticks = measure_background_ticks_during(
        lambda: solvers.improve_slots(
            problem,
            initial.schedule,
            spec.unbounded_params(),
            helper_params.eval,
            budget=budget,
            base_seed=42,
        )
    )
    assert result.is_found
    assert result.is_stopped_early
    assert ticks >= 100


@pytest.mark.parametrize("spec", SLOT_IMPROVERS)
def test_slot_improver_rejects_non_callable_callback_immediately(spec):
    exams = [
        make_exam(0, 4, ["R0", "R1"], [0, DAY]),
        make_exam(1, 4, ["R0", "R1"], [0, DAY]),
    ]
    problem = solvers.ProblemData(exams, [solvers.Room("R0", 10), solvers.Room("R1", 10)])

    with pytest.raises(TypeError, match="callable"):
        solvers.improve_slots(
            problem,
            [0, 1],
            spec.unbounded_params(),
            solvers.EvaluationParams(),
            budget=solvers.SearchBudget(),
            callback=123,
        )


def test_slot_constructors_reject_non_callable_callback_immediately():
    exams = [make_exam(0, 4, ["R0"], [0])]
    problem = solvers.ProblemData(exams, [solvers.Room("R0", 10)])

    with pytest.raises(TypeError, match="callable"):
        solvers.construct_slots(
            problem,
            solvers.DsaturConstruction(max_retries=None),
            solvers.EvaluationParams(),
            callback=123,
        )

    with pytest.raises(TypeError, match="callable"):
        solvers.construct_slots(
            problem,
            solvers.AntColonyOptimization(num_iterations=None),
            solvers.EvaluationParams(),
            callback=123,
        )


def test_local_search_accepts_unified_default_and_no_kempe_weight_overrides():
    timestamps = [0, DAY, 2 * DAY, 3 * DAY]
    exams = [
        solvers.Exam(
            "E0",
            3,
            [solvers.ExamSection("S0", ["shared_a", "e0_1"], ["R0", "R1"])],
            timestamps,
        ),
        solvers.Exam(
            "E1",
            3,
            [solvers.ExamSection("S1", ["shared_a", "shared_b"], ["R0", "R1"])],
            timestamps,
        ),
        solvers.Exam(
            "E2",
            3,
            [solvers.ExamSection("S2", ["shared_b", "e2_1"], ["R0", "R1"])],
            timestamps,
        ),
    ]
    problem = solvers.ProblemData(exams, [solvers.Room("R0", 10), solvers.Room("R1", 10)])
    evaluation_params = solvers.EvaluationParams()
    initial_schedule = [0, 1, 2]
    initial_penalty = compute_exact_penalty(
        problem, exams, initial_schedule, evaluation_params.penalty_decay_base
    )

    default_params = solvers.LocalSearch(max_improvements=50, patience=100)
    assert (
        default_params.weight_1_move,
        default_params.weight_2_swap,
        default_params.weight_kempe,
    ) == pytest.approx((0.7, 0.15, 0.15))

    no_kempe_params = solvers.LocalSearch(
        weight_1_move=0.5,
        weight_2_swap=0.5,
        weight_kempe=0.0,
        max_improvements=50,
        patience=100,
    )
    assert (
        no_kempe_params.weight_1_move,
        no_kempe_params.weight_2_swap,
        no_kempe_params.weight_kempe,
    ) == pytest.approx((0.5, 0.5, 0.0))

    for params in (default_params, no_kempe_params):
        result = solvers.improve_slots(
            problem,
            initial_schedule,
            params,
            evaluation_params,
            base_seed=42,
        )
        assert result.is_found
        assert_valid_schedule(problem, exams, result.schedule)
        assert result.penalty <= initial_penalty + 1e-9
