"""Python solve_slots / solve_timetable pipeline and cross-stage contracts."""

import json
from math import inf
from typing import Any, cast

import pytest

import solvers
from solvers import pipeline
from tests.solvers.helpers import (
    DAY,
    TIMESTAMPS,
    Status,
    assert_allocation,
    assert_empty_assignment,
    assert_valid_schedule,
    compute_exact_penalty,
    make_exam,
    make_problem,
    make_rooms,
)


def _run_aco_pipeline(problem, params, *, budget=None, base_seed=42, callback=None):
    return solvers.solve_timetable(
        problem,
        params.aco,
        params.eval,
        improver=params.ls,
        room_params=params.room_assignment,
        budget=budget,
        base_seed=base_seed,
        callback=callback,
    )


@pytest.mark.parametrize("whole_timetable", [False, True])
def test_slot_search_reports_not_found_and_progress_without_a_schedule(
    whole_timetable, default_solver_params
):
    params = default_solver_params
    sec1 = solvers.ExamSection("MIL001_1", ["24000001", "24000002"], ["EDGE-R001"])
    sec2 = solvers.ExamSection("PE1002_1", ["24000002", "24000003"], ["EDGE-R001"])
    exams = [
        solvers.Exam("MIL001", 1, [sec1], [0]),
        solvers.Exam("PE1002", 1, [sec2], [0]),
    ]
    problem = solvers.ProblemData(exams, [solvers.Room("EDGE-R001", 30)])
    params.aco.num_iterations = 2
    params.aco.num_ants = 2
    progress = []

    def callback(iteration, _elapsed, penalty):
        progress.append((iteration, penalty))

    if whole_timetable:
        timetable = _run_aco_pipeline(problem, params, callback=callback)
        assert timetable.rooms is None
        result = timetable.slots
    else:
        result = solvers.construct_slots(problem, params.aco, params.eval, callback=callback)

    assert progress == [(1, inf), (2, inf)]
    assert not result.is_found
    assert result.schedule == []
    assert result.penalty == inf


def test_pipeline_callback_exception_propagates_and_problem_stays_reusable(
    default_solver_params,
):
    params = default_solver_params
    exam = solvers.Exam("E0", 3, [solvers.ExamSection("S0", ["a"], ["R0"])], [0])
    problem = solvers.ProblemData([exam], [solvers.Room("R0", 10)])
    params.aco.num_ants = 2
    params.aco.num_iterations = 2

    def failing_callback(iteration, elapsed, penalty):
        raise RuntimeError("pipeline callback failed")

    with pytest.raises(RuntimeError, match="pipeline callback failed"):
        _run_aco_pipeline(problem, params, base_seed=42, callback=failing_callback)

    recovered = _run_aco_pipeline(problem, params, base_seed=42)
    assert recovered.slots.is_found
    assert recovered.slots.schedule == [0]
    assert recovered.rooms is not None
    assert recovered.rooms.status == Status.OPTIMAL


def test_pipeline_cancellation_skips_local_search_and_returns_partial_best(
    large_problem_data,
):
    exams, _, rooms, params = large_problem_data
    params.aco.num_ants = 10
    params.aco.num_iterations = 5
    params.ls.max_improvements = 100
    problem = solvers.ProblemData(exams, rooms)

    seen_iterations = []

    def cancel_after_one(iteration, _elapsed, _penalty):
        seen_iterations.append(iteration)
        return False

    timetable = _run_aco_pipeline(problem, params, base_seed=42, callback=cancel_after_one)
    assert seen_iterations == [1]
    assert timetable.slots.is_found
    assert timetable.slots.is_stopped_early
    assert timetable.slots.iterations == 1
    assert timetable.rooms is not None
    assert timetable.rooms.is_found


def test_pipeline_zero_callback_result_cancels_like_native_callback():
    problem = solvers.ProblemData(
        [solvers.Exam("E0", 3, [solvers.ExamSection("S0", ["a"], ["R0"])], [0])],
        [solvers.Room("R0", 10)],
    )
    timetable = solvers.solve_timetable(
        problem,
        solvers.AntColonyOptimization(num_iterations=5, num_ants=1),
        solvers.EvaluationParams(),
        callback=cast(solvers.ProgressCallback, lambda *_: 0),
    )

    assert timetable.slots.is_stopped_early
    assert timetable.slots.iterations == 1


def test_pipeline_cancellation_during_local_search_stops_early_and_assigns_rooms(
    large_problem_data,
):
    exams, _, rooms, helper_params = large_problem_data
    helper_params.aco.num_ants = 6
    helper_params.aco.num_iterations = 2
    helper_params.ls.max_improvements = 100_000
    helper_params.ls.patience = 100_000
    problem = solvers.ProblemData(exams, rooms)

    seen_iterations = []

    def cancel_inside_local_search(iteration, _elapsed, _penalty):
        seen_iterations.append(iteration)
        return iteration <= 2

    timetable = _run_aco_pipeline(
        problem, helper_params, base_seed=42, callback=cancel_inside_local_search
    )
    assert len(seen_iterations) == 3
    assert seen_iterations[:2] == [1, 2]
    assert seen_iterations[2] > 2
    assert timetable.slots.is_found
    assert timetable.slots.is_stopped_early
    assert timetable.slots.iterations > 2
    assert_valid_schedule(problem, exams, timetable.slots.schedule)
    assert timetable.slots.penalty == pytest.approx(
        compute_exact_penalty(
            problem,
            exams,
            timetable.slots.schedule,
            helper_params.eval.penalty_decay_base,
        )
    )
    assert timetable.rooms is not None
    assert timetable.rooms.is_found


@pytest.mark.parametrize(
    ("constructor", "improver", "slot_limit", "improver_iterations"),
    [
        pytest.param(
            solvers.AntColonyOptimization(num_iterations=3, num_ants=10),
            solvers.LocalSearch(max_improvements=100_000, patience=100_000),
            2,
            100_000,
            id="aco_local_search",
        ),
        pytest.param(
            solvers.DsaturConstruction(candidate_list_size=3, max_retries=20),
            solvers.TabuSearch(num_iterations=100_000, candidate_list_size=24),
            1,
            100_000,
            id="dsatur_tabu",
        ),
    ],
)
def test_pipeline_respects_separate_improver_budget(
    constructor, improver, slot_limit, improver_iterations, large_problem_data
):
    exams, _, rooms, helper_params = large_problem_data
    problem = solvers.ProblemData(exams, rooms)

    timetable = solvers.solve_timetable(
        problem,
        constructor,
        helper_params.eval,
        improver=improver,
        room_params=helper_params.room_assignment,
        improver_budget=solvers.SearchBudget(time_limit=1e-4),
        base_seed=42,
    )
    assert timetable.slots.is_found
    assert timetable.slots.is_stopped_early
    assert timetable.slots.iterations < slot_limit + improver_iterations
    assert_valid_schedule(problem, exams, timetable.slots.schedule)
    assert timetable.rooms is not None
    assert timetable.rooms.is_found


def test_pipeline_determinism_with_same_seed(large_problem_data):
    exams, _, rooms, hp = large_problem_data
    hp.aco.num_ants = 10
    hp.aco.num_iterations = 2
    hp.ls.max_improvements = 20
    hp.ls.patience = 50
    problem = solvers.ProblemData(exams, rooms)

    first = _run_aco_pipeline(problem, hp, base_seed=321)
    second = _run_aco_pipeline(problem, hp, base_seed=321)

    assert first.slots.is_found
    assert second.slots.is_found
    assert first.slots.schedule == second.slots.schedule
    assert first.slots.penalty == second.slots.penalty
    assert first.rooms.status == second.rooms.status
    assert (first.rooms.room_count, first.rooms.unused_capacity) == (
        second.rooms.room_count,
        second.rooms.unused_capacity,
    )


def test_standalone_slot_algorithms_match_full_pipeline(default_solver_params):
    params = default_solver_params
    exams = [make_exam(0, 5, ["R0", "R1"]), make_exam(1, 5, ["R0", "R1"])]
    capacities = [10, 10]
    params.aco.num_ants = 2
    params.aco.num_iterations = 1
    problem = make_problem(exams, capacities)

    slots = solvers.construct_slots(problem, params.aco, params.eval)
    assert slots.is_found
    improved = solvers.improve_slots(problem, slots.schedule, params.ls, params.eval)
    assert improved.is_found

    for result in (slots, improved):
        assignment = solvers.assign_rooms(problem, result.schedule, params.room_assignment)
        assert assignment.status == Status.OPTIMAL
        assert_allocation(assignment, result.schedule, exams, capacities)

    timetable = _run_aco_pipeline(problem, params)
    assert timetable.slots.schedule == improved.schedule
    assert timetable.slots.penalty == improved.penalty


def test_pipeline_uses_an_immutable_problem_and_returns_independent_results(
    default_solver_params,
):
    params = default_solver_params
    exams = [make_exam(0, 5, ["R0"]), make_exam(1, 5, ["R1"])]
    rooms = make_rooms([10, 10])
    params.aco.num_ants = 2
    params.aco.num_iterations = 1
    problem = solvers.ProblemData(exams, rooms)

    rooms[0]  # immutable Room cannot be mutated after ProblemData construction
    rooms.clear()
    exams.clear()
    timetable = _run_aco_pipeline(problem, params)
    slots, assignment = timetable.slots, timetable.rooms
    del timetable, problem, exams, rooms

    assert slots.is_found
    schedule = slots.schedule
    assert len(schedule) == 2
    schedule.clear()
    assert len(slots.schedule) == 2
    assert assignment.status == Status.OPTIMAL
    assert assignment.rooms_for_section(0) == [0]
    assert assignment.rooms_for_section(1) == [1]
    assert (assignment.room_count, assignment.unused_capacity) == (2, 10)


def test_pipeline_snapshots_hyperparameters_for_every_stage(default_solver_params):
    params = default_solver_params
    exams = [
        solvers.Exam("E0", 3, [solvers.ExamSection("S0", ["shared"], ["R0"])], [TIMESTAMPS[0]]),
        solvers.Exam("E1", 3, [solvers.ExamSection("S1", ["shared"], ["R0"])], [TIMESTAMPS[1]]),
    ]
    params.aco.num_ants = 2
    params.aco.num_iterations = 1
    params.eval.penalty_decay_base = 8.0
    problem = make_problem(exams, [10])
    progress = []

    def callback(iteration, _elapsed, penalty):
        progress.append((iteration, penalty))
        params.aco.num_iterations = 2
        params.eval.penalty_decay_base = 2.0
        params.room_assignment.slot_time_limit = 1e-300

    timetable = _run_aco_pipeline(problem, params, callback=callback)
    assert timetable.slots.schedule == [0, 1]
    assert timetable.slots.penalty == pytest.approx(3.0)
    assert progress == [(1, timetable.slots.penalty)]
    assert timetable.rooms.status == Status.OPTIMAL

    repeated = _run_aco_pipeline(problem, params)
    assert repeated.slots.schedule == timetable.slots.schedule
    assert repeated.slots.penalty == pytest.approx(6.0 * 2.0 ** (-1.0 / 3.0))
    assert_empty_assignment(repeated.rooms, Status.UNKNOWN)


def test_pipeline_reports_bin_packing_room_infeasibility_without_repairing_slots(
    default_solver_params,
):
    # Three 5-student sections in rooms [7, 5, 4] pass Stage-1 exact bounds
    # (exact min seats 5*3 = 15 <= 16, min rooms 3 <= 3), yet cannot be packed into separate rooms
    # by OR-Tools because R2 only seats 4 < 5.
    params = default_solver_params
    exams = [
        make_exam(0, 5, ["R0", "R1", "R2"], [TIMESTAMPS[0]]),
        make_exam(1, 5, ["R0", "R1", "R2"], [TIMESTAMPS[0]]),
        make_exam(2, 5, ["R0", "R1", "R2"], [TIMESTAMPS[0]]),
    ]
    rooms = make_rooms([7, 5, 4])
    params.aco.num_ants = 2
    params.aco.num_iterations = 1
    problem = solvers.ProblemData(exams, rooms)
    timetable = _run_aco_pipeline(problem, params)

    assert timetable.slots.schedule == [0, 0, 0]
    assert timetable.slots.penalty == 0.0
    assert_empty_assignment(timetable.rooms, Status.INFEASIBLE)


@pytest.mark.parametrize("probability", [0.0, 1.0])
def test_valid_parameter_boundaries_work_through_the_pipeline(probability, default_solver_params):
    params = default_solver_params
    params.aco.num_ants = 2
    params.aco.num_iterations = 1
    params.aco.alpha = 0.0
    params.aco.beta = 0.0
    params.aco.rho = probability
    params.aco.set_tau_bounds(2.0, 3.0)
    params.ls.set_move_weights(probability, 1.0 - probability, 0.0)
    params.ls.max_improvements = 0
    params.ls.patience = 0
    exam = solvers.Exam("E", 3, [solvers.ExamSection("S", ["student"], ["R0"])], [0])
    problem = solvers.ProblemData([exam], [solvers.Room("R0", 10)])
    timetable = _run_aco_pipeline(problem, params)
    assert timetable.slots.schedule == [0]
    assert timetable.rooms is not None
    assert timetable.rooms.status == Status.OPTIMAL
    assert timetable.rooms.rooms_for_section(0) == [0]


def test_multi_section_exam_conflicts_and_sorted_section_room_mapping(
    default_solver_params,
):
    params = default_solver_params
    sec_big = solvers.ExamSection("E0_S2", [f"big_{i}" for i in range(30)], ["R_BIG"])
    sec_small = solvers.ExamSection("E0_S1", ["shared"] + [f"s_{i}" for i in range(9)], ["R_SMALL"])
    e0 = solvers.Exam("E0", 3, [sec_big, sec_small], [0, DAY])
    e1 = solvers.Exam("E1", 3, [solvers.ExamSection("E1_S1", ["shared"], ["R_SMALL"])], [0, DAY])

    rooms = [solvers.Room("R_BIG", 30), solvers.Room("R_SMALL", 10)]
    problem = solvers.ProblemData([e0, e1], rooms)
    assert problem.sections.codes == ["E0_S1", "E0_S2", "E1_S1"]
    assert problem.rooms.codes == ["R_BIG", "R_SMALL"]

    params.aco.num_ants = 4
    params.aco.num_iterations = 2
    timetable = _run_aco_pipeline(problem, params, base_seed=7)

    assert timetable.slots.is_found
    assert_valid_schedule(problem, [e0, e1], timetable.slots.schedule)
    assert timetable.slots.penalty == pytest.approx(
        compute_exact_penalty(
            problem, [e0, e1], timetable.slots.schedule, params.eval.penalty_decay_base
        )
    )
    assert timetable.rooms is not None
    assert timetable.rooms.status == Status.OPTIMAL
    assert [problem.rooms.codes[r] for r in timetable.rooms.rooms_for_section(0)] == ["R_SMALL"]
    assert [problem.rooms.codes[r] for r in timetable.rooms.rooms_for_section(1)] == ["R_BIG"]
    assert [problem.rooms.codes[r] for r in timetable.rooms.rooms_for_section(2)] == ["R_SMALL"]


def test_sparse_and_negative_timestamps_solve_optimally_through_pipeline(
    default_solver_params,
):
    params = default_solver_params
    e0 = solvers.Exam("E0", 2, [solvers.ExamSection("S0", ["shared"], ["R0"])], [2 * DAY, -DAY])
    e1 = solvers.Exam("E1", 4, [solvers.ExamSection("S1", ["shared"], ["R0"])], [2 * DAY, 0])
    problem = solvers.ProblemData([e0, e1], [solvers.Room("R0", 10)])

    params.aco.num_ants = 10
    params.aco.num_iterations = 5
    params.ls.max_improvements = 50
    params.ls.patience = 100
    timetable = _run_aco_pipeline(problem, params, base_seed=19)

    assert timetable.slots.is_found
    assert_valid_schedule(problem, [e0, e1], timetable.slots.schedule)
    assert timetable.slots.penalty == pytest.approx(
        compute_exact_penalty(
            problem, [e0, e1], timetable.slots.schedule, params.eval.penalty_decay_base
        )
    )
    assert timetable.slots.schedule == [0, 2]


def test_pipeline_merges_primary_and_local_search_telemetry(large_problem_data):
    exams, _, rooms, hp = large_problem_data
    problem = solvers.ProblemData(exams, rooms)
    hp.aco.num_ants = 15
    hp.aco.num_iterations = 4
    hp.ls.max_improvements = 150
    hp.ls.patience = 400

    aco_only = solvers.construct_slots(problem, hp.aco, hp.eval, base_seed=77)
    ls_only = solvers.improve_slots(problem, aco_only.schedule, hp.ls, hp.eval, base_seed=77)

    events = []

    def track(iteration, elapsed, penalty):
        events.append((iteration, elapsed, penalty))

    merged = solvers.solve_timetable(
        problem,
        hp.aco,
        hp.eval,
        improver=hp.ls,
        room_params=hp.room_assignment,
        base_seed=77,
        callback=track,
    )

    assert merged.slots.is_found
    assert merged.slots.schedule == ls_only.schedule
    assert merged.slots.penalty == ls_only.penalty
    assert merged.slots.iterations == aco_only.iterations + ls_only.iterations
    assert merged.slots.elapsed_seconds >= 0.0

    history_times = [point.elapsed_seconds for point in merged.slots.history]
    history_penalties = [point.penalty for point in merged.slots.history]
    assert history_times == sorted(history_times)
    assert history_times[-1] <= merged.slots.elapsed_seconds
    assert all(a > b for a, b in zip(history_penalties, history_penalties[1:]))
    assert history_penalties[0] == aco_only.history[0].penalty
    assert history_penalties[-1] == ls_only.penalty

    assert len(events) >= aco_only.iterations
    callback_iterations, callback_times, callback_penalties = zip(*events)
    assert callback_iterations[: aco_only.iterations] == tuple(range(1, aco_only.iterations + 1))
    assert callback_times == tuple(sorted(callback_times))
    assert callback_times[-1] <= merged.slots.elapsed_seconds
    assert callback_penalties == tuple(sorted(callback_penalties, reverse=True))
    assert callback_penalties[-1] == ls_only.penalty


def test_pipeline_snapshots_slot_params_inside_callback():
    exams = [
        solvers.Exam("E0", 3, [solvers.ExamSection("S0", ["shared"], ["R0"])], [0]),
        solvers.Exam("E1", 3, [solvers.ExamSection("S1", ["shared"], ["R0"])], [0]),
    ]
    problem = solvers.ProblemData(exams, [solvers.Room("R0", 10)])
    aco = solvers.AntColonyOptimization(num_iterations=1, num_ants=2)

    seen_iterations = []

    def mutate_slot_params(iteration, _elapsed, _penalty):
        seen_iterations.append(iteration)
        aco.num_iterations = 5

    result = solvers.solve_timetable(
        problem,
        aco,
        solvers.EvaluationParams(),
        callback=mutate_slot_params,
    )
    assert not result.slots.is_found
    assert result.rooms is None
    assert seen_iterations == [1]


def test_validate_schedule_accepts_valid_and_rejects_invalid_schedules():
    e0 = solvers.Exam("E0", 3, [solvers.ExamSection("S0", ["shared"], ["R0"])], [0, DAY])
    e1 = solvers.Exam("E1", 3, [solvers.ExamSection("S1", ["shared"], ["R0"])], [0])
    problem = solvers.ProblemData([e0, e1], [solvers.Room("R0", 10)])

    solvers.validate_schedule(problem, [1, 0])

    with pytest.raises(ValueError, match="Schedule length"):
        solvers.validate_schedule(problem, [1])
    with pytest.raises(ValueError, match="ineligible slot"):
        solvers.validate_schedule(problem, [0, 1])
    with pytest.raises(ValueError, match="conflict"):
        solvers.validate_schedule(problem, [0, 0])


def test_pipeline_handles_not_found_slots_and_room_failures(default_solver_params):
    params = default_solver_params
    e0 = solvers.Exam("E0", 3, [solvers.ExamSection("S0", ["shared"], ["R0"])], [0])
    e1 = solvers.Exam("E1", 3, [solvers.ExamSection("S1", ["shared"], ["R0"])], [0])
    infeasible_problem = solvers.ProblemData([e0, e1], [solvers.Room("R0", 10)])
    params.aco.num_ants = 2
    params.aco.num_iterations = 1

    unfound_timetable = _run_aco_pipeline(infeasible_problem, params)
    assert not unfound_timetable.slots.is_found
    assert unfound_timetable.rooms is None

    feasible_problem = solvers.ProblemData([e0], [solvers.Room("R0", 10)])
    found_timetable = _run_aco_pipeline(feasible_problem, params, base_seed=77)
    assert found_timetable.slots.is_found
    assert found_timetable.slots.schedule == [0]
    assert found_timetable.rooms is not None
    assert found_timetable.rooms.status == Status.OPTIMAL
    assert found_timetable.rooms.rooms_for_section(0) == [0]


def test_solve_timetable_propagates_unified_base_seed_to_room_assignment(
    default_solver_params,
):
    hp = default_solver_params
    rooms = [solvers.Room(f"R{i:02d}", 40) for i in range(12)]
    room_codes = [room.code for room in rooms]
    exams = [
        solvers.Exam(
            f"E{i}",
            3,
            [solvers.ExamSection(f"E{i}_S0", [f"S{i}_{k}" for k in range(20)], room_codes)],
            TIMESTAMPS,
        )
        for i in range(8)
    ]
    problem = solvers.ProblemData(exams, rooms)
    hp.aco.num_ants = 6
    hp.aco.num_iterations = 2
    hp.ls.max_improvements = 10
    hp.ls.patience = 20

    seed = 2026
    full = _run_aco_pipeline(problem, hp, base_seed=seed)
    slots = solvers.construct_slots(problem, hp.aco, hp.eval, base_seed=seed)
    improved = solvers.improve_slots(problem, slots.schedule, hp.ls, hp.eval, base_seed=seed)
    rooms_only = solvers.assign_rooms(
        problem, improved.schedule, hp.room_assignment, base_seed=seed
    )

    assert full.slots.is_found
    assert full.slots.schedule == improved.schedule
    assert full.rooms is not None
    assert rooms_only.is_found
    assert full.rooms.status == rooms_only.status
    assert [full.rooms.rooms_for_section(i) for i in range(problem.sections.count)] == [
        rooms_only.rooms_for_section(i) for i in range(problem.sections.count)
    ]


def test_pipeline_preserves_found_slots_when_rooms_fail_or_time_out(
    default_solver_params,
):
    params = default_solver_params
    infeasible_exams = [
        make_exam(0, 5, ["R0", "R1", "R2"], [0]),
        make_exam(1, 5, ["R0", "R1", "R2"], [0]),
        make_exam(2, 5, ["R0", "R1", "R2"], [0]),
    ]
    problem = solvers.ProblemData(
        infeasible_exams,
        [solvers.Room("R0", 7), solvers.Room("R1", 5), solvers.Room("R2", 4)],
    )
    params.aco.num_ants = 2
    params.aco.num_iterations = 1

    infeasible_timetable = solvers.solve_timetable(
        problem,
        params.aco,
        params.eval,
        room_params=params.room_assignment,
        base_seed=42,
    )
    assert infeasible_timetable.slots.is_found
    assert infeasible_timetable.slots.schedule == [0, 0, 0]
    assert infeasible_timetable.rooms is not None
    assert_empty_assignment(infeasible_timetable.rooms, Status.INFEASIBLE)

    e0 = solvers.Exam(
        "E0", 3, [solvers.ExamSection("S0", [f"a{i}" for i in range(15)], ["R0"])], [0]
    )
    ok_problem = solvers.ProblemData([e0], [solvers.Room("R0", 20)])
    tiny_rooms = solvers.RoomAssignmentParams(slot_time_limit=1e-300)
    timeout_timetable = solvers.solve_timetable(
        ok_problem,
        params.aco,
        params.eval,
        room_params=tiny_rooms,
        base_seed=42,
    )
    assert timeout_timetable.slots.is_found
    assert timeout_timetable.slots.schedule == [0]
    assert timeout_timetable.rooms is not None
    assert_empty_assignment(timeout_timetable.rooms, Status.UNKNOWN)


@pytest.mark.parametrize("base_seed", [0, 2**64 - 1])
def test_solve_timetable_is_deterministic_at_64bit_seed_boundaries(
    base_seed, default_solver_params
):
    hp = default_solver_params
    rooms = [solvers.Room(f"R{i:02d}", 30, "TTT" if i < 2 else "KM") for i in range(4)]
    codes = [room.code for room in rooms]
    exams = [
        solvers.Exam(
            f"E{i}",
            2 + (i % 3),
            [
                solvers.ExamSection(
                    f"E{i}_S0", [f"u_{i}_{k}" for k in range(10)] + ["shared"], codes
                )
            ],
            [0, DAY, 2 * DAY, 3 * DAY],
        )
        for i in range(4)
    ]
    problem = solvers.ProblemData(exams, rooms)
    hp.aco.num_ants = 6
    hp.aco.num_iterations = 3
    hp.ls.max_improvements = 20
    hp.ls.patience = 40

    first = _run_aco_pipeline(problem, hp, base_seed=base_seed)
    second = _run_aco_pipeline(problem, hp, base_seed=base_seed)

    assert first.slots.is_found
    assert second.slots.is_found
    assert first.slots.schedule == second.slots.schedule
    assert first.slots.penalty == second.slots.penalty
    assert_valid_schedule(problem, exams, first.slots.schedule)
    assert first.rooms is not None
    assert second.rooms is not None
    assert first.rooms.status == Status.OPTIMAL
    assert [first.rooms.rooms_for_section(i) for i in range(4)] == [
        second.rooms.rooms_for_section(i) for i in range(4)
    ]
    assert_allocation(
        first.rooms,
        first.slots.schedule,
        exams,
        [r.capacity for r in rooms],
        [r.campus for r in rooms],
        codes,
    )


def test_construct_then_tabu_improve_and_assign_rooms_pipeline(large_problem_data):
    exams, _, rooms, helper_params = large_problem_data
    problem = solvers.ProblemData(exams, rooms)

    constructed = solvers.construct_slots(
        problem,
        solvers.DsaturConstruction(),
        helper_params.eval,
        base_seed=42,
    )
    assert constructed.is_found

    tabu_params = solvers.TabuSearch(num_iterations=15, candidate_list_size=24)
    improved = solvers.improve_slots(
        problem,
        constructed.schedule,
        tabu_params,
        helper_params.eval,
        base_seed=42,
    )
    assert improved.is_found
    assert improved.iterations == 15
    assert improved.penalty <= constructed.penalty
    assert_valid_schedule(problem, exams, improved.schedule)

    room_assignment = solvers.assign_rooms(
        problem,
        improved.schedule,
        helper_params.room_assignment,
        base_seed=42,
    )
    assert room_assignment.is_found
    assert_allocation(
        room_assignment,
        improved.schedule,
        exams,
        [room.capacity for room in rooms],
        [room.campus for room in rooms],
        [room.code for room in rooms],
    )


def test_constructor_bindings_and_pipeline_accept_default_parameters():
    exams = [
        make_exam(0, 4, ["R0", "R1"], [0, DAY]),
        make_exam(1, 4, ["R0", "R1"], [0, DAY]),
    ]
    problem = make_problem(exams, [10, 10])

    constructed_default = solvers.construct_slots(problem)
    constructed_explicit = solvers.construct_slots(
        problem, solvers.DsaturConstruction(), solvers.EvaluationParams()
    )
    assert constructed_default.is_found
    assert constructed_default.schedule == constructed_explicit.schedule
    assert constructed_default.penalty == constructed_explicit.penalty

    aco_default = solvers.construct_slots(problem, solvers.AntColonyOptimization())
    aco_explicit = solvers.construct_slots(
        problem, solvers.AntColonyOptimization(), solvers.EvaluationParams()
    )
    assert aco_default.is_found
    assert aco_default.schedule == aco_explicit.schedule
    assert aco_default.penalty == aco_explicit.penalty

    ls_default = solvers.improve_slots(problem, constructed_default.schedule)
    assert ls_default.is_found
    tabu_default = solvers.improve_slots(
        problem, constructed_default.schedule, solvers.TabuSearch()
    )
    assert tabu_default.is_found

    slots_default = solvers.solve_slots(problem)
    assert slots_default.is_found
    assert slots_default.schedule == constructed_default.schedule
    assert slots_default.penalty == constructed_default.penalty

    timetable_default = solvers.solve_timetable(problem, improver=solvers.TabuSearch())
    assert timetable_default.slots.is_found
    assert timetable_default.rooms is not None
    assert timetable_default.rooms.status == Status.OPTIMAL


def test_solve_slots_skips_room_assignment_and_dispatches_configs(monkeypatch, large_problem_data):
    exams, _, rooms, helper_params = large_problem_data
    problem = solvers.ProblemData(exams, rooms)

    def fail_assign_rooms(*_args, **_kwargs):
        raise AssertionError("solve_slots must not invoke assign_rooms")

    monkeypatch.setattr(pipeline, "assign_rooms", fail_assign_rooms)

    stage_1a = solvers.construct_slots(
        problem,
        solvers.AntColonyOptimization(num_iterations=3, num_ants=10),
        helper_params.eval,
        base_seed=77,
    )
    stage_1b = solvers.improve_slots(
        problem,
        stage_1a.schedule,
        solvers.SimulatedAnnealing(num_iterations=200),
        helper_params.eval,
        base_seed=77,
    )

    result = solvers.solve_slots(
        problem,
        solvers.AntColonyOptimization(num_iterations=3, num_ants=10),
        helper_params.eval,
        improver=solvers.SimulatedAnnealing(num_iterations=200),
        base_seed=77,
    )
    assert isinstance(result, solvers.SlotResult)
    assert result.is_found
    assert result.schedule == stage_1b.schedule
    assert result.penalty == stage_1b.penalty
    assert result.iterations == stage_1a.iterations + stage_1b.iterations


@pytest.mark.parametrize(
    "make_constructor",
    [
        pytest.param(
            lambda: solvers.DsaturConstruction(candidate_list_size=3, max_retries=20),
            id="dsatur",
        ),
        pytest.param(
            lambda: solvers.AntColonyOptimization(num_iterations=3, num_ants=10),
            id="ant_colony",
        ),
    ],
)
@pytest.mark.parametrize(
    "make_improver",
    [
        pytest.param(
            lambda: solvers.LocalSearch(max_improvements=40, patience=120),
            id="local_search",
        ),
        pytest.param(
            lambda: solvers.TabuSearch(num_iterations=15, candidate_list_size=24),
            id="tabu_search",
        ),
        pytest.param(
            lambda: solvers.SimulatedAnnealing(num_iterations=100),
            id="simulated_annealing",
        ),
        pytest.param(
            lambda: solvers.LateAcceptance(num_iterations=100, history_length=20),
            id="late_acceptance",
        ),
        pytest.param(
            lambda: solvers.GreatDeluge(num_iterations=100, initial_level_factor=1.1),
            id="great_deluge",
        ),
    ],
)
def test_solve_timetable_composes_all_constructors_and_improvers(
    make_constructor, make_improver, large_problem_data
):
    exams, _, rooms, helper_params = large_problem_data
    problem = solvers.ProblemData(exams, rooms)
    constructor = make_constructor()
    improver = make_improver()
    seed = 77

    stage_1a = solvers.construct_slots(problem, constructor, helper_params.eval, base_seed=seed)
    assert stage_1a.is_found
    stage_1b = solvers.improve_slots(
        problem,
        stage_1a.schedule,
        improver,
        helper_params.eval,
        base_seed=seed,
    )
    assert stage_1b.is_found
    standalone_rooms = solvers.assign_rooms(
        problem, stage_1b.schedule, helper_params.room_assignment, base_seed=seed
    )

    events = []
    timetable = solvers.solve_timetable(
        problem,
        constructor,
        helper_params.eval,
        improver=improver,
        room_params=helper_params.room_assignment,
        base_seed=seed,
        callback=lambda iteration, elapsed, penalty: events.append((iteration, elapsed, penalty)),
    )

    assert timetable.slots.is_found
    assert_valid_schedule(problem, exams, timetable.slots.schedule)
    assert timetable.slots.schedule == stage_1b.schedule
    assert timetable.slots.penalty == pytest.approx(
        compute_exact_penalty(
            problem,
            exams,
            timetable.slots.schedule,
            helper_params.eval.penalty_decay_base,
        )
    )
    assert timetable.slots.penalty == stage_1b.penalty
    assert timetable.slots.iterations == stage_1a.iterations + stage_1b.iterations
    assert timetable.slots.elapsed_seconds >= 0.0

    history_times = [point.elapsed_seconds for point in timetable.slots.history]
    history_penalties = [point.penalty for point in timetable.slots.history]
    assert history_times
    assert history_times[0] >= 0.0
    assert history_times == sorted(history_times)
    assert history_times[-1] <= timetable.slots.elapsed_seconds
    assert all(earlier > later for earlier, later in zip(history_penalties, history_penalties[1:]))
    assert history_penalties[0] == stage_1a.history[0].penalty
    assert history_penalties[-1] == stage_1b.penalty

    assert len(events) >= stage_1a.iterations
    callback_iterations, callback_times, callback_penalties = zip(*events)
    assert callback_iterations == tuple(sorted(callback_iterations))
    assert callback_times[0] >= 0.0
    assert callback_times == tuple(sorted(callback_times))
    assert callback_times[-1] <= timetable.slots.elapsed_seconds
    assert callback_penalties == tuple(sorted(callback_penalties, reverse=True))

    assert timetable.rooms is not None
    assert timetable.rooms.is_found
    assert timetable.rooms.status == standalone_rooms.status
    assert [
        timetable.rooms.rooms_for_section(section_index)
        for section_index in range(problem.sections.count)
    ] == [
        standalone_rooms.rooms_for_section(section_index)
        for section_index in range(problem.sections.count)
    ]
    assert_allocation(
        timetable.rooms,
        timetable.slots.schedule,
        exams,
        [room.capacity for room in rooms],
        [room.campus for room in rooms],
        [room.code for room in rooms],
    )


@pytest.mark.parametrize(
    "make_improver",
    [
        pytest.param(
            lambda: solvers.LocalSearch(max_improvements=40, patience=120),
            id="local_search",
        ),
        pytest.param(
            lambda: solvers.TabuSearch(num_iterations=15, candidate_list_size=24),
            id="tabu_search",
        ),
    ],
)
def test_pipeline_stage_1a_cancellation_skips_improver_and_assigns_rooms(
    make_improver, large_problem_data
):
    exams, _, rooms, helper_params = large_problem_data
    problem = solvers.ProblemData(exams, rooms)
    seen_iterations = []

    def cancel_after_first(iteration, _elapsed, _penalty):
        seen_iterations.append(iteration)
        return False

    timetable = solvers.solve_timetable(
        problem,
        solvers.DsaturConstruction(candidate_list_size=3, max_retries=20),
        helper_params.eval,
        improver=make_improver(),
        room_params=helper_params.room_assignment,
        base_seed=42,
        callback=cancel_after_first,
    )

    assert seen_iterations == [1]
    assert timetable.slots.is_found
    assert timetable.slots.is_stopped_early
    assert timetable.slots.iterations == 1
    assert_valid_schedule(problem, exams, timetable.slots.schedule)
    assert timetable.rooms is not None
    assert timetable.rooms.is_found


def test_pipeline_cancellation_during_tabu_improver_assigns_rooms(large_problem_data):
    exams, _, rooms, helper_params = large_problem_data
    problem = solvers.ProblemData(exams, rooms)
    tabu_params = solvers.TabuSearch(num_iterations=200, candidate_list_size=24)
    seen_iterations = []

    def cancel_inside_tabu(iteration, _elapsed, _penalty):
        seen_iterations.append(iteration)
        return iteration <= 1

    timetable = solvers.solve_timetable(
        problem,
        solvers.DsaturConstruction(candidate_list_size=3, max_retries=20),
        helper_params.eval,
        improver=tabu_params,
        room_params=helper_params.room_assignment,
        base_seed=42,
        callback=cancel_inside_tabu,
    )

    assert seen_iterations[0] == 1
    assert seen_iterations[-1] > 1
    assert timetable.slots.is_found
    assert timetable.slots.is_stopped_early
    assert timetable.slots.iterations == seen_iterations[-1]
    assert_valid_schedule(problem, exams, timetable.slots.schedule)
    assert timetable.rooms is not None
    assert timetable.rooms.is_found
    assert timetable.rooms.elapsed_seconds >= 0.0


def test_pipeline_snapshots_improver_params_before_stage_1b(large_problem_data):
    exams, _, rooms, helper_params = large_problem_data
    problem = solvers.ProblemData(exams, rooms)
    tabu_params = solvers.TabuSearch(num_iterations=5, candidate_list_size=16)

    def mutate_improver_params(iteration, _elapsed, _penalty):
        if iteration == 1:
            tabu_params.num_iterations = 80

    timetable = solvers.solve_timetable(
        problem,
        solvers.DsaturConstruction(candidate_list_size=3, max_retries=20),
        helper_params.eval,
        improver=tabu_params,
        room_params=helper_params.room_assignment,
        base_seed=42,
        callback=mutate_improver_params,
    )

    assert timetable.slots.is_found
    assert timetable.slots.iterations == 1 + 5


def test_pipeline_validates_stage_configs_and_improver_budget():
    exam = make_exam(0, 4, ["R0"], [0])
    problem = make_problem([exam], [10])

    with pytest.raises(ValueError, match="improver_budget requires an improver config"):
        solvers.solve_slots(
            problem,
            improver_budget=solvers.SearchBudget(time_limit=1.0),
        )

    with pytest.raises(ValueError, match="improver_budget requires an improver config"):
        solvers.solve_timetable(
            problem,
            improver_budget=solvers.SearchBudget(time_limit=1.0),
        )

    with pytest.raises(TypeError, match="constructor must be a Stage-1a config"):
        solvers.solve_slots(problem, cast(Any, solvers.TabuSearch()))

    with pytest.raises(TypeError, match="improver must be a Stage-1b config"):
        solvers.solve_slots(problem, improver=cast(Any, solvers.DsaturConstruction()))


def test_solve_slots_respects_independent_stage_budgets(monkeypatch, large_problem_data):
    exams, _, rooms, helper_params = large_problem_data
    problem = solvers.ProblemData(exams, rooms)
    initial = solvers.construct_slots(
        problem,
        solvers.DsaturConstruction(candidate_list_size=3, max_retries=20),
        helper_params.eval,
        base_seed=42,
    )
    assert initial.is_found

    # Stage-1a exhausts its 50ms budget deterministically while generous improver_budget
    # still lets Stage-1b run all 5 iterations independently.
    exhausted_stage_1a = solvers.SlotResult(
        schedule=initial.schedule,
        penalty=initial.penalty,
        elapsed_seconds=0.08,
        iterations=1,
        is_stopped_early=True,
        history=initial.history,
    )
    with monkeypatch.context() as scoped_monkeypatch:
        scoped_monkeypatch.setattr(
            pipeline, "construct_slots", lambda *_args, **_kwargs: exhausted_stage_1a
        )
        stage_1a_capped = solvers.solve_slots(
            problem,
            solvers.AntColonyOptimization(num_iterations=10_000, num_ants=4),
            helper_params.eval,
            improver=solvers.TabuSearch(num_iterations=5, candidate_list_size=16),
            budget=solvers.SearchBudget(time_limit=0.05),
            improver_budget=solvers.SearchBudget(time_limit=5.0),
            base_seed=42,
        )
    assert stage_1a_capped.is_found
    assert stage_1a_capped.is_stopped_early
    assert stage_1a_capped.iterations == 1 + 5
    assert_valid_schedule(problem, exams, stage_1a_capped.schedule)

    # Generous Stage-1a budget completes ACO while tight improver_budget caps Stage-1b.
    stage_1b_capped = solvers.solve_slots(
        problem,
        solvers.AntColonyOptimization(num_iterations=2, num_ants=6),
        helper_params.eval,
        improver=solvers.TabuSearch(num_iterations=100_000, candidate_list_size=24),
        budget=solvers.SearchBudget(time_limit=5.0),
        improver_budget=solvers.SearchBudget(time_limit=1e-4),
        base_seed=42,
    )
    assert stage_1b_capped.is_found
    assert stage_1b_capped.is_stopped_early
    assert 2 <= stage_1b_capped.iterations < 2 + 100_000
    assert_valid_schedule(problem, exams, stage_1b_capped.schedule)


def _spy_stage1_budget(monkeypatch) -> dict[str, Any]:
    captured: dict[str, Any] = {}
    real_construct = pipeline.construct_slots
    real_improve = pipeline.improve_slots

    def spy_construct(*args, **kwargs):
        result = real_construct(*args, **kwargs)
        captured["stage_1a_elapsed"] = result.elapsed_seconds
        return result

    def spy_improve(*args, **kwargs):
        captured["stage_1b_budget"] = kwargs["budget"]
        return real_improve(*args, **kwargs)

    monkeypatch.setattr(pipeline, "construct_slots", spy_construct)
    monkeypatch.setattr(pipeline, "improve_slots", spy_improve)
    return captured


def _fail_improve_slots(*_args, **_kwargs):
    raise AssertionError(
        "Stage-1b must be skipped when shared budget is exhausted or Stage-1a fails"
    )


def test_solve_slots_deducts_shared_stage1_budget_for_stage_1b(monkeypatch, large_problem_data):
    exams, _, rooms, helper_params = large_problem_data
    problem = solvers.ProblemData(exams, rooms)
    captured = _spy_stage1_budget(monkeypatch)

    shared_budget = solvers.SearchBudget(time_limit=1.0)

    def mutate_budget(iteration, _elapsed, _penalty):
        if iteration == 1:
            shared_budget.time_limit = 99.0

    result = solvers.solve_slots(
        problem,
        solvers.AntColonyOptimization(num_iterations=2, num_ants=4),
        helper_params.eval,
        improver=solvers.TabuSearch(num_iterations=5, candidate_list_size=16),
        budget=shared_budget,
        base_seed=42,
        callback=mutate_budget,
    )

    assert result.is_found
    assert result.iterations == 2 + 5
    assert_valid_schedule(problem, exams, result.schedule)
    stage_1b_budget = captured["stage_1b_budget"]
    assert isinstance(stage_1b_budget, solvers.SearchBudget)
    assert stage_1b_budget.time_limit is not None
    assert stage_1b_budget.time_limit == pytest.approx(1.0 - captured["stage_1a_elapsed"])
    assert 0.0 < stage_1b_budget.time_limit <= 1.0

    # Explicit unbounded SearchBudget(time_limit=None) forwards unbounded budget to Stage-1b.
    captured.clear()
    unbounded_result = solvers.solve_slots(
        problem,
        solvers.AntColonyOptimization(num_iterations=2, num_ants=4),
        helper_params.eval,
        improver=solvers.TabuSearch(num_iterations=5, candidate_list_size=16),
        budget=solvers.SearchBudget(time_limit=None),
        base_seed=42,
    )
    assert unbounded_result.is_found
    assert captured["stage_1b_budget"].time_limit is None

    # Tight shared budget caps Stage-1b when improver_budget is omitted.
    tight_result = solvers.solve_slots(
        problem,
        solvers.DsaturConstruction(candidate_list_size=3, max_retries=20),
        helper_params.eval,
        improver=solvers.TabuSearch(num_iterations=100_000, candidate_list_size=24),
        budget=solvers.SearchBudget(time_limit=0.05),
        base_seed=42,
    )
    assert tight_result.is_found
    assert tight_result.is_stopped_early
    assert tight_result.iterations < 1 + 100_000
    assert_valid_schedule(problem, exams, tight_result.schedule)


@pytest.mark.parametrize(
    ("stage_1a_elapsed", "stage_1a_stopped_early"),
    [
        pytest.param(0.08, True, id="overrun"),
        pytest.param(0.05, False, id="exact_tie_not_yet_marked"),
    ],
)
def test_solve_slots_skips_stage_1b_when_shared_budget_is_exhausted(
    monkeypatch, stage_1a_elapsed, stage_1a_stopped_early
):
    problem = make_problem([make_exam(0, 4, ["R0"], [0])], [10])
    point = solvers.ProgressPoint(elapsed_seconds=stage_1a_elapsed, penalty=3.5)
    stage_1a = solvers.SlotResult(
        schedule=[0],
        penalty=3.5,
        elapsed_seconds=stage_1a_elapsed,
        iterations=1,
        is_stopped_early=stage_1a_stopped_early,
        history=[point],
    )
    monkeypatch.setattr(pipeline, "construct_slots", lambda *_args, **_kwargs: stage_1a)
    monkeypatch.setattr(pipeline, "improve_slots", _fail_improve_slots)

    result = solvers.solve_slots(
        problem,
        solvers.DsaturConstruction(),
        improver=solvers.TabuSearch(num_iterations=10),
        budget=solvers.SearchBudget(time_limit=0.05),
    )
    assert result.is_found
    assert result.is_stopped_early
    assert result.schedule == [0]
    assert result.penalty == 3.5
    assert result.elapsed_seconds == stage_1a_elapsed
    assert result.iterations == 1
    assert result.history == [point]


def test_solve_slots_skips_stage_1b_when_stage_1a_is_infeasible_with_shared_budget(
    monkeypatch,
):
    problem = make_problem([make_exam(0, 4, ["R0"], [0])], [10])
    infeasible = solvers.SlotResult(
        schedule=[],
        penalty=inf,
        elapsed_seconds=0.08,
        iterations=2,
        is_stopped_early=True,
        history=[],
    )
    monkeypatch.setattr(pipeline, "construct_slots", lambda *_args, **_kwargs: infeasible)
    monkeypatch.setattr(pipeline, "improve_slots", _fail_improve_slots)

    result = solvers.solve_slots(
        problem,
        solvers.DsaturConstruction(),
        improver=solvers.TabuSearch(num_iterations=10),
        budget=solvers.SearchBudget(time_limit=0.05),
    )
    assert not result.is_found
    assert result.is_stopped_early
    assert result.schedule == []


def test_solve_timetable_shares_stage1_budget_and_runs_rooms_when_stage_1b_skipped(
    monkeypatch, large_problem_data
):
    exams, _, rooms, helper_params = large_problem_data
    problem = solvers.ProblemData(exams, rooms)
    captured = _spy_stage1_budget(monkeypatch)

    shared_timetable = solvers.solve_timetable(
        problem,
        solvers.AntColonyOptimization(num_iterations=2, num_ants=4),
        helper_params.eval,
        improver=solvers.TabuSearch(num_iterations=5, candidate_list_size=16),
        room_params=helper_params.room_assignment,
        budget=solvers.SearchBudget(time_limit=1.0),
        base_seed=42,
    )
    assert shared_timetable.slots.is_found
    assert shared_timetable.rooms is not None
    assert shared_timetable.rooms.is_found
    assert captured["stage_1b_budget"].time_limit == pytest.approx(
        1.0 - captured["stage_1a_elapsed"]
    )

    # Deterministic exhausted Stage-1a result: Stage-1b is skipped without sleeping,
    # while Stage-2 Room Assignment still runs on the real feasible Stage-1a schedule.
    stage_1a_exhausted = solvers.SlotResult(
        schedule=shared_timetable.slots.schedule,
        penalty=shared_timetable.slots.penalty,
        elapsed_seconds=0.08,
        iterations=1,
        is_stopped_early=False,
        history=shared_timetable.slots.history,
    )
    monkeypatch.setattr(pipeline, "construct_slots", lambda *_args, **_kwargs: stage_1a_exhausted)
    monkeypatch.setattr(pipeline, "improve_slots", _fail_improve_slots)

    skipped_timetable = solvers.solve_timetable(
        problem,
        solvers.DsaturConstruction(),
        helper_params.eval,
        improver=solvers.TabuSearch(num_iterations=10, candidate_list_size=16),
        room_params=helper_params.room_assignment,
        budget=solvers.SearchBudget(time_limit=0.05),
        base_seed=42,
    )
    assert skipped_timetable.slots.is_found
    assert skipped_timetable.slots.is_stopped_early
    assert skipped_timetable.slots.iterations == 1
    assert_valid_schedule(problem, exams, skipped_timetable.slots.schedule)
    assert skipped_timetable.rooms is not None
    assert skipped_timetable.rooms.is_found
    assert_allocation(
        skipped_timetable.rooms,
        skipped_timetable.slots.schedule,
        exams,
        [room.capacity for room in rooms],
        [room.campus for room in rooms],
        [room.code for room in rooms],
    )


def test_timetable_result_to_dict_serializes_found_and_infeasible_results(
    default_solver_params,
):
    params = default_solver_params
    params.aco.num_ants = 2
    params.aco.num_iterations = 1

    # Found Timetable: both slots and rooms serialize cleanly.
    feasible_problem = solvers.ProblemData(
        [make_exam(0, 4, ["R0"], [0])],
        [solvers.Room("R0", 10)],
    )
    found = _run_aco_pipeline(feasible_problem, params, base_seed=42)
    assert found.slots.is_found
    assert found.rooms is not None
    assert found.rooms.is_found
    found_dict = found.to_dict()
    assert found_dict == {
        "slots": found.slots.to_dict(),
        "rooms": found.rooms.to_dict(),
    }
    assert found_dict["slots"]["is_found"] is True
    assert found_dict["rooms"]["is_found"] is True
    assert json.loads(json.dumps(found_dict, allow_nan=False)) == found_dict

    # Stage-1 infeasible: slots.is_found is False, rooms is None.
    infeasible_slots_problem = solvers.ProblemData(
        [
            solvers.Exam("E0", 3, [solvers.ExamSection("S0", ["shared"], ["R0"])], [0]),
            solvers.Exam("E1", 3, [solvers.ExamSection("S1", ["shared"], ["R0"])], [0]),
        ],
        [solvers.Room("R0", 10)],
    )
    infeasible_slots = _run_aco_pipeline(infeasible_slots_problem, params, base_seed=42)
    assert not infeasible_slots.slots.is_found
    assert infeasible_slots.rooms is None
    infeasible_slots_dict = infeasible_slots.to_dict()
    assert infeasible_slots_dict == {
        "slots": infeasible_slots.slots.to_dict(),
        "rooms": None,
    }
    assert infeasible_slots_dict["slots"]["is_found"] is False
    assert infeasible_slots_dict["slots"]["penalty"] is None
    assert infeasible_slots_dict["rooms"] is None
    assert json.loads(json.dumps(infeasible_slots_dict, allow_nan=False)) == infeasible_slots_dict

    # Stage-1 feasible, Stage-2 infeasible RoomAssignmentParams.
    infeasible_rooms_problem = solvers.ProblemData(
        [
            make_exam(0, 5, ["R0", "R1", "R2"], [0]),
            make_exam(1, 5, ["R0", "R1", "R2"], [0]),
            make_exam(2, 5, ["R0", "R1", "R2"], [0]),
        ],
        [solvers.Room("R0", 7), solvers.Room("R1", 5), solvers.Room("R2", 4)],
    )
    infeasible_rooms = solvers.solve_timetable(
        infeasible_rooms_problem,
        params.aco,
        params.eval,
        room_params=params.room_assignment,
        base_seed=42,
    )
    assert infeasible_rooms.slots.is_found
    assert infeasible_rooms.rooms is not None
    assert not infeasible_rooms.rooms.is_found
    infeasible_rooms_dict = infeasible_rooms.to_dict()
    assert infeasible_rooms_dict == {
        "slots": infeasible_rooms.slots.to_dict(),
        "rooms": infeasible_rooms.rooms.to_dict(),
    }
    assert infeasible_rooms_dict["slots"]["is_found"] is True
    assert infeasible_rooms_dict["rooms"]["is_found"] is False
    assert infeasible_rooms_dict["rooms"]["status"] == "INFEASIBLE"
    assert json.loads(json.dumps(infeasible_rooms_dict, allow_nan=False)) == infeasible_rooms_dict


@pytest.mark.parametrize(
    "bad_fraction",
    [0.0, 1.0, -0.25, 1.5, float("nan"), float("inf"), True, "0.5"],
)
def test_pipeline_rejects_invalid_stage_1a_time_fraction_values(bad_fraction: Any):
    exam = make_exam(0, 4, ["R0"], [0])
    problem = make_problem([exam], [10])

    with pytest.raises(ValueError, match="stage_1a_time_fraction must lie in"):
        solvers.solve_slots(
            problem,
            improver=solvers.TabuSearch(num_iterations=2),
            budget=solvers.SearchBudget(time_limit=1.0),
            stage_1a_time_fraction=cast(Any, bad_fraction),
        )


def test_pipeline_validates_stage_1a_time_fraction_combinations():
    exam = make_exam(0, 4, ["R0"], [0])
    problem = make_problem([exam], [10])

    with pytest.raises(ValueError, match="stage_1a_time_fraction requires an improver config"):
        solvers.solve_slots(
            problem,
            budget=solvers.SearchBudget(time_limit=1.0),
            stage_1a_time_fraction=0.5,
        )

    with pytest.raises(
        ValueError,
        match="stage_1a_time_fraction cannot be combined with improver_budget",
    ):
        solvers.solve_slots(
            problem,
            improver=solvers.TabuSearch(num_iterations=2),
            budget=solvers.SearchBudget(time_limit=1.0),
            improver_budget=solvers.SearchBudget(time_limit=0.5),
            stage_1a_time_fraction=0.5,
        )

    with pytest.raises(
        ValueError,
        match="stage_1a_time_fraction requires a finite budget.time_limit",
    ):
        solvers.solve_slots(
            problem,
            improver=solvers.TabuSearch(num_iterations=2),
            budget=solvers.SearchBudget(time_limit=None),
            stage_1a_time_fraction=0.5,
        )

    with pytest.raises(
        ValueError,
        match="stage_1a_time_fraction requires a finite budget.time_limit",
    ):
        solvers.solve_timetable(
            problem,
            improver=solvers.TabuSearch(num_iterations=2),
            stage_1a_time_fraction=0.5,
        )


def test_solve_slots_split_stage_1a_time_fraction_rolls_over_unused_time(monkeypatch):
    exam = make_exam(0, 4, ["R0"], [0])
    problem = make_problem([exam], [10])
    observed_budgets: dict[str, float | None] = {}

    def fake_construct_slots(
        _problem,
        _constructor,
        _evaluation_params,
        *,
        budget,
        base_seed,
        callback=None,
    ):
        del base_seed, callback
        observed_budgets["stage_1a"] = budget.time_limit
        return solvers.SlotResult(
            schedule=[0],
            penalty=10.0,
            elapsed_seconds=1.5,
            iterations=10,
            is_stopped_early=False,
            history=[solvers.ProgressPoint(elapsed_seconds=1.0, penalty=10.0)],
        )

    def fake_improve_slots(
        _problem,
        schedule,
        _improver,
        _evaluation_params,
        *,
        budget,
        base_seed,
        callback=None,
    ):
        del base_seed, callback
        observed_budgets["stage_1b"] = budget.time_limit
        return solvers.SlotResult(
            schedule=schedule,
            penalty=8.0,
            elapsed_seconds=0.5,
            iterations=20,
            is_stopped_early=False,
            history=[solvers.ProgressPoint(elapsed_seconds=0.2, penalty=8.0)],
        )

    monkeypatch.setattr(pipeline, "construct_slots", fake_construct_slots)
    monkeypatch.setattr(pipeline, "improve_slots", fake_improve_slots)

    result = solvers.solve_slots(
        problem,
        solvers.AntColonyOptimization(num_iterations=10, num_workers=1),
        improver=solvers.TabuSearch(num_iterations=20),
        budget=solvers.SearchBudget(time_limit=10.0),
        stage_1a_time_fraction=0.4,
        base_seed=7,
    )

    assert observed_budgets["stage_1a"] == pytest.approx(4.0)
    # Stage-1a used 1.5s of its 4.0s cap, so Stage-1b receives 10.0 - 1.5 = 8.5s.
    assert observed_budgets["stage_1b"] == pytest.approx(8.5)
    assert result.elapsed_seconds == pytest.approx(2.0)
    assert result.iterations == 30
    assert [point.elapsed_seconds for point in result.history] == pytest.approx([1.0, 1.7])
    assert [point.penalty for point in result.history] == pytest.approx([10.0, 8.0])


def test_solve_timetable_forwards_stage_1a_time_fraction_and_handles_overrun(monkeypatch):
    exam = make_exam(0, 4, ["R0"], [0])
    problem = make_problem([exam], [10])
    observed_stage_1a_limit: list[float | None] = []

    def fake_overrunning_construct(
        _problem,
        _constructor,
        _evaluation_params,
        *,
        budget,
        base_seed,
        callback=None,
    ):
        del base_seed, callback
        observed_stage_1a_limit.append(budget.time_limit)
        return solvers.SlotResult(
            schedule=[0],
            penalty=10.0,
            elapsed_seconds=10.2,
            iterations=3,
            is_stopped_early=False,
            history=[solvers.ProgressPoint(elapsed_seconds=1.0, penalty=10.0)],
        )

    monkeypatch.setattr(pipeline, "construct_slots", fake_overrunning_construct)
    monkeypatch.setattr(pipeline, "improve_slots", _fail_improve_slots)

    timetable = solvers.solve_timetable(
        problem,
        solvers.AntColonyOptimization(num_iterations=10, num_workers=1),
        improver=solvers.TabuSearch(num_iterations=20),
        budget=solvers.SearchBudget(time_limit=10.0),
        stage_1a_time_fraction=0.4,
        base_seed=7,
    )

    assert observed_stage_1a_limit == [pytest.approx(4.0)]
    assert timetable.slots.is_found
    assert timetable.slots.is_stopped_early
    assert timetable.slots.iterations == 3
    assert timetable.rooms is not None
    assert timetable.rooms.is_found


@pytest.mark.parametrize(
    ("constructor", "improver", "expected_message"),
    [
        (
            solvers.DsaturConstruction(max_retries=None),
            None,
            "DSATUR.max_retries=None",
        ),
        (
            solvers.AntColonyOptimization(num_iterations=None),
            None,
            "ACO.num_iterations=None",
        ),
        (
            solvers.DsaturConstruction(),
            solvers.LocalSearch(max_improvements=10, patience=None),
            "LS.patience=None",
        ),
        (
            solvers.DsaturConstruction(),
            solvers.TabuSearch(num_iterations=None),
            "Tabu.num_iterations=None",
        ),
        (
            solvers.DsaturConstruction(),
            solvers.SimulatedAnnealing(num_iterations=None),
            "SA.num_iterations=None",
        ),
        (
            solvers.DsaturConstruction(),
            solvers.LateAcceptance(num_iterations=None),
            "LAHC.num_iterations=None",
        ),
        (
            solvers.DsaturConstruction(),
            solvers.GreatDeluge(num_iterations=None),
            "GD.num_iterations=None",
        ),
    ],
)
def test_prepare_timetable_plan_matches_cpp_stopping_rules(
    constructor,
    improver,
    expected_message: str,
):
    with pytest.raises(ValueError, match=expected_message) as plan_error:
        solvers.prepare_timetable_plan(
            constructor,
            improver=improver,
            budget=solvers.SearchBudget(time_limit=None),
            has_callback=False,
        )

    exam = make_exam(0, 4, ["R0"], [0])
    problem = make_problem([exam], [10])
    if improver is None:
        with pytest.raises(ValueError, match=expected_message) as cpp_error:
            solvers.construct_slots(
                problem,
                constructor,
                solvers.EvaluationParams(),
                budget=solvers.SearchBudget(time_limit=None),
            )
    else:
        with pytest.raises(ValueError, match=expected_message) as cpp_error:
            solvers.improve_slots(
                problem,
                [0],
                improver,
                solvers.EvaluationParams(),
                budget=solvers.SearchBudget(time_limit=None),
            )
    assert str(plan_error.value) == str(cpp_error.value)

    plan_with_callback = solvers.prepare_timetable_plan(
        constructor,
        improver=improver,
        budget=solvers.SearchBudget(time_limit=None),
        has_callback=True,
    )
    assert isinstance(plan_with_callback, solvers.TimetablePlan)


def test_prepare_timetable_plan_snapshots_configs_and_permits_zero_improvement_local_search():
    constructor = solvers.DsaturConstruction(max_retries=5)
    improver = solvers.LocalSearch(max_improvements=0, patience=None)
    evaluation_params = solvers.EvaluationParams(high_load_penalty_weight=0.0)
    room_params = solvers.RoomAssignmentParams(num_workers=1)
    budget = solvers.SearchBudget(time_limit=None)

    plan = solvers.prepare_timetable_plan(
        constructor,
        evaluation_params,
        improver=improver,
        room_params=room_params,
        run_stage_2=True,
        budget=budget,
    )

    constructor.max_retries = 1
    evaluation_params.high_load_penalty_weight = 999.0
    room_params.num_workers = 4

    # Mutating objects returned by plan properties must not mutate the plan's internal snapshots.
    returned_constructor = plan.constructor
    assert isinstance(returned_constructor, solvers.DsaturConstruction)
    returned_constructor.max_retries = 99
    returned_evaluation = plan.evaluation_params
    returned_evaluation.high_load_penalty_weight = 500.0
    returned_room_params = plan.room_params
    assert returned_room_params is not None
    returned_room_params.num_workers = 8
    returned_budget = plan.budget
    returned_budget.time_limit = 99.0

    assert isinstance(plan.constructor, solvers.DsaturConstruction)
    assert plan.constructor.max_retries == 5
    assert plan.evaluation_params.high_load_penalty_weight == 0.0
    assert plan.room_params is not None
    assert plan.room_params.num_workers == 1
    assert plan.budget.time_limit is None

    exam = make_exam(0, 4, ["R0"], [0])
    problem = make_problem([exam], [10])
    timetable = plan.run_timetable(problem, base_seed=42)
    assert timetable.slots.is_found
    assert timetable.rooms is not None
    assert timetable.rooms.is_found


@pytest.mark.parametrize(
    ("kwargs", "expected_error", "expected_message"),
    [
        pytest.param(
            {"constructor": solvers.TabuSearch()},
            TypeError,
            (
                r"constructor must be a Stage-1a config "
                r"\(DsaturConstruction or AntColonyOptimization\), got TabuSearch"
            ),
            id="invalid-constructor",
        ),
        pytest.param(
            {"improver": solvers.DsaturConstruction()},
            TypeError,
            (
                r"improver must be a Stage-1b config "
                r"\(LocalSearch, TabuSearch, SimulatedAnnealing, "
                r"LateAcceptance, or GreatDeluge\), got DsaturConstruction"
            ),
            id="invalid-improver",
        ),
        pytest.param(
            {"evaluation_params": "bad"},
            TypeError,
            r"evaluation_params must be EvaluationParams or None, got str",
            id="invalid-evaluation-params",
        ),
        pytest.param(
            {"room_params": "bad"},
            TypeError,
            r"room_params must be RoomAssignmentParams or None, got str",
            id="invalid-room-params",
        ),
        pytest.param(
            {"budget": "bad"},
            TypeError,
            r"budget must be SearchBudget or None, got str",
            id="invalid-budget",
        ),
        pytest.param(
            {"improver_budget": "bad"},
            TypeError,
            r"improver_budget must be SearchBudget or None, got str",
            id="invalid-improver-budget",
        ),
        pytest.param(
            {"run_stage_2": 1},
            ValueError,
            r"run_stage_2 must be a boolean, got 1",
            id="non-bool-run-stage-2",
        ),
        pytest.param(
            {"has_callback": 1},
            ValueError,
            r"has_callback must be a boolean, got 1",
            id="non-bool-has-callback",
        ),
    ],
)
def test_prepare_timetable_plan_rejects_invalid_parameter_types_and_non_bool_flags(
    kwargs: dict[str, Any],
    expected_error: type[Exception],
    expected_message: str,
):
    """Scenario: SC-001 | Requirement: REQ-1, IMP-1 | Priority: P0."""
    with pytest.raises(expected_error, match=expected_message):
        solvers.prepare_timetable_plan(**kwargs)


def test_pipeline_entrypoints_reject_non_callable_callback_before_plan_validation():
    """Scenario: SC-002 | Requirement: REQ-2 | Priority: P0."""
    exam = make_exam(0, 4, ["R0"], [0])
    problem = make_problem([exam], [10])

    with pytest.raises(TypeError, match=r"^callback must be callable or None$"):
        solvers.solve_slots(
            problem,
            cast(Any, "invalid_constructor"),
            callback=cast(Any, 123),
        )

    with pytest.raises(TypeError, match=r"^callback must be callable or None$"):
        solvers.solve_timetable(
            problem,
            cast(Any, "invalid_constructor"),
            callback=cast(Any, 123),
        )

    with pytest.raises(TypeError, match=r"^callback must be callable or None$"):
        solvers.prepare_timetable_plan().run_slots(problem, callback=cast(Any, 123))


def test_prepare_timetable_plan_defaults_stage_2_and_disables_room_params_when_false():
    """Scenario: SC-003 | Requirement: REQ-3 | Priority: P0."""
    default_plan = solvers.prepare_timetable_plan()
    assert default_plan.room_params is not None
    assert default_plan.improver is None
    assert default_plan.improver_budget is None
    assert default_plan.stage_1a_time_fraction is None

    stage_1_only_plan = solvers.prepare_timetable_plan(
        room_params=solvers.RoomAssignmentParams(num_workers=1),
        run_stage_2=False,
    )
    assert stage_1_only_plan.room_params is None

    exam = make_exam(0, 4, ["R0"], [0])
    problem = make_problem([exam], [10])
    timetable = stage_1_only_plan.run_timetable(problem, base_seed=42)
    assert timetable.slots.is_found
    assert timetable.rooms is None


def test_prepare_timetable_plan_snapshots_split_and_explicit_improver_budgets():
    """Scenario: SC-004 | Requirement: REQ-4, INV-1 | Priority: P0."""
    split_plan = solvers.prepare_timetable_plan(
        solvers.AntColonyOptimization(num_iterations=5, num_workers=1),
        improver=solvers.TabuSearch(num_iterations=10),
        budget=solvers.SearchBudget(time_limit=10.0),
        stage_1a_time_fraction=0.3,
    )
    assert split_plan.stage_1a_time_fraction == pytest.approx(0.3)
    assert split_plan.stage_1a_budget.time_limit == pytest.approx(3.0)
    assert split_plan.improver_budget is None

    returned_stage_1a_budget = split_plan.stage_1a_budget
    returned_stage_1a_budget.time_limit = 99.0
    returned_improver = split_plan.improver
    assert isinstance(returned_improver, solvers.TabuSearch)
    returned_improver.num_iterations = 999

    assert split_plan.stage_1a_budget.time_limit == pytest.approx(3.0)
    assert isinstance(split_plan.improver, solvers.TabuSearch)
    assert split_plan.improver.num_iterations == 10

    explicit_budget = solvers.SearchBudget(time_limit=2.5)
    explicit_plan = solvers.prepare_timetable_plan(
        improver=solvers.TabuSearch(num_iterations=10),
        improver_budget=explicit_budget,
    )
    explicit_budget.time_limit = 99.0
    returned_improver_budget = explicit_plan.improver_budget
    assert returned_improver_budget is not None
    returned_improver_budget.time_limit = 88.0

    assert explicit_plan.improver_budget is not None
    assert explicit_plan.improver_budget.time_limit == pytest.approx(2.5)


def test_prepare_timetable_plan_uses_explicit_improver_budget_for_stage_1b_stopping():
    """Scenario: SC-005 | Requirement: REQ-5, INV-2 | Priority: P0."""
    finite_plan = solvers.prepare_timetable_plan(
        improver=solvers.TabuSearch(num_iterations=None),
        budget=solvers.SearchBudget(time_limit=None),
        improver_budget=solvers.SearchBudget(time_limit=1.0),
    )
    assert finite_plan.improver_budget is not None
    assert finite_plan.improver_budget.time_limit == pytest.approx(1.0)

    with pytest.raises(ValueError, match="Tabu.num_iterations=None"):
        solvers.prepare_timetable_plan(
            improver=solvers.TabuSearch(num_iterations=None),
            budget=solvers.SearchBudget(time_limit=None),
            improver_budget=solvers.SearchBudget(time_limit=None),
        )


def test_timetable_plan_run_slots_enforces_stopping_when_invoked_without_callback():
    """Scenario: SC-006 | Requirement: REQ-5, INV-2 | Priority: P0."""
    plan = solvers.prepare_timetable_plan(
        solvers.AntColonyOptimization(num_iterations=None),
        budget=solvers.SearchBudget(time_limit=None),
        has_callback=True,
    )
    exam = make_exam(0, 4, ["R0"], [0])
    problem = make_problem([exam], [10])

    with pytest.raises(ValueError, match="ACO.num_iterations=None"):
        plan.run_slots(problem, callback=None)


def test_solve_slots_forwards_custom_evaluation_params_to_both_stages(monkeypatch):
    """Scenario: SC-007 | Requirement: REQ-6 | Priority: P0."""
    exam = make_exam(0, 4, ["R0"], [0])
    problem = make_problem([exam], [10])
    custom_evaluation = solvers.EvaluationParams(
        penalty_decay_base=3.5,
        max_penalty_days=4.0,
        high_load_penalty_weight=125.0,
        high_load_threshold=0.65,
    )
    captured_evaluations: dict[str, tuple[float, float | None, float, float]] = {}

    def record_evaluation(
        stage: str, evaluation_params: solvers.EvaluationParams
    ) -> solvers.SlotResult:
        captured_evaluations[stage] = (
            evaluation_params.penalty_decay_base,
            evaluation_params.max_penalty_days,
            evaluation_params.high_load_penalty_weight,
            evaluation_params.high_load_threshold,
        )
        return solvers.SlotResult(
            schedule=[0],
            penalty=0.0,
            elapsed_seconds=0.1,
            iterations=1,
            is_stopped_early=False,
            history=[],
        )

    def fake_construct_slots(
        _problem,
        _constructor,
        evaluation_params,
        *,
        budget,
        base_seed,
        callback=None,
    ):
        del budget, base_seed, callback
        return record_evaluation("stage_1a", evaluation_params)

    def fake_improve_slots(
        _problem,
        _schedule,
        _improver,
        evaluation_params,
        *,
        budget,
        base_seed,
        callback=None,
    ):
        del budget, base_seed, callback
        return record_evaluation("stage_1b", evaluation_params)

    monkeypatch.setattr(pipeline, "construct_slots", fake_construct_slots)
    monkeypatch.setattr(pipeline, "improve_slots", fake_improve_slots)

    result = solvers.solve_slots(
        problem,
        solvers.DsaturConstruction(),
        custom_evaluation,
        improver=solvers.LocalSearch(),
    )

    assert result.is_found
    expected_tuple = (3.5, 4.0, 125.0, 0.65)
    assert captured_evaluations == {
        "stage_1a": expected_tuple,
        "stage_1b": expected_tuple,
    }


def test_solve_slots_allows_unbounded_params_when_callback_cancels():
    """Scenario: SC-008 | Requirement: REQ-6 | Priority: P0."""
    exam = make_exam(0, 4, ["R0"], [0])
    problem = make_problem([exam], [10])
    constructor = solvers.AntColonyOptimization(num_iterations=None, num_ants=2, num_workers=1)
    budget = solvers.SearchBudget(time_limit=None)
    seen_iterations: list[int] = []

    def cancel_on_first_iteration(iteration: int, _elapsed_seconds: float, _penalty: float) -> bool:
        seen_iterations.append(iteration)
        return False

    result = solvers.solve_slots(
        problem,
        constructor,
        budget=budget,
        base_seed=42,
        callback=cancel_on_first_iteration,
    )

    assert seen_iterations == [1]
    assert result.is_found
    assert result.is_stopped_early
    assert result.iterations == 1

    with pytest.raises(ValueError, match="ACO.num_iterations=None"):
        solvers.solve_slots(problem, constructor, budget=budget, callback=None)


def test_solve_timetable_allows_unbounded_params_when_callback_cancels():
    """Scenario: SC-008 | Requirement: REQ-6 | Priority: P0."""
    exam = make_exam(0, 4, ["R0"], [0])
    problem = make_problem([exam], [10])
    constructor = solvers.AntColonyOptimization(num_iterations=None, num_ants=2, num_workers=1)
    budget = solvers.SearchBudget(time_limit=None)
    seen_iterations: list[int] = []

    def cancel_on_first_iteration(iteration: int, _elapsed_seconds: float, _penalty: float) -> bool:
        seen_iterations.append(iteration)
        return False

    timetable = solvers.solve_timetable(
        problem,
        constructor,
        budget=budget,
        base_seed=42,
        callback=cancel_on_first_iteration,
    )

    assert seen_iterations == [1]
    assert timetable.slots.is_found
    assert timetable.slots.is_stopped_early
    assert timetable.slots.iterations == 1
    assert timetable.rooms is not None
    assert timetable.rooms.is_found

    with pytest.raises(ValueError, match="ACO.num_iterations=None"):
        solvers.solve_timetable(problem, constructor, budget=budget, callback=None)


@pytest.mark.parametrize(
    ("primary_history", "improved_history", "expected_elapsed", "expected_penalties"),
    [
        pytest.param(
            [],
            [
                solvers.ProgressPoint(elapsed_seconds=0.2, penalty=10.0),
                solvers.ProgressPoint(elapsed_seconds=0.4, penalty=8.0),
            ],
            [1.2, 1.4],
            [10.0, 8.0],
            id="empty-primary-history",
        ),
        pytest.param(
            [solvers.ProgressPoint(elapsed_seconds=0.5, penalty=12.0)],
            [
                solvers.ProgressPoint(elapsed_seconds=0.2, penalty=11.0),
                solvers.ProgressPoint(elapsed_seconds=0.4, penalty=11.0),
                solvers.ProgressPoint(elapsed_seconds=0.45, penalty=9.0),
            ],
            [0.5, 1.2, 1.45],
            [12.0, 11.0, 9.0],
            id="primary-history-above-final-penalty",
        ),
    ],
)
def test_solve_slots_merges_history_when_primary_history_is_empty_or_lags_final_penalty(
    monkeypatch,
    primary_history: list[solvers.ProgressPoint],
    improved_history: list[solvers.ProgressPoint],
    expected_elapsed: list[float],
    expected_penalties: list[float],
):
    """Scenario: SC-009 | Requirement: REQ-7, INV-3 | Priority: P1."""
    exam = make_exam(0, 4, ["R0"], [0])
    problem = make_problem([exam], [10])

    def fake_construct_slots(
        _problem,
        _constructor,
        _evaluation_params,
        *,
        budget,
        base_seed,
        callback=None,
    ):
        del budget, base_seed, callback
        return solvers.SlotResult(
            schedule=[0],
            penalty=10.0,
            elapsed_seconds=1.0,
            iterations=2,
            is_stopped_early=False,
            history=primary_history,
        )

    def fake_improve_slots(
        _problem,
        schedule,
        _improver,
        _evaluation_params,
        *,
        budget,
        base_seed,
        callback=None,
    ):
        del budget, base_seed, callback
        return solvers.SlotResult(
            schedule=schedule,
            penalty=expected_penalties[-1],
            elapsed_seconds=0.5,
            iterations=3,
            is_stopped_early=False,
            history=improved_history,
        )

    monkeypatch.setattr(pipeline, "construct_slots", fake_construct_slots)
    monkeypatch.setattr(pipeline, "improve_slots", fake_improve_slots)

    result = solvers.solve_slots(
        problem,
        solvers.DsaturConstruction(),
        improver=solvers.LocalSearch(),
    )

    assert [point.elapsed_seconds for point in result.history] == pytest.approx(expected_elapsed)
    assert [point.penalty for point in result.history] == pytest.approx(expected_penalties)
