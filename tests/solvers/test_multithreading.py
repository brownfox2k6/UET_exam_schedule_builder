"""Multithreading, OpenMP parallelism, and GIL-release tests for Python bindings."""

import os
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

import solvers
from tests.solvers.helpers import DAY, measure_background_ticks_during

_CPU_COUNT = os.cpu_count() or 1
_SINGLE_THREAD_ENV = os.environ.get("OMP_NUM_THREADS") == "1"


def _build_problem(num_exams: int = 80, num_slots: int = 16, num_rooms: int = 20):
    timestamps = [DAY * (slot + 1) for slot in range(num_slots)]
    rooms = [
        solvers.Room(f"R{index:02d}", 40 + index * 2, f"Building{index % 4}")
        for index in range(num_rooms)
    ]
    room_codes = [room.code for room in rooms]

    # Sliding window of 20 students with stride 3 creates degree-12 conflict neighborhoods
    # (max clique size 7 << num_slots), guaranteeing feasibility with rich soft constraints.
    student_pool = num_exams * 3
    exams = []
    for exam_index in range(num_exams):
        students = [
            f"S{(exam_index * 3 + offset) % student_pool:04d}" for offset in range(20)
        ]
        section = solvers.ExamSection(f"E{exam_index:03d}_S0", students, room_codes)
        exams.append(
            solvers.Exam(
                f"E{exam_index:03d}", 1 + (exam_index % 4), [section], timestamps
            )
        )

    return solvers.ProblemData(exams, rooms)


@pytest.fixture(scope="module")
def shared_problem_and_schedule():
    problem = _build_problem()
    # Balanced conflict-free schedule (5 exams per slot, clique size <= 7 << 16 slots).
    schedule = [
        exam_index % problem.num_slots for exam_index in range(problem.num_exams)
    ]
    return problem, schedule


def _measure_cpu_ratio(fn):
    wall_start = time.perf_counter()
    cpu_start = time.process_time()
    result = fn()
    cpu_elapsed = time.process_time() - cpu_start
    wall_elapsed = time.perf_counter() - wall_start
    return result, wall_elapsed, cpu_elapsed


@pytest.mark.skipif(
    _CPU_COUNT < 2 or _SINGLE_THREAD_ENV,
    reason="Requires at least 2 CPUs and OpenMP not forced to 1 thread",
)
def test_aco_executes_across_multiple_cpu_threads(shared_problem_and_schedule):
    problem, _ = shared_problem_and_schedule
    aco_params = solvers.AntColonyOptimization()
    aco_params.num_iterations = 120
    aco_params.num_ants = 48
    aco_params.num_workers = min(4, _CPU_COUNT)
    evaluation_params = solvers.EvaluationParams()

    result, wall, cpu = _measure_cpu_ratio(
        lambda: solvers.construct_slots(
            problem, aco_params, evaluation_params, base_seed=42
        )
    )

    assert result.found
    assert wall > 0.0
    assert cpu / wall > 1.2, (
        f"Expected multi-core OpenMP execution for ACO (cpu={cpu:.3f}s, wall={wall:.3f}s, "
        f"ratio={cpu / wall:.2f}x)"
    )


@pytest.mark.skipif(
    _CPU_COUNT < 2 or _SINGLE_THREAD_ENV,
    reason="Requires at least 2 CPUs and OpenMP not forced to 1 thread",
)
def test_assign_rooms_executes_across_multiple_cpu_threads():
    # Balanced schedule across 48 independent active slots (8 exams per slot) gives every slot
    # identical CP-SAT work, proving OPTIMAL quickly while keeping CPU time well above OS timer
    # granularity (including 15.6ms GetProcessTimes ticks on Windows).
    num_exams, num_slots, num_rooms = 384, 48, 24
    problem = _build_problem(
        num_exams=num_exams, num_slots=num_slots, num_rooms=num_rooms
    )
    schedule = [exam_index % num_slots for exam_index in range(num_exams)]

    seq_params = solvers.RoomAssignmentParams()
    seq_params.num_workers = 1
    seq_result = solvers.assign_rooms(problem, schedule, seq_params)
    assert seq_result.found

    par_params = solvers.RoomAssignmentParams()
    par_params.num_workers = min(4, _CPU_COUNT)
    par_result, wall, cpu = _measure_cpu_ratio(
        lambda: solvers.assign_rooms(problem, schedule, par_params)
    )

    assert par_result.found
    assert par_result.status == seq_result.status
    assert par_result.room_count == seq_result.room_count
    assert par_result.extra_locations == seq_result.extra_locations
    assert par_result.unused_capacity == seq_result.unused_capacity
    assert wall > 0.0
    assert cpu / wall > 1.2, (
        f"Expected multi-core OpenMP execution for assign_rooms "
        f"(cpu={cpu:.3f}s, wall={wall:.3f}s, ratio={cpu / wall:.2f}x)"
    )


@pytest.mark.parametrize(
    "binding_name",
    [
        "construct_slots_dsatur",
        "construct_slots_ant_colony",
        "improve_slots_local_search",
        "improve_slots_tabu_search",
        "assign_rooms",
        "evaluate_schedule",
        "solve_timetable",
    ],
)
def test_solver_bindings_release_gil(shared_problem_and_schedule, binding_name):
    problem, schedule = shared_problem_and_schedule
    evaluation_params = solvers.EvaluationParams()

    if binding_name == "construct_slots_dsatur":
        # Heavy conflict-free greedy retries only hit the infeasible path long enough to measure ticks,
        # so build a small infeasible instance with many retries.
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
        construction_params = solvers.DsaturConstruction(max_retries=50_000)
        slot_result, ticks = measure_background_ticks_during(
            lambda: solvers.construct_slots(
                infeasible, construction_params, evaluation_params, base_seed=42
            )
        )
        assert not slot_result.found
    elif binding_name == "construct_slots_ant_colony":
        aco_params = solvers.AntColonyOptimization()
        aco_params.num_iterations = 80
        aco_params.num_ants = 32
        slot_result, ticks = measure_background_ticks_during(
            lambda: solvers.construct_slots(
                problem, aco_params, evaluation_params, base_seed=42
            )
        )
        assert slot_result.found
    elif binding_name == "improve_slots_local_search":
        ls_params = solvers.LocalSearch()
        ls_params.max_improvements = 50_000
        ls_params.patience = 100_000
        slot_result, ticks = measure_background_ticks_during(
            lambda: solvers.improve_slots(
                problem, schedule, ls_params, evaluation_params, base_seed=42
            )
        )
        assert slot_result.found
    elif binding_name == "improve_slots_tabu_search":
        tabu_params = solvers.TabuSearch(num_iterations=1_000, candidate_list_size=64)
        slot_result, ticks = measure_background_ticks_during(
            lambda: solvers.improve_slots(
                problem, schedule, tabu_params, evaluation_params, base_seed=42
            )
        )
        assert slot_result.found
    elif binding_name == "assign_rooms":
        room_params = solvers.RoomAssignmentParams()
        room_params.num_workers = 1
        room_result, ticks = measure_background_ticks_during(
            lambda: solvers.assign_rooms(problem, schedule, room_params)
        )
        assert room_result.found
    elif binding_name == "evaluate_schedule":

        def evaluate_many() -> float:
            total = 0.0
            for _ in range(250):
                total += solvers.evaluate_schedule(problem, schedule, evaluation_params)
            return total

        total_penalty, ticks = measure_background_ticks_during(evaluate_many)
        assert total_penalty > 0.0
    else:
        aco_params = solvers.AntColonyOptimization()
        aco_params.num_iterations = 40
        aco_params.num_ants = 24
        ls_params = solvers.LocalSearch()
        ls_params.max_improvements = 200
        ls_params.patience = 500
        room_params = solvers.RoomAssignmentParams()
        room_params.slot_time_limit = 0.5
        room_params.num_workers = min(2, _CPU_COUNT)
        timetable, ticks = measure_background_ticks_during(
            lambda: solvers.solve_timetable(
                problem,
                solvers.construct_slots,
                aco_params,
                evaluation_params,
                improver=solvers.improve_slots,
                improver_params=ls_params,
                room_params=room_params,
                base_seed=42,
            )
        )
        assert timetable.slots.found
        assert timetable.rooms is not None
        assert timetable.rooms.found

    assert ticks >= 100, (
        f"Background Python thread made insufficient progress ({ticks} ticks) during "
        f"{binding_name}, suggesting the GIL was not released"
    )


def test_concurrent_python_threads_share_problem_data_deterministically(
    shared_problem_and_schedule,
):
    problem, base_schedule = shared_problem_and_schedule
    evaluation_params = solvers.EvaluationParams()
    seeds = [11, 22, 33, 44]

    aco_params = solvers.AntColonyOptimization()
    aco_params.num_iterations = 4
    aco_params.num_ants = 8

    ls_params = solvers.LocalSearch()
    ls_params.max_improvements = 50
    ls_params.patience = 200

    room_params = solvers.RoomAssignmentParams()
    room_params.num_workers = 2

    def run_pipeline(seed: int):
        events: list[tuple[int, float]] = []
        aco_res = solvers.construct_slots(
            problem,
            aco_params,
            evaluation_params,
            base_seed=seed,
            callback=lambda iteration, _elapsed, best: events.append((iteration, best)),
        )
        ls_res = solvers.improve_slots(
            problem, base_schedule, ls_params, evaluation_params, base_seed=seed
        )
        room_res = solvers.assign_rooms(problem, base_schedule, room_params)
        return (
            aco_res.schedule,
            aco_res.penalty,
            events,
            ls_res.schedule,
            ls_res.penalty,
            room_res.status,
            room_res.room_count,
            room_res.extra_locations,
            room_res.unused_capacity,
            [room_res.rooms_for_section(i) for i in range(problem.num_sections)],
        )

    expected = [run_pipeline(seed) for seed in seeds]

    with ThreadPoolExecutor(max_workers=len(seeds)) as executor:
        concurrent = list(executor.map(run_pipeline, seeds))

    assert concurrent == expected


@pytest.mark.parametrize(
    ("improver", "params"),
    [
        pytest.param(
            solvers.improve_slots,
            solvers.SimulatedAnnealing(num_iterations=30),
            id="simulated-annealing",
        ),
        pytest.param(
            solvers.improve_slots,
            solvers.LateAcceptance(num_iterations=30),
            id="late-acceptance",
        ),
        pytest.param(
            solvers.improve_slots,
            solvers.GreatDeluge(num_iterations=30),
            id="great-deluge",
        ),
    ],
)
def test_concurrent_metaheuristics_share_problem_data_deterministically(
    shared_problem_and_schedule, improver, params
):
    problem, schedule = shared_problem_and_schedule
    evaluation_params = solvers.EvaluationParams()
    seeds = [11, 22, 33, 44]

    def run(seed):
        result = improver(problem, schedule, params, evaluation_params, base_seed=seed)
        return result.schedule, result.penalty, result.iterations

    expected = [run(seed) for seed in seeds]
    with ThreadPoolExecutor(max_workers=len(seeds)) as executor:
        concurrent = list(executor.map(run, seeds))

    assert concurrent == expected


@pytest.mark.parametrize(
    ("slot_constructor", "make_slot_params", "improver", "make_improver_params"),
    [
        pytest.param(
            solvers.construct_slots,
            lambda: solvers.DsaturConstruction(candidate_list_size=3, max_retries=20),
            solvers.improve_slots,
            lambda: solvers.TabuSearch(num_iterations=15, candidate_list_size=24),
            id="construct_tabu",
        ),
        pytest.param(
            solvers.construct_slots,
            lambda: solvers.AntColonyOptimization(num_iterations=4, num_ants=8),
            solvers.improve_slots,
            lambda: solvers.LocalSearch(max_improvements=50, patience=200),
            id="aco_ls",
        ),
    ],
)
def test_concurrent_solve_timetable_pipelines_are_deterministic(
    slot_constructor,
    make_slot_params,
    improver,
    make_improver_params,
    shared_problem_and_schedule,
):
    problem, _ = shared_problem_and_schedule
    evaluation_params = solvers.EvaluationParams()
    room_params = solvers.RoomAssignmentParams()
    room_params.num_workers = 2
    seeds = [11, 22, 33, 44]
    slot_params = make_slot_params()
    improver_params = make_improver_params()

    def run_pipeline(seed: int):
        events: list[tuple[int, float]] = []
        timetable = solvers.solve_timetable(
            problem,
            slot_constructor,
            slot_params,
            evaluation_params,
            improver=improver,
            improver_params=improver_params,
            room_params=room_params,
            base_seed=seed,
            callback=lambda iteration, _elapsed, best: events.append((iteration, best)),
        )
        assert timetable.slots.found
        assert timetable.rooms is not None
        return (
            timetable.slots.schedule,
            timetable.slots.penalty,
            timetable.slots.iterations,
            [point.penalty for point in timetable.slots.history],
            events,
            timetable.rooms.status,
            timetable.rooms.room_count,
            timetable.rooms.extra_locations,
            timetable.rooms.unused_capacity,
            [
                timetable.rooms.rooms_for_section(section_index)
                for section_index in range(problem.num_sections)
            ],
        )

    expected = [run_pipeline(seed) for seed in seeds]

    with ThreadPoolExecutor(max_workers=len(seeds)) as executor:
        concurrent = list(executor.map(run_pipeline, seeds))

    assert concurrent == expected


def test_aco_num_workers_is_deterministic_across_thread_counts(
    shared_problem_and_schedule,
):
    problem, _ = shared_problem_and_schedule
    evaluation_params = solvers.EvaluationParams()

    single_worker = solvers.AntColonyOptimization(num_iterations=5, num_ants=12, num_workers=1)
    multi_worker = solvers.AntColonyOptimization(
        num_iterations=5, num_ants=12, num_workers=min(4, _CPU_COUNT)
    )

    first = solvers.construct_slots(
        problem, single_worker, evaluation_params, base_seed=77
    )
    second = solvers.construct_slots(
        problem, multi_worker, evaluation_params, base_seed=77
    )

    assert first.found and second.found
    assert first.schedule == second.schedule
    assert first.penalty == second.penalty
    assert first.iterations == second.iterations
    assert [point.penalty for point in first.history] == [
        point.penalty for point in second.history
    ]
