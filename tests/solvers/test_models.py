"""Domain objects, solver parameters, and ProblemData preprocessing contracts."""

import copy
import json
from typing import Any, Protocol

import pytest

import solvers
from tests.solvers.helpers import DAY


def test_exam_and_section_initialization_and_sorting():
    section1 = solvers.ExamSection("CS101_1", ["24000002", "24000001"], ["R002", "R001"])
    section2 = solvers.ExamSection("CS101_2", ["24000003"], ["R002"])

    assert section1.code == "CS101_1"
    assert section1.students == ["24000001", "24000002"]
    assert section1.eligible_rooms == ["R001", "R002"]
    assert section1.is_single_room is False
    assert section2.students == ["24000003"]
    assert section2.eligible_rooms == ["R002"]
    oral_section = solvers.ExamSection("CS101_V", ["24000004"], ["R001"], is_single_room=True)
    assert oral_section.is_single_room is True

    exam = solvers.Exam("CS101", 3, [section2, section1], [1716642000, 1716613200])

    assert exam.code == "CS101"
    assert exam.credits == 3
    assert exam.student_count == 3
    assert [section.code for section in exam.sections] == ["CS101_1", "CS101_2"]
    assert exam.eligible_timestamps == [1716613200, 1716642000]


def test_room_initialization_and_properties():
    default_room = solvers.Room("201-G2", 40)
    assert default_room.code == "201-G2"
    assert default_room.capacity == 40
    assert default_room.campus == "default"
    assert not hasattr(default_room, "type")

    room = solvers.Room("101-T", 80, "Ton That Thuyet")
    assert room.code == "101-T"
    assert room.campus == "Ton That Thuyet"
    assert room.capacity == 80


def test_solver_param_defaults_and_public_exports():
    evaluation_params = solvers.EvaluationParams()
    constructor_params = solvers.DsaturConstruction()
    aco_params = solvers.AntColonyOptimization()
    local_search_params = solvers.LocalSearch()
    room_params = solvers.RoomAssignmentParams()
    budget = solvers.SearchBudget()

    assert evaluation_params.penalty_decay_base == 2.0
    assert evaluation_params.max_penalty_days is None
    assert evaluation_params.high_load_penalty_weight == 0.0
    assert evaluation_params.high_load_threshold == 0.8
    assert (
        constructor_params.candidate_list_size,
        constructor_params.max_retries,
    ) == (1, 100)
    assert (
        aco_params.num_iterations,
        aco_params.num_ants,
        aco_params.alpha,
        aco_params.beta,
        aco_params.rho,
        aco_params.tau_min,
        aco_params.tau_max,
        aco_params.max_retries,
        aco_params.num_workers,
        aco_params.heuristic_smoothing,
        aco_params.intensifier,
    ) == (100, 10, 1.0, 2.0, 0.1, 0.01, 1.0, 100, 1, 0.1, None)
    assert (
        local_search_params.weight_1_move,
        local_search_params.weight_kempe,
        local_search_params.weight_2_swap,
        local_search_params.max_improvements,
        local_search_params.patience,
    ) == (0.7, 0.15, 0.15, 10, 100)
    assert (room_params.slot_time_limit, room_params.num_workers) == (15.0, 1)
    assert budget.time_limit is None
    assert not hasattr(solvers, "Hyperparams")
    assert set(solvers.__all__) >= {
        "DsaturConstruction",
        "ProgressCallback",
        "SlotConstructorConfig",
        "SlotImproverConfig",
        "TimetableResult",
        "construct_slots",
        "evaluate_schedule",
        "solve_slots",
        "solve_timetable",
    }
    assert not hasattr(solvers, "SlotConstructor")
    assert not hasattr(solvers, "SlotImprover")


def test_solver_param_unbounded_and_zero_iteration_caps():
    timed_budget = solvers.SearchBudget(1.5)
    assert timed_budget.time_limit == 1.5
    timed_budget.time_limit = None
    assert timed_budget.time_limit is None

    assert solvers.DsaturConstruction(max_retries=None).max_retries is None
    assert solvers.AntColonyOptimization(num_iterations=None).num_iterations is None
    assert solvers.LocalSearch(max_improvements=None, patience=None).max_improvements is None
    assert solvers.LocalSearch(max_improvements=None, patience=None).patience is None
    assert solvers.TabuSearch(num_iterations=None).num_iterations is None
    assert solvers.SimulatedAnnealing(num_iterations=None).num_iterations is None
    assert solvers.SimulatedAnnealing(num_iterations=0).num_iterations == 0
    assert solvers.LateAcceptance(num_iterations=None).num_iterations is None
    assert solvers.LateAcceptance(num_iterations=0).num_iterations == 0
    assert solvers.GreatDeluge(num_iterations=None).num_iterations is None
    assert solvers.GreatDeluge(num_iterations=0).num_iterations == 0


def test_solver_param_kwargs_and_copy_isolation():
    aco_custom = solvers.AntColonyOptimization(
        num_iterations=12, tau_min=2.0, tau_max=3.0, num_workers=2
    )
    aco_copy = copy.copy(aco_custom)
    aco_custom.num_iterations = 99
    aco_custom.num_workers = 4
    assert (
        aco_copy.num_iterations,
        aco_copy.tau_min,
        aco_copy.tau_max,
        aco_copy.num_workers,
    ) == (12, 2.0, 3.0, 2)

    local_search_custom = solvers.LocalSearch(
        weight_1_move=2.0, weight_kempe=8.0, weight_2_swap=0.0, max_improvements=5, patience=20
    )
    local_search_copy = copy.deepcopy(local_search_custom)
    local_search_custom.set_move_weights(1.0, 0.0, 0.0)
    assert (
        local_search_copy.weight_1_move,
        local_search_copy.weight_kempe,
        local_search_copy.weight_2_swap,
        local_search_copy.max_improvements,
        local_search_copy.patience,
    ) == (0.2, 0.8, 0.0, 5, 20)

    custom_construction = solvers.DsaturConstruction(candidate_list_size=3, max_retries=7)
    copied_construction = copy.copy(custom_construction)
    custom_construction.candidate_list_size = 1
    assert (
        copied_construction.candidate_list_size,
        copied_construction.max_retries,
    ) == (3, 7)

    evaluation_custom = solvers.EvaluationParams(
        penalty_decay_base=3.5,
        max_penalty_days=5.0,
        high_load_penalty_weight=250.0,
        high_load_threshold=0.75,
    )
    evaluation_copy = copy.copy(evaluation_custom)
    evaluation_custom.max_penalty_days = None
    evaluation_custom.high_load_penalty_weight = 0.0
    evaluation_custom.high_load_threshold = 0.5
    assert (
        evaluation_copy.penalty_decay_base,
        evaluation_copy.max_penalty_days,
        evaluation_copy.high_load_penalty_weight,
        evaluation_copy.high_load_threshold,
    ) == (3.5, 5.0, 250.0, 0.75)

    room_copy = copy.copy(solvers.RoomAssignmentParams(slot_time_limit=1.25, num_workers=2))
    assert (room_copy.slot_time_limit, room_copy.num_workers) == (1.25, 2)

    budget_copy = copy.copy(solvers.SearchBudget(time_limit=2.5))
    assert budget_copy.time_limit == 2.5


def test_tabu_params_defaults_kwargs_and_copying():
    tabu_params = solvers.TabuSearch()
    assert (
        tabu_params.num_iterations,
        tabu_params.min_tenure,
        tabu_params.max_tenure,
        tabu_params.candidate_list_size,
        tabu_params.weight_1_move,
        tabu_params.weight_kempe,
        tabu_params.weight_2_swap,
    ) == (500, 7, 15, 64, 0.7, 0.15, 0.15)
    assert "TabuSearch" in solvers.__all__
    assert "solve_slots_tabu" not in solvers.__all__
    assert not hasattr(solvers, "solve_slots_tabu")
    assert not hasattr(tabu_params, "max_retries")

    tabu_custom = solvers.TabuSearch(
        num_iterations=50,
        min_tenure=2,
        max_tenure=4,
        candidate_list_size=16,
        weight_1_move=0.6,
        weight_kempe=0.2,
        weight_2_swap=0.2,
    )
    tabu_copy = copy.copy(tabu_custom)
    tabu_deep_copy = copy.deepcopy(tabu_custom)
    tabu_custom.num_iterations = 999
    tabu_custom.set_tenure_bounds(10, 20)
    tabu_custom.set_move_weights(0.1, 0.8, 0.1)
    for copied in (tabu_copy, tabu_deep_copy):
        assert (
            copied.num_iterations,
            copied.min_tenure,
            copied.max_tenure,
            copied.candidate_list_size,
            copied.weight_1_move,
            copied.weight_kempe,
            copied.weight_2_swap,
        ) == (50, 2, 4, 16, 0.6, 0.2, 0.2)


def test_sa_params_defaults_kwargs_and_copying():
    sa_params = solvers.SimulatedAnnealing()
    assert (
        sa_params.num_iterations,
        sa_params.initial_temperature,
        sa_params.cooling_rate,
        sa_params.min_temperature,
        sa_params.weight_1_move,
        sa_params.weight_kempe,
        sa_params.weight_2_swap,
    ) == (10_000, 100.0, 0.999, 1e-3, 0.7, 0.15, 0.15)
    assert {"SimulatedAnnealing", "improve_slots"}.issubset(solvers.__all__)
    assert not hasattr(solvers, "improve_slots_sa")

    # Order-independent temperature kwargs and boundary initial_temperature == min_temperature.
    low_temp = solvers.SimulatedAnnealing(initial_temperature=0.0005, min_temperature=0.0001)
    assert (low_temp.initial_temperature, low_temp.min_temperature) == (0.0005, 0.0001)
    high_temp = solvers.SimulatedAnnealing(initial_temperature=500.0, min_temperature=200.0)
    assert (high_temp.initial_temperature, high_temp.min_temperature) == (500.0, 200.0)
    equal_temp = solvers.SimulatedAnnealing(initial_temperature=10.0, min_temperature=10.0)
    assert (equal_temp.initial_temperature, equal_temp.min_temperature) == (10.0, 10.0)

    sa_custom = solvers.SimulatedAnnealing(
        num_iterations=250,
        initial_temperature=25.0,
        cooling_rate=0.95,
        min_temperature=0.05,
        weight_1_move=0.6,
        weight_kempe=0.2,
        weight_2_swap=0.2,
    )
    sa_copy = copy.copy(sa_custom)
    sa_deep_copy = copy.deepcopy(sa_custom)
    sa_custom.num_iterations = 999
    sa_custom.set_temperature_bounds(1.0, 50.0)
    sa_custom.set_move_weights(0.1, 0.8, 0.1)
    for copied in (sa_copy, sa_deep_copy):
        assert (
            copied.num_iterations,
            copied.initial_temperature,
            copied.cooling_rate,
            copied.min_temperature,
            copied.weight_1_move,
            copied.weight_kempe,
            copied.weight_2_swap,
        ) == (250, 25.0, 0.95, 0.05, 0.6, 0.2, 0.2)


def test_lahc_params_defaults_kwargs_and_copying():
    lahc_params = solvers.LateAcceptance()
    assert (
        lahc_params.num_iterations,
        lahc_params.history_length,
        lahc_params.weight_1_move,
        lahc_params.weight_kempe,
        lahc_params.weight_2_swap,
    ) == (10_000, 5000, 0.7, 0.15, 0.15)
    assert {"LateAcceptance", "improve_slots"}.issubset(solvers.__all__)
    assert not hasattr(solvers, "improve_slots_lahc")

    lahc_custom = solvers.LateAcceptance(
        num_iterations=250,
        history_length=25,
        weight_1_move=0.6,
        weight_kempe=0.2,
        weight_2_swap=0.2,
    )
    lahc_copy = copy.copy(lahc_custom)
    lahc_deep_copy = copy.deepcopy(lahc_custom)
    lahc_custom.num_iterations = 999
    lahc_custom.history_length = 100
    lahc_custom.set_move_weights(0.1, 0.8, 0.1)
    for copied in (lahc_copy, lahc_deep_copy):
        assert (
            copied.num_iterations,
            copied.history_length,
            copied.weight_1_move,
            copied.weight_kempe,
            copied.weight_2_swap,
        ) == (250, 25, 0.6, 0.2, 0.2)


def test_gd_params_defaults_kwargs_and_copying():
    gd_params = solvers.GreatDeluge()
    assert (
        gd_params.num_iterations,
        gd_params.initial_level_factor,
        gd_params.weight_1_move,
        gd_params.weight_kempe,
        gd_params.weight_2_swap,
    ) == (10_000, 1.05, 0.7, 0.15, 0.15)
    assert {"GreatDeluge", "improve_slots"}.issubset(solvers.__all__)
    assert not hasattr(solvers, "improve_slots_gd")

    boundary = solvers.GreatDeluge(initial_level_factor=1.0)
    assert boundary.initial_level_factor == 1.0

    gd_custom = solvers.GreatDeluge(
        num_iterations=250,
        initial_level_factor=1.25,
        weight_1_move=0.6,
        weight_kempe=0.2,
        weight_2_swap=0.2,
    )
    gd_copy = copy.copy(gd_custom)
    gd_deep_copy = copy.deepcopy(gd_custom)
    gd_custom.num_iterations = 999
    gd_custom.initial_level_factor = 2.0
    gd_custom.set_move_weights(0.1, 0.8, 0.1)
    for copied in (gd_copy, gd_deep_copy):
        assert (
            copied.num_iterations,
            copied.initial_level_factor,
            copied.weight_1_move,
            copied.weight_kempe,
            copied.weight_2_swap,
        ) == (250, 1.25, 0.6, 0.2, 0.2)


def test_returned_collections_are_defensive_copies():
    section = solvers.ExamSection("S0", ["a", "b"], ["R0", "R1"])
    section.students.clear()
    section.eligible_rooms.clear()
    assert section.students == ["a", "b"]
    assert section.eligible_rooms == ["R0", "R1"]

    exam = solvers.Exam("E0", 3, [section], [0, DAY])
    exam.sections.clear()
    exam.eligible_timestamps.clear()
    assert len(exam.sections) == 1
    assert exam.eligible_timestamps == [0, DAY]

    problem = solvers.ProblemData([exam], [solvers.Room("R0", 10), solvers.Room("R1", 10)])
    problem.exams.codes.clear()
    problem.sections.codes.clear()
    problem.rooms.codes.clear()
    problem.campuses.names.clear()
    problem.students.codes.clear()
    problem.slots.timestamps.clear()
    problem.sections.exam_ids.clear()
    assert problem.exams.codes == ["E0"]
    assert problem.sections.codes == ["S0"]
    assert problem.rooms.codes == ["R0", "R1"]
    assert problem.campuses.names == ["default"]
    assert problem.students.codes == ["a", "b"]
    assert problem.slots.timestamps == [0, DAY]
    assert problem.sections.exam_ids == [0]


def test_problem_dimensions_and_capacity_pool_metadata(large_problem_data):
    exams, timestamps, rooms, _ = large_problem_data

    problem = solvers.ProblemData(exams, rooms)

    assert problem.exams.count == 120
    assert len(problem.exams) == 120
    assert problem.sections.count == 120
    assert len(problem.sections) == 120
    assert problem.rooms.count == 8
    assert len(problem.rooms) == 8
    assert problem.campuses.count == 2
    assert len(problem.campuses) == 2
    assert problem.room_pools.count == 1
    assert len(problem.room_pools) == 1
    assert problem.rooms.total_capacity == sum(room.capacity for room in rooms)
    assert problem.slots.count == 20
    assert len(problem.slots) == 20
    assert problem.students.count == 12 * 15
    assert len(problem.students) == 12 * 15
    assert problem.students.total_enrollments == 120 * 15
    assert problem.exams.codes == [exam.code for exam in exams]
    assert problem.sections.codes == [f"UET{i:03d}_SEC1" for i in range(120)]
    assert problem.rooms.codes == [room.code for room in rooms]
    assert problem.campuses.names == ["Ton That Thuyet", "Xuan Thuy"]
    assert len(problem.students.codes) == problem.students.count
    assert problem.students.codes == sorted(problem.students.codes)
    assert problem.slots.timestamps == timestamps
    assert problem.sections.exam_ids == list(range(120))


def test_problem_substructs_keep_parent_alive_and_drop_legacy_flat_names():
    import gc

    exam = solvers.Exam("E0", 3, [solvers.ExamSection("S0", ["a"], ["R0"])], [0])
    exams_view = solvers.ProblemData([exam], [solvers.Room("R0", 10)]).exams
    gc.collect()
    assert exams_view.count == 1
    assert len(exams_view) == 1
    assert exams_view.codes == ["E0"]

    problem = solvers.ProblemData([exam], [solvers.Room("R0", 10)])
    legacy_names = (
        "num_exams",
        "num_slots",
        "num_rooms",
        "num_campuses",
        "num_room_pools",
        "num_sections",
        "num_students",
        "num_enrollments",
        "total_room_capacity",
        "exam_codes",
        "section_codes",
        "room_codes",
        "campus_names",
        "student_codes",
        "slot_timestamps",
        "section_to_exam",
    )
    for name in legacy_names:
        assert not hasattr(problem, name)


def test_problem_groups_restricted_feasible_rooms_into_distinct_pools():
    rooms = [
        solvers.Room("R0", 20, "C0"),
        solvers.Room("R1", 30, "C0"),
        solvers.Room("R2", 40, "C1"),
    ]
    exams = [
        solvers.Exam("E0", 2, [solvers.ExamSection("S0", ["a"], ["R0", "R1", "R2"])], [0]),
        solvers.Exam("E1", 2, [solvers.ExamSection("S1", ["b"], ["R0", "R1"])], [0]),
        solvers.Exam("E2", 2, [solvers.ExamSection("S2", ["c"], ["R1", "R0"])], [0]),
        solvers.Exam("E3", 2, [solvers.ExamSection("S3", ["d"], ["R2"])], [0]),
    ]
    problem = solvers.ProblemData(exams, rooms)
    assert problem.rooms.total_capacity == 90
    assert problem.room_pools.count == 3


def test_sparse_and_negative_timestamps_build_sorted_union_slots():
    e0 = solvers.Exam("E0", 2, [solvers.ExamSection("S0", ["shared"], ["R0"])], [2 * DAY, -DAY])
    e1 = solvers.Exam("E1", 4, [solvers.ExamSection("S1", ["shared"], ["R0"])], [2 * DAY, 0])
    problem = solvers.ProblemData([e0, e1], [solvers.Room("R0", 10)])

    assert problem.slots.timestamps == [-DAY, 0, 2 * DAY]
    assert problem.slots.count == 3


def test_sa_auto_cooling_rate_none_defaults_and_copying():
    auto_cooling_sa_params = solvers.SimulatedAnnealing(cooling_rate=None)
    assert auto_cooling_sa_params.cooling_rate is None
    sa_copy = copy.copy(auto_cooling_sa_params)
    auto_cooling_sa_params.cooling_rate = 0.95
    assert sa_copy.cooling_rate is None


def test_renamed_stage1_config_classes_have_no_legacy_aliases():
    legacy_names = (
        "ConstructionParams",
        "AcoParams",
        "LsParams",
        "TabuParams",
        "SaParams",
        "GdParams",
        "LahcParams",
    )
    for name in legacy_names:
        assert name not in solvers.__all__
        assert not hasattr(solvers, name)

    expected_names = {
        "DsaturConstruction",
        "AntColonyOptimization",
        "LocalSearch",
        "TabuSearch",
        "SimulatedAnnealing",
        "GreatDeluge",
        "LateAcceptance",
        "EvaluationParams",
        "RoomAssignmentParams",
        "SearchBudget",
    }
    assert expected_names.issubset(solvers.__all__)
    assert not hasattr(solvers, "MemeticAntColonyOptimization")
    assert not hasattr(solvers, "DEFAULT_MEMETIC_LOCAL_SEARCH_MAX_IMPROVEMENTS")
    assert not hasattr(solvers, "DEFAULT_MEMETIC_LOCAL_SEARCH_PATIENCE")
    assert not hasattr(solvers.cetp_solvers, "construct_slots_memetic_aco")


def test_config_classes_support_repr_eq_and_json_to_dict():
    class _SerializableConfig(Protocol):
        def to_dict(self) -> dict[str, Any]: ...

    pairs: list[tuple[_SerializableConfig, _SerializableConfig, str]] = [
        (
            solvers.EvaluationParams(),
            solvers.EvaluationParams(
                penalty_decay_base=3.0,
                max_penalty_days=5.0,
                high_load_penalty_weight=500.0,
                high_load_threshold=0.75,
            ),
            "EvaluationParams",
        ),
        (
            solvers.SearchBudget(),
            solvers.SearchBudget(time_limit=1.5),
            "SearchBudget",
        ),
        (
            solvers.DsaturConstruction(),
            solvers.DsaturConstruction(candidate_list_size=3, max_retries=None),
            "DsaturConstruction",
        ),
        (
            solvers.AntColonyOptimization(),
            solvers.AntColonyOptimization(
                num_iterations=25,
                tau_min=0.05,
                tau_max=2.0,
                heuristic_smoothing=0.25,
                intensifier=solvers.LocalSearch(max_improvements=10, patience=40),
            ),
            "AntColonyOptimization",
        ),
        (
            solvers.LocalSearch(),
            solvers.LocalSearch(
                weight_1_move=0.6, weight_kempe=0.2, weight_2_swap=0.2, max_improvements=5
            ),
            "LocalSearch",
        ),
        (
            solvers.TabuSearch(),
            solvers.TabuSearch(num_iterations=100, min_tenure=3, max_tenure=9),
            "TabuSearch",
        ),
        (
            solvers.SimulatedAnnealing(),
            solvers.SimulatedAnnealing(
                initial_temperature=50.0,
                min_temperature=0.1,
                cooling_rate=None,
            ),
            "SimulatedAnnealing",
        ),
        (
            solvers.LateAcceptance(),
            solvers.LateAcceptance(num_iterations=200, history_length=20),
            "LateAcceptance",
        ),
        (
            solvers.GreatDeluge(),
            solvers.GreatDeluge(num_iterations=200, initial_level_factor=1.2),
            "GreatDeluge",
        ),
        (
            solvers.RoomAssignmentParams(),
            solvers.RoomAssignmentParams(slot_time_limit=2.5, num_workers=2),
            "RoomAssignmentParams",
        ),
    ]

    for default_config, custom_config, class_name in pairs:
        assert default_config == copy.copy(default_config)
        assert custom_config == copy.deepcopy(custom_config)
        assert default_config != custom_config
        assert default_config != "not-a-config"

        rendered = repr(custom_config)
        assert rendered.startswith(f"{class_name}(")
        assert rendered.endswith(")")

        as_dict = custom_config.to_dict()
        assert isinstance(as_dict, dict)
        assert json.loads(json.dumps(as_dict, allow_nan=False)) == as_dict

    assert solvers.DsaturConstruction() != solvers.SearchBudget()


def test_result_types_support_repr_eq_and_json_to_dict():
    point = solvers.ProgressPoint(elapsed_seconds=0.25, penalty=12.5)
    same_point = solvers.ProgressPoint(elapsed_seconds=0.25, penalty=12.5)
    other_point = solvers.ProgressPoint(elapsed_seconds=0.5, penalty=8.0)

    assert point == same_point
    assert point != other_point
    assert point != "not-a-point"
    assert repr(point) == "ProgressPoint(elapsed_seconds=0.25, penalty=12.5)"
    assert point.to_dict() == {"elapsed_seconds": 0.25, "penalty": 12.5}
    assert json.loads(json.dumps(point.to_dict(), allow_nan=False)) == point.to_dict()

    default_point = solvers.ProgressPoint()
    assert default_point.to_dict() == {"elapsed_seconds": 0.0, "penalty": None}
    assert json.loads(json.dumps(default_point.to_dict(), allow_nan=False)) == (
        default_point.to_dict()
    )

    empty_result = solvers.SlotResult()
    assert empty_result == solvers.SlotResult()
    assert empty_result.to_dict()["is_found"] is False
    assert empty_result.to_dict()["penalty"] is None
    assert empty_result.to_dict()["proximity_penalty"] is None
    assert empty_result.to_dict()["high_load_penalty"] is None
    assert json.loads(json.dumps(empty_result.to_dict(), allow_nan=False)) == (
        empty_result.to_dict()
    )

    found_result = solvers.SlotResult(
        schedule=[0, 1],
        penalty=4.5,
        elapsed_seconds=0.1,
        iterations=10,
        is_stopped_early=True,
        history=[point],
    )
    assert found_result != empty_result
    assert found_result == solvers.SlotResult(
        schedule=[0, 1],
        penalty=4.5,
        elapsed_seconds=0.1,
        iterations=10,
        is_stopped_early=True,
        history=[same_point],
    )
    assert repr(found_result).startswith("SlotResult(")
    found_dict = found_result.to_dict()
    assert found_dict == {
        "is_found": True,
        "schedule": [0, 1],
        "penalty": 4.5,
        "proximity_penalty": 4.5,
        "high_load_penalty": 0.0,
        "elapsed_seconds": 0.1,
        "iterations": 10,
        "is_stopped_early": True,
        "history": [{"elapsed_seconds": 0.25, "penalty": 12.5}],
    }
    assert json.loads(json.dumps(found_dict, allow_nan=False)) == found_dict

    section = solvers.ExamSection("S0", ["a", "b"], ["R0"])
    exam = solvers.Exam("E0", 3, [section], [0])
    problem = solvers.ProblemData([exam], [solvers.Room("R0", 10, "Main")])
    assignment = solvers.assign_rooms(problem, [0])

    infeasible_problem = solvers.ProblemData(
        [
            solvers.Exam("E0", 3, [solvers.ExamSection("S0", ["a"], ["R0"])], [0]),
            solvers.Exam("E1", 3, [solvers.ExamSection("S1", ["b"], ["R0"])], [0]),
        ],
        [solvers.Room("R0", 1, "Main")],
    )
    infeasible_assignment = solvers.assign_rooms(infeasible_problem, [0, 0])

    assert assignment == assignment
    assert assignment != infeasible_assignment
    assert assignment != found_result
    assert repr(assignment).startswith("RoomAssignment(")
    assignment_dict = assignment.to_dict()
    assert assignment_dict["is_found"] is True
    assert assignment_dict["status"] in ("OPTIMAL", "FEASIBLE")
    assert assignment_dict["room_count"] == 1
    assert assignment_dict["rooms_by_section"] == [[0]]
    assert json.loads(json.dumps(assignment_dict, allow_nan=False)) == assignment_dict

    infeasible_dict = infeasible_assignment.to_dict()
    assert infeasible_dict["is_found"] is False
    assert infeasible_dict["status"] == "INFEASIBLE"
    assert json.loads(json.dumps(infeasible_dict, allow_nan=False)) == infeasible_dict


def test_trajectory_move_weights_normalize_on_save_and_serialize_to_dict():
    scaled = solvers.SimulatedAnnealing(weight_1_move=7.0, weight_kempe=1.5, weight_2_swap=1.5)
    canonical = solvers.SimulatedAnnealing(weight_1_move=0.7, weight_kempe=0.15, weight_2_swap=0.15)
    assert scaled == canonical
    assert scaled.to_dict()["weight_1_move"] == pytest.approx(0.7)
    assert scaled.to_dict()["weight_kempe"] == pytest.approx(0.15)
    assert scaled.to_dict()["weight_2_swap"] == pytest.approx(0.15)

    equal_weights = solvers.LocalSearch(weight_1_move=1.0, weight_kempe=1.0, weight_2_swap=1.0)
    assert equal_weights.weight_1_move == pytest.approx(1.0 / 3.0)
    assert equal_weights.weight_kempe == pytest.approx(1.0 / 3.0)
    assert equal_weights.weight_2_swap == pytest.approx(1.0 / 3.0)

    # Single-property mutation renormalizes immediately without order-dependent failures.
    local_search = solvers.LocalSearch()
    local_search.weight_1_move = 0.0
    assert local_search.weight_1_move == pytest.approx(0.0)
    assert local_search.weight_kempe == pytest.approx(0.5)
    assert local_search.weight_2_swap == pytest.approx(0.5)


def test_all_trajectory_improvers_share_unified_default_operator_weights():
    expected_weights = (0.7, 0.15, 0.15)
    for params in (
        solvers.LocalSearch(),
        solvers.TabuSearch(),
        solvers.SimulatedAnnealing(),
        solvers.LateAcceptance(),
        solvers.GreatDeluge(),
    ):
        assert (
            params.weight_1_move,
            params.weight_2_swap,
            params.weight_kempe,
        ) == pytest.approx(expected_weights)


def test_slot_result_decomposes_proximity_and_high_load_penalty() -> None:
    explicit_result = solvers.SlotResult(
        schedule=[0, 1],
        penalty=12.5,
        elapsed_seconds=0.2,
        iterations=5,
        is_stopped_early=False,
        history=[],
        proximity_penalty=10.0,
        high_load_penalty=2.5,
    )
    assert explicit_result.proximity_penalty == pytest.approx(10.0)
    assert explicit_result.high_load_penalty == pytest.approx(2.5)
    assert explicit_result.to_dict()["proximity_penalty"] == pytest.approx(10.0)
    assert explicit_result.to_dict()["high_load_penalty"] == pytest.approx(2.5)

    rooms = [solvers.Room("R0", 20, "C0"), solvers.Room("R1", 20, "C0")]
    students_0 = [f"a_{index}" for index in range(18)]
    students_1 = ["a_0", *[f"b_{index}" for index in range(1, 18)]]
    students_2 = ["b_1", *[f"c_{index}" for index in range(1, 18)]]
    slots_timestamps = [0, 86400]
    eligible = ["R0", "R1"]
    problem = solvers.ProblemData(
        [
            solvers.Exam(
                "E0", 3, [solvers.ExamSection("S0", students_0, eligible)], slots_timestamps
            ),
            solvers.Exam(
                "E1", 3, [solvers.ExamSection("S1", students_1, eligible)], slots_timestamps
            ),
            solvers.Exam(
                "E2", 3, [solvers.ExamSection("S2", students_2, eligible)], slots_timestamps
            ),
        ],
        rooms,
    )

    for high_load_weight in (0.0, 500.0):
        evaluation_params = solvers.EvaluationParams(
            high_load_penalty_weight=high_load_weight,
            high_load_threshold=0.8,
        )
        for constructor, improver in (
            (solvers.DsaturConstruction(), None),
            (solvers.DsaturConstruction(), solvers.LocalSearch()),
            (solvers.DsaturConstruction(), solvers.SimulatedAnnealing(num_iterations=200)),
            (solvers.AntColonyOptimization(num_iterations=5, num_ants=4, num_workers=1), None),
        ):
            result = solvers.solve_slots(
                problem,
                constructor,
                evaluation_params,
                improver=improver,
                base_seed=42,
            )
            assert result.is_found is True
            diagnostics = solvers.diagnose_schedule(problem, result.schedule, evaluation_params)
            assert (
                abs((result.proximity_penalty + result.high_load_penalty) - result.penalty) <= 1e-9
            )
            assert result.proximity_penalty == pytest.approx(
                diagnostics.proximity_penalty, abs=1e-9
            )
            assert result.high_load_penalty == pytest.approx(
                diagnostics.high_load_penalty, abs=1e-9
            )
            if high_load_weight == 0.0:
                assert result.high_load_penalty == 0.0
            else:
                assert result.high_load_penalty > 0.0
                assert result.proximity_penalty > 0.0


@pytest.mark.parametrize(
    "intensifier",
    [
        solvers.LocalSearch(max_improvements=5, patience=20),
        solvers.TabuSearch(num_iterations=10, candidate_list_size=8),
        solvers.SimulatedAnnealing(num_iterations=25, initial_temperature=10.0),
        solvers.LateAcceptance(num_iterations=25, history_length=10),
        solvers.GreatDeluge(num_iterations=25, initial_level_factor=1.1),
    ],
    ids=["ls", "ts", "sa", "lahc", "gd"],
)
def test_aco_intensifier_copy_isolation_equality_and_serialization(intensifier):
    pure = solvers.AntColonyOptimization()
    assert pure.intensifier is None
    assert pure.to_dict()["intensifier"] is None

    aco = solvers.AntColonyOptimization(intensifier=intensifier)
    assert aco != pure
    assert aco.intensifier == intensifier

    copied = copy.copy(aco)
    deep_copied = copy.deepcopy(aco)
    assert copied == aco
    assert deep_copied == aco

    intensifier.set_move_weights(1.0, 0.0, 0.0)
    assert aco.intensifier != intensifier
    assert copied == aco
    assert copied.intensifier is not None
    assert aco.intensifier is not None
    assert copied.intensifier.to_dict() == aco.intensifier.to_dict()

    aco.intensifier = None
    assert aco.intensifier is None
    assert copied.intensifier is not None

    payload = copied.to_dict()
    assert json.loads(json.dumps(payload, allow_nan=False)) == payload
    assert payload["intensifier"] == {
        "type": type(copied.intensifier).__name__,
        "params": copied.intensifier.to_dict(),
    }


def test_aco_rejects_invalid_intensifier_types():
    with pytest.raises(TypeError):
        solvers.AntColonyOptimization(intensifier="not-an-intensifier")  # type: ignore[arg-type]

    aco = solvers.AntColonyOptimization()
    with pytest.raises(TypeError):
        aco.intensifier = solvers.DsaturConstruction()  # type: ignore[assignment]
