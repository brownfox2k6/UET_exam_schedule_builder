"""Domain objects, solver parameters, and ProblemData preprocessing contracts."""

import copy

import solvers
from tests.solvers.helpers import DAY


def test_exam_and_section_initialization_and_sorting():
    section1 = solvers.ExamSection(
        "CS101_1", ["24000002", "24000001"], ["R002", "R001"]
    )
    section2 = solvers.ExamSection("CS101_2", ["24000003"], ["R002"])

    assert section1.code == "CS101_1"
    assert section1.students == ["24000001", "24000002"]
    assert section1.feasible_rooms == ["R001", "R002"]
    assert section2.students == ["24000003"]
    assert section2.feasible_rooms == ["R002"]

    exam = solvers.Exam("CS101", 3, [section2, section1], [1716642000, 1716613200])

    assert exam.code == "CS101"
    assert exam.credits == 3
    assert exam.student_count == 3
    assert [section.code for section in exam.sections] == ["CS101_1", "CS101_2"]
    assert exam.feasible_timestamps == [1716613200, 1716642000]


def test_room_initialization_and_properties():
    default_room = solvers.Room("201-G2", 40)
    assert default_room.code == "201-G2"
    assert default_room.capacity == 40
    assert default_room.location == "default"
    assert not hasattr(default_room, "type")

    room = solvers.Room("101-T", 80, "Ton That Thuyet")
    assert room.code == "101-T"
    assert room.location == "Ton That Thuyet"
    assert room.capacity == 80


def test_solver_param_defaults_kwargs_and_copying():
    eval_params = solvers.EvalParams()
    construction_params = solvers.ConstructionParams()
    aco_params = solvers.AcoParams()
    ls_params = solvers.LsParams()
    room_params = solvers.RoomAssignmentParams()
    budget = solvers.SearchBudget()

    assert eval_params.penalty_decay_base == 2.0
    assert (
        construction_params.candidate_list_size,
        construction_params.max_retries,
    ) == (1, 100)
    assert (
        aco_params.num_iters,
        aco_params.num_ants,
        aco_params.alpha,
        aco_params.beta,
        aco_params.rho,
        aco_params.tau_min,
        aco_params.tau_max,
        aco_params.max_retries,
        aco_params.num_workers,
    ) == (100, 10, 1.0, 2.0, 0.1, 0.01, 1.0, 100, 1)
    assert (
        ls_params.prob_1_move,
        ls_params.prob_kempe,
        ls_params.max_improvements,
        ls_params.patience,
    ) == (0.5, 0.0, 10, 100)
    assert (room_params.slot_time_limit, room_params.num_workers) == (5.0, 1)
    assert budget.time_limit is None
    assert not hasattr(solvers, "Hyperparams")
    assert set(solvers.__all__) >= {
        "ConstructionParams",
        "ProgressCallback",
        "SlotConstructor",
        "SlotImprover",
        "TimetableResult",
        "construct_slots",
        "evaluate_schedule",
        "solve_timetable",
    }

    timed_budget = solvers.SearchBudget(1.5)
    assert timed_budget.time_limit == 1.5
    timed_budget.time_limit = None
    assert timed_budget.time_limit is None

    # Kwargs initialization and copy isolation.
    aco_custom = solvers.AcoParams(
        num_iters=12, tau_min=2.0, tau_max=3.0, num_workers=2
    )
    aco_copy = copy.copy(aco_custom)
    aco_custom.num_iters = 99
    aco_custom.num_workers = 4
    assert (
        aco_copy.num_iters,
        aco_copy.tau_min,
        aco_copy.tau_max,
        aco_copy.num_workers,
    ) == (12, 2.0, 3.0, 2)

    assert solvers.ConstructionParams(max_retries=None).max_retries is None
    assert solvers.AcoParams(num_iters=None).num_iters is None
    assert (
        solvers.LsParams(max_improvements=None, patience=None).max_improvements is None
    )
    assert solvers.LsParams(max_improvements=None, patience=None).patience is None
    assert solvers.TabuParams(num_iters=None).num_iters is None
    assert solvers.SaParams(num_iters=None).num_iters is None
    assert solvers.SaParams(num_iters=0).num_iters == 0
    assert solvers.LahcParams(num_iters=None).num_iters is None
    assert solvers.LahcParams(num_iters=0).num_iters == 0
    assert solvers.GdParams(num_iters=None).num_iters is None
    assert solvers.GdParams(num_iters=0).num_iters == 0

    ls_custom = solvers.LsParams(
        prob_1_move=0.2, prob_kempe=0.8, max_improvements=5, patience=20
    )
    ls_copy = copy.deepcopy(ls_custom)
    ls_custom.set_move_probs(1.0, 0.0)
    assert (
        ls_copy.prob_1_move,
        ls_copy.prob_kempe,
        ls_copy.max_improvements,
        ls_copy.patience,
    ) == (
        0.2,
        0.8,
        5,
        20,
    )

    custom_construction = solvers.ConstructionParams(
        candidate_list_size=3, max_retries=7
    )
    copied_construction = copy.copy(custom_construction)
    custom_construction.candidate_list_size = 1
    assert (
        copied_construction.candidate_list_size,
        copied_construction.max_retries,
    ) == (3, 7)

    eval_copy = copy.copy(solvers.EvalParams(penalty_decay_base=3.5))
    assert eval_copy.penalty_decay_base == 3.5

    room_copy = copy.copy(
        solvers.RoomAssignmentParams(slot_time_limit=1.25, num_workers=2)
    )
    assert (room_copy.slot_time_limit, room_copy.num_workers) == (1.25, 2)

    budget_copy = copy.copy(solvers.SearchBudget(time_limit=2.5))
    assert budget_copy.time_limit == 2.5


def test_tabu_params_defaults_kwargs_and_copying():
    tabu_params = solvers.TabuParams()
    assert (
        tabu_params.num_iters,
        tabu_params.min_tenure,
        tabu_params.max_tenure,
        tabu_params.candidate_list_size,
        tabu_params.prob_1_move,
        tabu_params.prob_kempe,
    ) == (500, 7, 15, 64, 0.7, 0.15)
    assert "TabuParams" in solvers.__all__
    assert "solve_slots_tabu" not in solvers.__all__
    assert not hasattr(solvers, "solve_slots_tabu")
    assert not hasattr(tabu_params, "max_retries")

    tabu_custom = solvers.TabuParams(
        num_iters=50,
        min_tenure=2,
        max_tenure=4,
        candidate_list_size=0,
        prob_1_move=0.6,
        prob_kempe=0.2,
    )
    tabu_copy = copy.copy(tabu_custom)
    tabu_deep_copy = copy.deepcopy(tabu_custom)
    tabu_custom.num_iters = 999
    tabu_custom.set_tenure_bounds(10, 20)
    tabu_custom.set_move_probs(0.1, 0.1)
    for copied in (tabu_copy, tabu_deep_copy):
        assert (
            copied.num_iters,
            copied.min_tenure,
            copied.max_tenure,
            copied.candidate_list_size,
            copied.prob_1_move,
            copied.prob_kempe,
        ) == (50, 2, 4, 0, 0.6, 0.2)


def test_sa_params_defaults_kwargs_and_copying():
    sa_params = solvers.SaParams()
    assert (
        sa_params.num_iters,
        sa_params.initial_temp,
        sa_params.cooling_rate,
        sa_params.min_temp,
        sa_params.prob_1_move,
        sa_params.prob_kempe,
    ) == (10_000, 100.0, 0.999, 1e-3, 0.7, 0.15)
    assert {"SaParams", "improve_slots_sa"}.issubset(solvers.__all__)

    # Order-independent temperature kwargs and boundary initial_temp == min_temp.
    low_temp = solvers.SaParams(initial_temp=0.0005, min_temp=0.0001)
    assert (low_temp.initial_temp, low_temp.min_temp) == (0.0005, 0.0001)
    high_temp = solvers.SaParams(initial_temp=500.0, min_temp=200.0)
    assert (high_temp.initial_temp, high_temp.min_temp) == (500.0, 200.0)
    equal_temp = solvers.SaParams(initial_temp=10.0, min_temp=10.0)
    assert (equal_temp.initial_temp, equal_temp.min_temp) == (10.0, 10.0)

    sa_custom = solvers.SaParams(
        num_iters=250,
        initial_temp=25.0,
        cooling_rate=0.95,
        min_temp=0.05,
        prob_1_move=0.6,
        prob_kempe=0.2,
    )
    sa_copy = copy.copy(sa_custom)
    sa_deep_copy = copy.deepcopy(sa_custom)
    sa_custom.num_iters = 999
    sa_custom.set_temp_bounds(1.0, 50.0)
    sa_custom.set_move_probs(0.1, 0.1)
    for copied in (sa_copy, sa_deep_copy):
        assert (
            copied.num_iters,
            copied.initial_temp,
            copied.cooling_rate,
            copied.min_temp,
            copied.prob_1_move,
            copied.prob_kempe,
        ) == (250, 25.0, 0.95, 0.05, 0.6, 0.2)


def test_lahc_params_defaults_kwargs_and_copying():
    lahc_params = solvers.LahcParams()
    assert (
        lahc_params.num_iters,
        lahc_params.history_length,
        lahc_params.prob_1_move,
        lahc_params.prob_kempe,
    ) == (10_000, 50, 0.7, 0.15)
    assert {"LahcParams", "improve_slots_lahc"}.issubset(solvers.__all__)

    lahc_custom = solvers.LahcParams(
        num_iters=250,
        history_length=25,
        prob_1_move=0.6,
        prob_kempe=0.2,
    )
    lahc_copy = copy.copy(lahc_custom)
    lahc_deep_copy = copy.deepcopy(lahc_custom)
    lahc_custom.num_iters = 999
    lahc_custom.history_length = 100
    lahc_custom.set_move_probs(0.1, 0.1)
    for copied in (lahc_copy, lahc_deep_copy):
        assert (
            copied.num_iters,
            copied.history_length,
            copied.prob_1_move,
            copied.prob_kempe,
        ) == (250, 25, 0.6, 0.2)


def test_gd_params_defaults_kwargs_and_copying():
    gd_params = solvers.GdParams()
    assert (
        gd_params.num_iters,
        gd_params.initial_level_factor,
        gd_params.flexibility,
        gd_params.prob_1_move,
        gd_params.prob_kempe,
    ) == (10_000, 1.05, 0.0, 0.7, 0.15)
    assert {"GdParams", "improve_slots_gd"}.issubset(solvers.__all__)

    boundary = solvers.GdParams(initial_level_factor=1.0, flexibility=1.0)
    assert (boundary.initial_level_factor, boundary.flexibility) == (1.0, 1.0)

    gd_custom = solvers.GdParams(
        num_iters=250,
        initial_level_factor=1.25,
        flexibility=0.4,
        prob_1_move=0.6,
        prob_kempe=0.2,
    )
    gd_copy = copy.copy(gd_custom)
    gd_deep_copy = copy.deepcopy(gd_custom)
    gd_custom.num_iters = 999
    gd_custom.initial_level_factor = 2.0
    gd_custom.flexibility = 0.9
    gd_custom.set_move_probs(0.1, 0.1)
    for copied in (gd_copy, gd_deep_copy):
        assert (
            copied.num_iters,
            copied.initial_level_factor,
            copied.flexibility,
            copied.prob_1_move,
            copied.prob_kempe,
        ) == (250, 1.25, 0.4, 0.6, 0.2)


def test_returned_collections_are_defensive_copies():
    section = solvers.ExamSection("S0", ["a", "b"], ["R0", "R1"])
    section.students.clear()
    section.feasible_rooms.clear()
    assert section.students == ["a", "b"]
    assert section.feasible_rooms == ["R0", "R1"]

    exam = solvers.Exam("E0", 3, [section], [0, DAY])
    exam.sections.clear()
    exam.feasible_timestamps.clear()
    assert len(exam.sections) == 1
    assert exam.feasible_timestamps == [0, DAY]

    problem = solvers.ProblemData(
        [exam], [solvers.Room("R0", 10), solvers.Room("R1", 10)]
    )
    problem.exam_codes.clear()
    problem.section_codes.clear()
    problem.room_codes.clear()
    problem.location_names.clear()
    problem.student_codes.clear()
    problem.slot_timestamps.clear()
    problem.section_to_exam.clear()
    assert problem.exam_codes == ["E0"]
    assert problem.section_codes == ["S0"]
    assert problem.room_codes == ["R0", "R1"]
    assert problem.location_names == ["default"]
    assert problem.student_codes == ["a", "b"]
    assert problem.slot_timestamps == [0, DAY]
    assert problem.section_to_exam == [0]


def test_problem_dimensions_and_capacity_pool_metadata(large_problem_data):
    exams, timestamps, rooms, _ = large_problem_data

    problem = solvers.ProblemData(exams, rooms)

    assert problem.num_exams == 120
    assert problem.num_sections == 120
    assert problem.num_rooms == 8
    assert problem.num_locations == 2
    assert problem.num_room_pools == 1
    assert problem.total_room_capacity == sum(room.capacity for room in rooms)
    assert problem.num_slots == 20
    assert problem.num_students == 12 * 15
    assert problem.num_enrollments == 120 * 15
    assert problem.exam_codes == [exam.code for exam in exams]
    assert problem.section_codes == [f"UET{i:03d}_SEC1" for i in range(120)]
    assert problem.room_codes == [room.code for room in rooms]
    assert problem.location_names == ["Ton That Thuyet", "Xuan Thuy"]
    assert len(problem.student_codes) == problem.num_students
    assert problem.student_codes == sorted(problem.student_codes)
    assert problem.slot_timestamps == timestamps
    assert problem.section_to_exam == list(range(120))


def test_problem_groups_restricted_feasible_rooms_into_distinct_pools():
    rooms = [
        solvers.Room("R0", 20, "C0"),
        solvers.Room("R1", 30, "C0"),
        solvers.Room("R2", 40, "C1"),
    ]
    exams = [
        solvers.Exam(
            "E0", 2, [solvers.ExamSection("S0", ["a"], ["R0", "R1", "R2"])], [0]
        ),
        solvers.Exam("E1", 2, [solvers.ExamSection("S1", ["b"], ["R0", "R1"])], [0]),
        solvers.Exam("E2", 2, [solvers.ExamSection("S2", ["c"], ["R1", "R0"])], [0]),
        solvers.Exam("E3", 2, [solvers.ExamSection("S3", ["d"], ["R2"])], [0]),
    ]
    problem = solvers.ProblemData(exams, rooms)
    assert problem.total_room_capacity == 90
    assert problem.num_room_pools == 3


def test_sparse_and_negative_timestamps_build_sorted_union_slots():
    e0 = solvers.Exam(
        "E0", 2, [solvers.ExamSection("S0", ["shared"], ["R0"])], [2 * DAY, -DAY]
    )
    e1 = solvers.Exam(
        "E1", 4, [solvers.ExamSection("S1", ["shared"], ["R0"])], [2 * DAY, 0]
    )
    problem = solvers.ProblemData([e0, e1], [solvers.Room("R0", 10)])

    assert problem.slot_timestamps == [-DAY, 0, 2 * DAY]
    assert problem.num_slots == 3


def test_extended_metaheuristic_params_defaults_kwargs_and_copying():
    aco_default = solvers.AcoParams()
    assert (
        aco_default.incumbent_prob,
        aco_default.stagnation_limit,
        aco_default.local_search_steps,
    ) == (0.0, None, 0)
    aco_custom = solvers.AcoParams(
        incumbent_prob=0.35, stagnation_limit=12, local_search_steps=50
    )
    aco_copy = copy.deepcopy(aco_custom)
    aco_custom.incumbent_prob = 0.9
    aco_custom.stagnation_limit = None
    aco_custom.local_search_steps = 0
    assert (
        aco_copy.incumbent_prob,
        aco_copy.stagnation_limit,
        aco_copy.local_search_steps,
    ) == (0.35, 12, 50)

    ls_default = solvers.LsParams()
    assert ls_default.systematic is False
    ls_custom = solvers.LsParams(systematic=True)
    ls_copy = copy.copy(ls_custom)
    ls_custom.systematic = False
    assert ls_copy.systematic is True

    tabu_default = solvers.TabuParams()
    assert tabu_default.diversification_patience is None
    tabu_custom = solvers.TabuParams(diversification_patience=25)
    tabu_copy = copy.copy(tabu_custom)
    tabu_custom.diversification_patience = None
    assert tabu_copy.diversification_patience == 25

    sa_default = solvers.SaParams()
    assert (
        sa_default.auto_initial_temp,
        sa_default.initial_acceptance_prob,
        sa_default.reheat_patience,
        sa_default.reheat_factor,
    ) == (False, 0.8, None, 0.5)
    sa_custom = solvers.SaParams(
        auto_initial_temp=True,
        initial_acceptance_prob=0.65,
        reheat_patience=200,
        reheat_factor=0.75,
    )
    sa_copy = copy.deepcopy(sa_custom)
    sa_custom.auto_initial_temp = False
    sa_custom.initial_acceptance_prob = 0.5
    sa_custom.reheat_patience = None
    sa_custom.reheat_factor = 0.25
    assert (
        sa_copy.auto_initial_temp,
        sa_copy.initial_acceptance_prob,
        sa_copy.reheat_patience,
        sa_copy.reheat_factor,
    ) == (True, 0.65, 200, 0.75)

    lahc_default = solvers.LahcParams()
    assert lahc_default.restart_patience is None
    lahc_custom = solvers.LahcParams(restart_patience=300)
    lahc_copy = copy.copy(lahc_custom)
    lahc_custom.restart_patience = None
    assert lahc_copy.restart_patience == 300

    gd_default = solvers.GdParams()
    assert (
        gd_default.final_level_factor,
        gd_default.decay_exponent,
        gd_default.reheat_patience,
    ) == (0.0, 1.0, None)
    gd_custom = solvers.GdParams(
        final_level_factor=0.25, decay_exponent=2.0, reheat_patience=150
    )
    gd_copy = copy.deepcopy(gd_custom)
    gd_custom.final_level_factor = 0.5
    gd_custom.decay_exponent = 0.5
    gd_custom.reheat_patience = None
    assert (
        gd_copy.final_level_factor,
        gd_copy.decay_exponent,
        gd_copy.reheat_patience,
    ) == (0.25, 2.0, 150)


def test_guided_prob_reactive_tenure_and_auto_cooling_rate_defaults_and_copying():
    for factory in (
        solvers.LsParams,
        solvers.TabuParams,
        solvers.SaParams,
        solvers.LahcParams,
        solvers.GdParams,
    ):
        default_params = factory()
        assert default_params.guided_prob == 0.0
        custom = factory(guided_prob=0.6)
        copied = copy.copy(custom)
        custom.guided_prob = 0.1
        assert copied.guided_prob == 0.6

    tabu_default = solvers.TabuParams()
    assert tabu_default.reactive_tenure is False
    tabu_custom = solvers.TabuParams(reactive_tenure=True)
    tabu_copy = copy.deepcopy(tabu_custom)
    tabu_custom.reactive_tenure = False
    assert tabu_copy.reactive_tenure is True

    auto_cooling_sa_params = solvers.SaParams(cooling_rate=None)
    assert auto_cooling_sa_params.cooling_rate is None
    sa_copy = copy.copy(auto_cooling_sa_params)
    auto_cooling_sa_params.cooling_rate = 0.95
    assert sa_copy.cooling_rate is None
