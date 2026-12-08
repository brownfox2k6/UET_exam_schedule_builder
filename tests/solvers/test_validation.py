"""Input, parameter, and schedule validation contracts across the Python API."""

import pytest

import solvers
from tests.solvers.helpers import (
    TIMESTAMPS,
    assert_native_rejects,
    assign_rooms_for,
    make_exam,
)

# --- Hyperparameter validation ---


@pytest.mark.parametrize(
    "field", ["num_iters", "num_ants", "max_retries", "num_workers"]
)
@pytest.mark.parametrize("value", [0, -1])
def test_aco_rejects_nonpositive_counts_without_mutating(field, value):
    params = solvers.AcoParams()
    previous = getattr(params, field)
    with pytest.raises(ValueError, match=field):
        setattr(params, field, value)
    assert getattr(params, field) == previous


@pytest.mark.parametrize(
    "field,value",
    [
        (field, value)
        for field in ("alpha", "beta")
        for value in (-1.0, float("nan"), float("inf"))
    ]
    + [("rho", value) for value in (-0.1, 1.1, float("nan"), float("inf"))]
    + [("tau_min", value) for value in (0.0, -1.0, 1.0, float("nan"), float("inf"))]
    + [("tau_max", value) for value in (0.0, 0.01, float("nan"), float("inf"))],
)
def test_aco_rejects_invalid_real_parameters_without_mutating(field, value):
    params = solvers.AcoParams()
    previous = getattr(params, field)
    with pytest.raises(ValueError, match=field):
        setattr(params, field, value)
    assert getattr(params, field) == previous


@pytest.mark.parametrize(
    "bounds",
    [(0.0, 1.0), (1.0, 1.0), (2.0, 1.0), (0.1, float("inf")), (float("nan"), 1.0)],
)
def test_rejected_pheromone_bounds_preserve_both_previous_values(bounds):
    params = solvers.AcoParams()
    params.set_tau_bounds(2.0, 3.0)
    with pytest.raises(ValueError, match="tau_"):
        params.set_tau_bounds(*bounds)
    assert (params.tau_min, params.tau_max) == (2.0, 3.0)


@pytest.mark.parametrize("value", [-1.0, 0.0, 1.0, float("nan"), float("inf")])
def test_invalid_decay_base_preserves_previous_value(value):
    params = solvers.EvalParams()
    with pytest.raises(ValueError, match="penalty_decay_base"):
        params.penalty_decay_base = value
    assert params.penalty_decay_base == 2.0


@pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), float("inf")])
def test_search_budget_rejects_invalid_time_limit_without_mutating(value):
    with pytest.raises(ValueError, match="time_limit"):
        solvers.SearchBudget(value)

    budget = solvers.SearchBudget(2.5)
    with pytest.raises(ValueError, match="time_limit"):
        budget.time_limit = value
    assert budget.time_limit == 2.5


@pytest.mark.parametrize("field", ["candidate_list_size", "max_retries"])
@pytest.mark.parametrize("value", [0, -1])
def test_construction_rejects_nonpositive_counts_without_mutating(field, value):
    params = solvers.ConstructionParams()
    previous = getattr(params, field)
    with pytest.raises(ValueError, match=field):
        setattr(params, field, value)
    assert getattr(params, field) == previous


@pytest.mark.parametrize(
    "field,value",
    [("prob_1_move", value) for value in (-0.1, 1.1, float("nan"), float("inf"))]
    + [("prob_kempe", value) for value in (-0.1, 0.6, 1.1, float("nan"), float("inf"))]
    + [("max_improvements", -1), ("patience", -1)],
)
def test_local_search_rejects_invalid_parameters_without_mutating(field, value):
    params = solvers.LsParams()
    previous = getattr(params, field)
    with pytest.raises(ValueError, match=field):
        setattr(params, field, value)
    assert getattr(params, field) == previous


def test_local_search_set_move_probs_rejects_sum_above_one_without_mutating():
    params = solvers.LsParams()
    params.set_move_probs(0.25, 0.5)
    with pytest.raises(ValueError, match="sum to <= 1.0"):
        params.set_move_probs(0.6, 0.5)
    assert (params.prob_1_move, params.prob_kempe) == (0.25, 0.5)


@pytest.mark.parametrize(
    "field,value",
    [("num_iters", -1)]
    + [
        ("min_tenure", -1),
        ("min_tenure", 16),
        ("max_tenure", 6),
        ("candidate_list_size", -1),
    ]
    + [("prob_1_move", value) for value in (-0.1, 0.9, 1.1, float("nan"), float("inf"))]
    + [("prob_kempe", value) for value in (-0.1, 0.4, 1.1, float("nan"), float("inf"))],
)
def test_tabu_params_rejects_invalid_values_without_mutating(field, value):
    params = solvers.TabuParams()
    previous = getattr(params, field)
    with pytest.raises(ValueError, match=field):
        setattr(params, field, value)
    assert getattr(params, field) == previous


@pytest.mark.parametrize("bounds", [(-1, 5), (6, 5)])
def test_tabu_set_tenure_bounds_rejects_invalid_ranges_without_mutating(bounds):
    params = solvers.TabuParams()
    params.set_tenure_bounds(4, 9)
    with pytest.raises(ValueError, match="tenure"):
        params.set_tenure_bounds(*bounds)
    assert (params.min_tenure, params.max_tenure) == (4, 9)


def test_tabu_set_move_probs_rejects_sum_above_one_without_mutating():
    params = solvers.TabuParams()
    params.set_move_probs(0.3, 0.5)
    with pytest.raises(ValueError, match="sum to <= 1.0"):
        params.set_move_probs(0.6, 0.5)
    assert (params.prob_1_move, params.prob_kempe) == (0.3, 0.5)


@pytest.mark.parametrize(
    "field,value",
    [("num_iters", -1)]
    + [
        ("initial_temp", value)
        for value in (0.0, -1.0, 1e-4, float("nan"), float("inf"))
    ]
    + [
        ("cooling_rate", value)
        for value in (0.0, -0.1, 1.0, 1.1, float("nan"), float("inf"))
    ]
    + [("min_temp", value) for value in (0.0, -1.0, 200.0, float("nan"), float("inf"))]
    + [("prob_1_move", value) for value in (-0.1, 0.9, 1.1, float("nan"), float("inf"))]
    + [("prob_kempe", value) for value in (-0.1, 0.4, 1.1, float("nan"), float("inf"))],
)
def test_sa_params_rejects_invalid_values_without_mutating(field, value):
    params = solvers.SaParams()
    previous = getattr(params, field)
    with pytest.raises(ValueError, match=field):
        setattr(params, field, value)
    assert getattr(params, field) == previous


@pytest.mark.parametrize(
    "bounds",
    [
        (0.0, 10.0),
        (-1.0, 10.0),
        (10.0, 5.0),
        (float("nan"), 10.0),
        (1.0, float("inf")),
    ],
)
def test_sa_set_temp_bounds_rejects_invalid_ranges_without_mutating(bounds):
    params = solvers.SaParams()
    params.set_temp_bounds(0.5, 50.0)
    with pytest.raises(ValueError, match="temp"):
        params.set_temp_bounds(*bounds)
    assert (params.min_temp, params.initial_temp) == (0.5, 50.0)


def test_sa_set_move_probs_rejects_sum_above_one_without_mutating():
    params = solvers.SaParams()
    params.set_move_probs(0.3, 0.5)
    with pytest.raises(ValueError, match="sum to <= 1.0"):
        params.set_move_probs(0.6, 0.5)
    assert (params.prob_1_move, params.prob_kempe) == (0.3, 0.5)


@pytest.mark.parametrize(
    "field,value",
    [("num_iters", -1), ("history_length", 0), ("history_length", -5)]
    + [("prob_1_move", value) for value in (-0.1, 0.9, 1.1, float("nan"), float("inf"))]
    + [("prob_kempe", value) for value in (-0.1, 0.4, 1.1, float("nan"), float("inf"))],
)
def test_lahc_params_rejects_invalid_values_without_mutating(field, value):
    params = solvers.LahcParams()
    previous = getattr(params, field)
    with pytest.raises(ValueError, match=field):
        setattr(params, field, value)
    assert getattr(params, field) == previous


def test_lahc_set_move_probs_rejects_sum_above_one_without_mutating():
    params = solvers.LahcParams()
    params.set_move_probs(0.3, 0.5)
    with pytest.raises(ValueError, match="sum to <= 1.0"):
        params.set_move_probs(0.6, 0.5)
    assert (params.prob_1_move, params.prob_kempe) == (0.3, 0.5)


@pytest.mark.parametrize(
    "field,value",
    [("num_iters", -1)]
    + [
        ("initial_level_factor", value)
        for value in (0.99, 0.0, -1.0, float("nan"), float("inf"))
    ]
    + [
        ("flexibility", value)
        for value in (-0.1, 1.1, float("nan"), float("inf"))
    ]
    + [("prob_1_move", value) for value in (-0.1, 0.9, 1.1, float("nan"), float("inf"))]
    + [("prob_kempe", value) for value in (-0.1, 0.4, 1.1, float("nan"), float("inf"))],
)
def test_gd_params_rejects_invalid_values_without_mutating(field, value):
    params = solvers.GdParams()
    previous = getattr(params, field)
    with pytest.raises(ValueError, match=field):
        setattr(params, field, value)
    assert getattr(params, field) == previous


def test_gd_set_move_probs_rejects_sum_above_one_without_mutating():
    params = solvers.GdParams()
    params.set_move_probs(0.3, 0.5)
    with pytest.raises(ValueError, match="sum to <= 1.0"):
        params.set_move_probs(0.6, 0.5)
    assert (params.prob_1_move, params.prob_kempe) == (0.3, 0.5)


@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(lambda: solvers.TabuParams(num_iters=-1), id="tabu"),
        pytest.param(lambda: solvers.SaParams(cooling_rate=1.0), id="sa"),
        pytest.param(lambda: solvers.LahcParams(history_length=0), id="lahc"),
        pytest.param(lambda: solvers.GdParams(flexibility=1.1), id="great-deluge"),
    ],
)
def test_metaheuristic_param_kwargs_constructors_reject_invalid_values(factory):
    with pytest.raises(ValueError):
        factory()


def test_unbounded_slot_solvers_require_time_limit_or_callback():
    exam = make_exam(0, 3, ["R0"], [0])
    problem = solvers.ProblemData([exam], [solvers.Room("R0", 10)])
    eval_params = solvers.EvalParams()

    with pytest.raises(ValueError, match="time_limit or a cancellation callback"):
        solvers.construct_slots(
            problem, solvers.ConstructionParams(max_retries=None), eval_params
        )

    with pytest.raises(ValueError, match="time_limit or a cancellation callback"):
        solvers.solve_slots_aco(problem, solvers.AcoParams(num_iters=None), eval_params)

    with pytest.raises(ValueError, match="time_limit or a cancellation callback"):
        solvers.improve_slots(
            problem, [0], solvers.LsParams(patience=None), eval_params
        )

    with pytest.raises(ValueError, match="time_limit or a cancellation callback"):
        solvers.improve_slots_tabu(
            problem, [0], solvers.TabuParams(num_iters=None), eval_params
        )

    with pytest.raises(ValueError, match="time_limit or a cancellation callback"):
        solvers.improve_slots_sa(
            problem, [0], solvers.SaParams(num_iters=None), eval_params
        )

    with pytest.raises(ValueError, match="time_limit or a cancellation callback"):
        solvers.improve_slots_lahc(
            problem, [0], solvers.LahcParams(num_iters=None), eval_params
        )

    with pytest.raises(ValueError, match="time_limit or a cancellation callback"):
        solvers.improve_slots_gd(
            problem, [0], solvers.GdParams(num_iters=None), eval_params
        )

    assert solvers.improve_slots(
        problem, [0], solvers.LsParams(max_improvements=0, patience=None), eval_params
    ).schedule == [0]
    assert solvers.improve_slots(
        problem, [0], solvers.LsParams(max_improvements=None, patience=5), eval_params
    ).schedule == [0]
    assert solvers.improve_slots_sa(
        problem, [0], solvers.SaParams(num_iters=0), eval_params
    ).schedule == [0]
    assert solvers.improve_slots_lahc(
        problem, [0], solvers.LahcParams(num_iters=0), eval_params
    ).schedule == [0]
    assert solvers.improve_slots_gd(
        problem, [0], solvers.GdParams(num_iters=0), eval_params
    ).schedule == [0]


@pytest.mark.parametrize(
    "field,value",
    [("slot_time_limit", value) for value in (0, -1, float("nan"), float("inf"))]
    + [("num_workers", 0), ("num_workers", -1)],
)
def test_room_assignment_rejects_invalid_parameters_without_mutating(field, value):
    params = solvers.RoomAssignmentParams()
    previous = getattr(params, field)
    with pytest.raises(ValueError, match=field):
        setattr(params, field, value)
    assert getattr(params, field) == previous


# --- Domain model validation ---


@pytest.mark.parametrize(
    "code,capacity,location,match",
    [
        ("", 10, "campus", "code"),
        ("R", 0, "campus", "capacity"),
        ("R", -5, "campus", "capacity"),
        ("R", 10, "", "location"),
    ],
)
def test_room_rejects_invalid_constructor_arguments(code, capacity, location, match):
    with pytest.raises(ValueError, match=match):
        solvers.Room(code, capacity, location)


@pytest.mark.parametrize(
    "field,value",
    [("code", "R2"), ("capacity", 20), ("location", "other")],
)
def test_room_properties_are_read_only(field, value):
    room = solvers.Room("R", 10, "campus")
    with pytest.raises(AttributeError):
        setattr(room, field, value)


@pytest.mark.parametrize(
    "code,students,feasible_rooms,match",
    [
        ("", ["a"], ["R0"], "Section code"),
        ("S", [], ["R0"], "students"),
        ("S", [""], ["R0"], "students"),
        ("S", ["a", "a"], ["R0"], "students"),
        ("S", ["a"], [], "feasible_rooms"),
        ("S", ["a"], [""], "feasible_rooms"),
        ("S", ["a"], ["R0", "R0"], "feasible_rooms"),
    ],
)
def test_exam_section_rejects_invalid_constructor_arguments(
    code, students, feasible_rooms, match
):
    with pytest.raises(ValueError, match=match):
        solvers.ExamSection(code, students, feasible_rooms)


@pytest.mark.parametrize(
    "field,value",
    [("code", "S2"), ("students", ["b"]), ("feasible_rooms", ["R1"])],
)
def test_exam_section_properties_are_read_only(field, value):
    section = solvers.ExamSection("S1", ["a"], ["R0"])
    with pytest.raises(AttributeError):
        setattr(section, field, value)


@pytest.mark.parametrize(
    "code,credits,feasible_timestamps,match",
    [
        ("", 3, [0], "Exam code"),
        ("E", 0, [0], "credits"),
        ("E", -1, [0], "credits"),
        ("E", 3, [], "feasible_timestamps"),
        ("E", 3, [100, 100], "feasible_timestamps"),
        ("E", 3, [200, 100, 200], "feasible_timestamps"),
    ],
)
def test_exam_rejects_invalid_constructor_arguments(
    code, credits, feasible_timestamps, match
):
    section = solvers.ExamSection("S", ["student"], ["R0"])
    with pytest.raises(ValueError, match=match):
        solvers.Exam(code, credits, [section], feasible_timestamps)


@pytest.mark.parametrize("case", ["empty", "duplicate_codes", "overlapping_students"])
def test_exam_rejects_invalid_sections(case):
    candidates = {
        "empty": [],
        "duplicate_codes": [
            solvers.ExamSection("same", ["a"], ["R0"]),
            solvers.ExamSection("same", ["b", "c"], ["R0"]),
        ],
        "overlapping_students": [
            solvers.ExamSection("A", ["a"], ["R0"]),
            solvers.ExamSection("B", ["a", "b"], ["R0"]),
        ],
    }
    with pytest.raises(ValueError):
        solvers.Exam("E", 3, candidates[case], [0])


@pytest.mark.parametrize(
    "field,value",
    [
        ("code", "E2"),
        ("credits", 4),
        ("sections", [solvers.ExamSection("S2", ["b"], ["R0"])]),
        ("feasible_timestamps", [100]),
    ],
)
def test_exam_properties_are_read_only(field, value):
    exam = solvers.Exam("E1", 3, [solvers.ExamSection("S1", ["a"], ["R0"])], [0])
    with pytest.raises(AttributeError):
        setattr(exam, field, value)


# --- ProblemData validation ---


@pytest.mark.parametrize("argument", ["exams", "rooms"])
def test_problem_rejects_empty_dimensions_without_crashing(argument):
    assert_native_rejects(f"""
        import pytest
        import solvers

        exam = solvers.Exam("E", 3, [solvers.ExamSection("S", ["student"], ["R0"])], [0])
        kwargs = dict(exams=[exam], rooms=[solvers.Room("R0", 10)])
        kwargs[{argument!r}] = []
        with pytest.raises(ValueError, match={f'{argument} must not be empty'!r}):
            solvers.ProblemData(**kwargs)
        """)


def test_problem_rejects_duplicate_exam_codes():
    exams = [
        solvers.Exam("same", 3, [solvers.ExamSection("S0", ["a"], ["R0"])], [0]),
        solvers.Exam("same", 3, [solvers.ExamSection("S1", ["b"], ["R0"])], [0]),
    ]
    with pytest.raises(ValueError, match="duplicate exam code"):
        solvers.ProblemData(exams, [solvers.Room("R0", 10)])


def test_problem_rejects_duplicate_room_codes_without_crashing():
    assert_native_rejects("""
        import pytest
        import solvers

        exam = solvers.Exam("E", 3, [solvers.ExamSection("S", ["student"], ["R0"])], [0])
        rooms = [solvers.Room("R0", 10), solvers.Room("R0", 20)]
        with pytest.raises(ValueError, match="duplicate room code"):
            solvers.ProblemData([exam], rooms)
        """)


def test_problem_rejects_unknown_feasible_room_code_without_crashing():
    assert_native_rejects("""
        import pytest
        import solvers

        exam = solvers.Exam("E", 3, [solvers.ExamSection("S", ["student"], ["MISSING"])], [0])
        with pytest.raises(ValueError, match="unknown feasible room code"):
            solvers.ProblemData([exam], [solvers.Room("R0", 10)])
        """)


# --- Schedule validation ---


@pytest.mark.parametrize("schedule", [[], [0, 0], [-1], [1]])
def test_local_search_rejects_invalid_slots_and_remains_reusable(schedule):
    assert_native_rejects(f"""
        import pytest
        import solvers

        section = solvers.ExamSection("S", ["student"], ["R0"])
        exam = solvers.Exam("E", 3, [section], [0])
        ls_params = solvers.LsParams()
        ls_params.max_improvements = 0
        eval_params = solvers.EvalParams()
        problem = solvers.ProblemData([exam], [solvers.Room("R0", 10)])
        with pytest.raises(ValueError):
            solvers.improve_slots(problem, {schedule!r}, ls_params, eval_params)
        assert solvers.improve_slots(problem, [0], ls_params, eval_params).schedule == [0]
        """)


def test_local_search_rejects_ineligible_slots_and_student_conflicts():
    assert_native_rejects("""
        import pytest
        import solvers

        exams = [
            solvers.Exam("E0", 3, [solvers.ExamSection("S0", ["shared"], ["R0"])], [0]),
            solvers.Exam("E1", 3, [solvers.ExamSection("S1", ["shared"], ["R0"])], [0, 28800]),
        ]
        ls_params = solvers.LsParams()
        ls_params.max_improvements = 0
        eval_params = solvers.EvalParams()
        problem = solvers.ProblemData(exams, [solvers.Room("R0", 10), solvers.Room("R1", 10)])
        for schedule in ([1, 0], [0, 0]):
            with pytest.raises(ValueError):
                solvers.improve_slots(problem, schedule, ls_params, eval_params)
        assert solvers.improve_slots(problem, [0, 1], ls_params, eval_params).schedule == [0, 1]
        """)


def test_validate_schedule_rejects_stage1_capacity_violations():
    # Exceeds global seat capacity (12 > 10).
    p_seats = solvers.ProblemData(
        [
            make_exam(0, 6, ["R0", "R1"], TIMESTAMPS),
            make_exam(1, 6, ["R0", "R1"], TIMESTAMPS),
        ],
        [solvers.Room("R0", 5), solvers.Room("R1", 5)],
    )
    with pytest.raises(ValueError, match="total room capacity"):
        solvers.validate_schedule(p_seats, [0, 0])

    # Exceeds global room count (3 sections need >= 3 rooms > 2 rooms).
    p_rooms = solvers.ProblemData(
        [
            make_exam(0, 1, ["R0", "R1"], TIMESTAMPS),
            make_exam(1, 1, ["R0", "R1"], TIMESTAMPS),
            make_exam(2, 1, ["R0", "R1"], TIMESTAMPS),
        ],
        [solvers.Room("R0", 10), solvers.Room("R1", 10)],
    )
    with pytest.raises(ValueError, match="more rooms than available"):
        solvers.validate_schedule(p_rooms, [0, 0, 0])

    # Exceeds restricted pool seat capacity (pool {R0} has 10 seats < 6 + 6).
    p_pool_seats = solvers.ProblemData(
        [make_exam(0, 6, ["R0"], TIMESTAMPS), make_exam(1, 6, ["R0"], TIMESTAMPS)],
        [solvers.Room("R0", 10), solvers.Room("R1", 50)],
    )
    with pytest.raises(ValueError, match="room pool .* capacity"):
        solvers.validate_schedule(p_pool_seats, [0, 0])

    # Exceeds restricted pool room count (pool {R0} has 1 room < 2 sections).
    p_pool_rooms = solvers.ProblemData(
        [make_exam(0, 2, ["R0"], TIMESTAMPS), make_exam(1, 2, ["R0"], TIMESTAMPS)],
        [solvers.Room("R0", 10), solvers.Room("R1", 50)],
    )
    with pytest.raises(ValueError, match="room pool .* room count"):
        solvers.validate_schedule(p_pool_rooms, [0, 0])


@pytest.mark.parametrize("schedule", [[], [0, 1], [-1], [2]])
def test_assign_rooms_rejects_incomplete_or_out_of_range_schedule(schedule):
    with pytest.raises(ValueError):
        assign_rooms_for([make_exam(0, 5, ["R0"])], [10], schedule)


def test_assign_rooms_rejects_an_ineligible_slot():
    exams = [
        make_exam(0, 5, ["R0"], [TIMESTAMPS[0]]),
        make_exam(1, 5, ["R0"], [TIMESTAMPS[1]]),
    ]
    with pytest.raises(ValueError, match="infeasible slot"):
        assign_rooms_for(exams, [10], [1, 1])


def test_assign_rooms_rejects_student_conflicts():
    exams = [
        solvers.Exam(
            f"E{i}", 3, [solvers.ExamSection(f"S{i}", ["shared"], ["R0"])], TIMESTAMPS
        )
        for i in range(2)
    ]
    with pytest.raises(ValueError, match="conflict"):
        assign_rooms_for(exams, [10, 10], [0, 0])


def test_evaluate_schedule_rejects_invalid_schedules():
    exams = [
        solvers.Exam(
            "E0", 3, [solvers.ExamSection("S0", ["shared"], ["R0"])], [0, 86400]
        ),
        solvers.Exam("E1", 3, [solvers.ExamSection("S1", ["shared"], ["R0"])], [0]),
    ]
    problem = solvers.ProblemData(exams, [solvers.Room("R0", 10)])

    with pytest.raises(ValueError, match="Schedule length"):
        solvers.evaluate_schedule(problem, [0])
    with pytest.raises(ValueError, match="infeasible slot"):
        solvers.evaluate_schedule(problem, [0, 1])
    with pytest.raises(ValueError, match="conflict"):
        solvers.evaluate_schedule(problem, [0, 0])

    capacity_problem = solvers.ProblemData(
        [
            make_exam(0, 6, ["R0"], TIMESTAMPS),
            make_exam(1, 6, ["R0"], TIMESTAMPS),
        ],
        [solvers.Room("R0", 10)],
    )
    with pytest.raises(ValueError, match="total room capacity"):
        solvers.evaluate_schedule(capacity_problem, [0, 0])


@pytest.mark.parametrize(
    "factory",
    [
        lambda: solvers.EvalParams(penalty_decay_base=1.0),
        lambda: solvers.ConstructionParams(candidate_list_size=0),
        lambda: solvers.ConstructionParams(max_retries=0),
        lambda: solvers.AcoParams(num_iters=0),
        lambda: solvers.AcoParams(tau_min=2.0, tau_max=1.0),
        lambda: solvers.LsParams(prob_1_move=0.7, prob_kempe=0.5),
        lambda: solvers.LsParams(patience=-1),
        lambda: solvers.RoomAssignmentParams(slot_time_limit=0.0),
        lambda: solvers.RoomAssignmentParams(num_workers=0),
    ],
)
def test_param_kwargs_constructors_reject_invalid_values(factory):
    with pytest.raises(ValueError):
        factory()


@pytest.mark.parametrize(
    "factory,field,value",
    [
        (solvers.AcoParams, "global_best_prob", value)
        for value in (-0.1, 1.1, float("nan"), float("inf"))
    ]
    + [
        (solvers.AcoParams, "stagnation_limit", 0),
        (solvers.AcoParams, "stagnation_limit", -5),
        (solvers.AcoParams, "local_search_steps", -1),
        (solvers.TabuParams, "diversification_patience", 0),
        (solvers.TabuParams, "diversification_patience", -3),
    ]
    + [
        (solvers.SaParams, "initial_acceptance_prob", value)
        for value in (0.0, -0.1, 1.0, 1.1, float("nan"), float("inf"))
    ]
    + [
        (solvers.SaParams, "reheat_patience", 0),
        (solvers.SaParams, "reheat_patience", -1),
    ]
    + [
        (solvers.SaParams, "reheat_factor", value)
        for value in (0.0, -0.1, 1.1, float("nan"), float("inf"))
    ]
    + [
        (solvers.LahcParams, "restart_patience", 0),
        (solvers.LahcParams, "restart_patience", -2),
    ]
    + [
        (solvers.GdParams, "final_level_factor", value)
        for value in (-0.1, 1.1, float("nan"), float("inf"))
    ]
    + [
        (solvers.GdParams, "decay_exponent", value)
        for value in (0.0, -1.0, float("nan"), float("inf"))
    ]
    + [
        (solvers.GdParams, "reheat_patience", 0),
        (solvers.GdParams, "reheat_patience", -1),
    ],
)
def test_extended_metaheuristic_params_reject_invalid_values_without_mutating(
    factory, field, value
):
    params = factory()
    previous = getattr(params, field)
    with pytest.raises(ValueError, match=field):
        setattr(params, field, value)
    assert getattr(params, field) == previous


@pytest.mark.parametrize(
    "factory",
    [
        solvers.LsParams,
        solvers.TabuParams,
        solvers.SaParams,
        solvers.LahcParams,
        solvers.GdParams,
    ],
)
@pytest.mark.parametrize("value", [-0.1, 1.1, float("nan"), float("inf")])
def test_trajectory_params_reject_invalid_guided_prob_without_mutating(factory, value):
    params = factory()
    params.guided_prob = 0.4
    with pytest.raises(ValueError, match="guided_prob"):
        params.guided_prob = value
    assert params.guided_prob == 0.4
