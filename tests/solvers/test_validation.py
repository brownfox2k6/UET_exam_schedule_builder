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


@pytest.mark.parametrize("field", ["num_iterations", "num_ants", "max_retries", "num_workers"])
@pytest.mark.parametrize("value", [0, -1])
def test_aco_rejects_nonpositive_counts_without_mutating(field, value):
    params = solvers.AntColonyOptimization()
    previous = getattr(params, field)
    with pytest.raises(ValueError, match=field):
        setattr(params, field, value)
    assert getattr(params, field) == previous


@pytest.mark.parametrize(
    ("field", "value"),
    [
        (field, value)
        for field in ("alpha", "beta")
        for value in (-1.0, 10.1, 1e308, float("nan"), float("inf"))
    ]
    + [("rho", value) for value in (-0.1, 1.1, float("nan"), float("inf"))]
    + [("tau_min", value) for value in (0.0, -1.0, 1.0, float("nan"), float("inf"))]
    + [("tau_max", value) for value in (0.0, 0.01, float("nan"), float("inf"))]
    + [("heuristic_smoothing", value) for value in (0.0, -0.1, float("nan"), float("inf"))],
)
def test_aco_rejects_invalid_real_parameters_without_mutating(field, value):
    params = solvers.AntColonyOptimization()
    previous = getattr(params, field)
    with pytest.raises(ValueError, match=field):
        setattr(params, field, value)
    assert getattr(params, field) == previous


@pytest.mark.parametrize(
    "bounds",
    [(0.0, 1.0), (1.0, 1.0), (2.0, 1.0), (0.1, float("inf")), (float("nan"), 1.0)],
)
def test_rejected_pheromone_bounds_preserve_both_previous_values(bounds):
    params = solvers.AntColonyOptimization()
    params.set_tau_bounds(2.0, 3.0)
    with pytest.raises(ValueError, match="tau_"):
        params.set_tau_bounds(*bounds)
    assert (params.tau_min, params.tau_max) == (2.0, 3.0)


@pytest.mark.parametrize("value", [-1.0, 0.0, 1.0, float("nan"), float("inf")])
def test_invalid_decay_base_preserves_previous_value(value):
    params = solvers.EvaluationParams()
    with pytest.raises(ValueError, match="penalty_decay_base"):
        params.penalty_decay_base = value
    assert params.penalty_decay_base == 2.0


@pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_max_penalty_days_preserves_previous_value(value):
    with pytest.raises(ValueError, match="max_penalty_days"):
        solvers.EvaluationParams(max_penalty_days=value)

    params = solvers.EvaluationParams(max_penalty_days=5.0)
    with pytest.raises(ValueError, match="max_penalty_days"):
        params.max_penalty_days = value
    assert params.max_penalty_days == 5.0

    params.max_penalty_days = None
    assert params.max_penalty_days is None


@pytest.mark.parametrize("value", [-1.0, float("nan"), float("inf")])
def test_invalid_high_load_penalty_weight_preserves_previous_value(value):
    with pytest.raises(ValueError, match="high_load_penalty_weight"):
        solvers.EvaluationParams(high_load_penalty_weight=value)

    params = solvers.EvaluationParams(high_load_penalty_weight=100.0)
    with pytest.raises(ValueError, match="high_load_penalty_weight"):
        params.high_load_penalty_weight = value
    assert params.high_load_penalty_weight == 100.0

    params.high_load_penalty_weight = 0.0
    assert params.high_load_penalty_weight == 0.0


@pytest.mark.parametrize("value", [-0.1, 1.0, 1.5, float("nan"), float("inf")])
def test_invalid_high_load_threshold_preserves_previous_value(value):
    with pytest.raises(ValueError, match="high_load_threshold"):
        solvers.EvaluationParams(high_load_threshold=value)

    params = solvers.EvaluationParams(high_load_threshold=0.75)
    with pytest.raises(ValueError, match="high_load_threshold"):
        params.high_load_threshold = value
    assert params.high_load_threshold == 0.75

    params.high_load_threshold = 0.0
    assert params.high_load_threshold == 0.0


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
    params = solvers.DsaturConstruction()
    previous = getattr(params, field)
    with pytest.raises(ValueError, match=field):
        setattr(params, field, value)
    assert getattr(params, field) == previous


@pytest.mark.parametrize(
    ("field", "value"),
    [("weight_1_move", value) for value in (-0.1, float("nan"), float("inf"))]
    + [("weight_kempe", value) for value in (-0.1, float("nan"), float("inf"))]
    + [("weight_2_swap", value) for value in (-0.1, float("nan"), float("inf"))]
    + [("max_improvements", -1), ("patience", -1)],
)
def test_local_search_rejects_invalid_parameters_without_mutating(field, value):
    params = solvers.LocalSearch()
    previous = getattr(params, field)
    with pytest.raises(ValueError, match=field):
        setattr(params, field, value)
    assert getattr(params, field) == previous


@pytest.mark.parametrize(
    ("field", "value"),
    [("num_iterations", -1)]
    + [
        ("min_tenure", -1),
        ("min_tenure", 16),
        ("max_tenure", 6),
        ("candidate_list_size", 0),
        ("candidate_list_size", -1),
    ]
    + [("weight_1_move", value) for value in (-0.1, float("nan"), float("inf"))]
    + [("weight_kempe", value) for value in (-0.1, float("nan"), float("inf"))]
    + [("weight_2_swap", value) for value in (-0.1, float("nan"), float("inf"))],
)
def test_tabu_params_rejects_invalid_values_without_mutating(field, value):
    params = solvers.TabuSearch()
    previous = getattr(params, field)
    with pytest.raises(ValueError, match=field):
        setattr(params, field, value)
    assert getattr(params, field) == previous


@pytest.mark.parametrize("bounds", [(-1, 5), (6, 5)])
def test_tabu_set_tenure_bounds_rejects_invalid_ranges_without_mutating(bounds):
    params = solvers.TabuSearch()
    params.set_tenure_bounds(4, 9)
    with pytest.raises(ValueError, match="tenure"):
        params.set_tenure_bounds(*bounds)
    assert (params.min_tenure, params.max_tenure) == (4, 9)


@pytest.mark.parametrize(
    ("field", "value"),
    [("num_iterations", -1)]
    + [("initial_temperature", value) for value in (0.0, -1.0, 1e-4, float("nan"), float("inf"))]
    + [("cooling_rate", value) for value in (0.0, -0.1, 1.0, 1.1, float("nan"), float("inf"))]
    + [("min_temperature", value) for value in (0.0, -1.0, 200.0, float("nan"), float("inf"))]
    + [("weight_1_move", value) for value in (-0.1, float("nan"), float("inf"))]
    + [("weight_kempe", value) for value in (-0.1, float("nan"), float("inf"))]
    + [("weight_2_swap", value) for value in (-0.1, float("nan"), float("inf"))],
)
def test_sa_params_rejects_invalid_values_without_mutating(field, value):
    params = solvers.SimulatedAnnealing()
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
    params = solvers.SimulatedAnnealing()
    params.set_temperature_bounds(0.5, 50.0)
    with pytest.raises(ValueError, match="temp"):
        params.set_temperature_bounds(*bounds)
    assert (params.min_temperature, params.initial_temperature) == (0.5, 50.0)


@pytest.mark.parametrize(
    ("field", "value"),
    [("num_iterations", -1), ("history_length", 0), ("history_length", -5)]
    + [("weight_1_move", value) for value in (-0.1, float("nan"), float("inf"))]
    + [("weight_kempe", value) for value in (-0.1, float("nan"), float("inf"))]
    + [("weight_2_swap", value) for value in (-0.1, float("nan"), float("inf"))],
)
def test_lahc_params_rejects_invalid_values_without_mutating(field, value):
    params = solvers.LateAcceptance()
    previous = getattr(params, field)
    with pytest.raises(ValueError, match=field):
        setattr(params, field, value)
    assert getattr(params, field) == previous


@pytest.mark.parametrize(
    ("field", "value"),
    [("num_iterations", -1)]
    + [("initial_level_factor", value) for value in (0.99, 0.0, -1.0, float("nan"), float("inf"))]
    + [("weight_1_move", value) for value in (-0.1, float("nan"), float("inf"))]
    + [("weight_kempe", value) for value in (-0.1, float("nan"), float("inf"))]
    + [("weight_2_swap", value) for value in (-0.1, float("nan"), float("inf"))],
)
def test_gd_params_rejects_invalid_values_without_mutating(field, value):
    params = solvers.GreatDeluge()
    previous = getattr(params, field)
    with pytest.raises(ValueError, match=field):
        setattr(params, field, value)
    assert getattr(params, field) == previous


@pytest.mark.parametrize(
    "params_class",
    [
        solvers.LocalSearch,
        solvers.TabuSearch,
        solvers.SimulatedAnnealing,
        solvers.LateAcceptance,
        solvers.GreatDeluge,
    ],
)
def test_trajectory_set_move_weights_rejects_invalid_weights_without_mutating(params_class):
    params = params_class()
    params.set_move_weights(3.0, 5.0, 2.0)
    for bad_weights, pattern in [
        ((0.0, 0.0, 0.0), "finite positive sum"),
        ((-0.1, 0.5, 0.5), "finite and non-negative"),
        ((float("nan"), 0.5, 0.5), "finite and non-negative"),
        ((1e308, 1e308, 0.0), "finite positive sum"),
    ]:
        with pytest.raises(ValueError, match=pattern):
            params.set_move_weights(*bad_weights)
    assert (params.weight_1_move, params.weight_2_swap, params.weight_kempe) == (0.3, 0.5, 0.2)

    # Zeroing out the sole remaining positive weight must fail without mutating.
    params.set_move_weights(1.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="finite positive sum"):
        params.weight_1_move = 0.0
    assert (params.weight_1_move, params.weight_2_swap, params.weight_kempe) == (1.0, 0.0, 0.0)


@pytest.mark.parametrize(
    ("factory", "match"),
    [
        pytest.param(lambda: solvers.TabuSearch(num_iterations=-1), "num_iterations", id="tabu"),
        pytest.param(
            lambda: solvers.TabuSearch(candidate_list_size=0),
            "candidate_list_size",
            id="tabu-candidate-zero",
        ),
        pytest.param(lambda: solvers.SimulatedAnnealing(cooling_rate=1.0), "cooling_rate", id="sa"),
        pytest.param(lambda: solvers.LateAcceptance(history_length=0), "history_length", id="lahc"),
        pytest.param(
            lambda: solvers.GreatDeluge(initial_level_factor=0.5),
            "initial_level_factor",
            id="great-deluge",
        ),
    ],
)
def test_metaheuristic_param_kwargs_constructors_reject_invalid_values(factory, match):
    with pytest.raises(ValueError, match=match):
        factory()


def test_unbounded_slot_solvers_require_time_limit_or_callback():
    exam = make_exam(0, 3, ["R0"], [0])
    problem = solvers.ProblemData([exam], [solvers.Room("R0", 10)])
    evaluation_params = solvers.EvaluationParams()

    with pytest.raises(ValueError, match="time_limit or a cancellation callback"):
        solvers.construct_slots(
            problem, solvers.DsaturConstruction(max_retries=None), evaluation_params
        )

    with pytest.raises(ValueError, match="time_limit or a cancellation callback"):
        solvers.construct_slots(
            problem, solvers.AntColonyOptimization(num_iterations=None), evaluation_params
        )

    with pytest.raises(ValueError, match="time_limit or a cancellation callback"):
        solvers.improve_slots(problem, [0], solvers.LocalSearch(patience=None), evaluation_params)

    with pytest.raises(ValueError, match="time_limit or a cancellation callback"):
        solvers.improve_slots(
            problem, [0], solvers.TabuSearch(num_iterations=None), evaluation_params
        )

    with pytest.raises(ValueError, match="time_limit or a cancellation callback"):
        solvers.improve_slots(
            problem, [0], solvers.SimulatedAnnealing(num_iterations=None), evaluation_params
        )

    with pytest.raises(ValueError, match="time_limit or a cancellation callback"):
        solvers.improve_slots(
            problem, [0], solvers.LateAcceptance(num_iterations=None), evaluation_params
        )

    with pytest.raises(ValueError, match="time_limit or a cancellation callback"):
        solvers.improve_slots(
            problem, [0], solvers.GreatDeluge(num_iterations=None), evaluation_params
        )

    assert solvers.improve_slots(
        problem,
        [0],
        solvers.LocalSearch(max_improvements=0, patience=None),
        evaluation_params,
    ).schedule == [0]
    assert solvers.improve_slots(
        problem,
        [0],
        solvers.LocalSearch(max_improvements=None, patience=5),
        evaluation_params,
    ).schedule == [0]
    assert solvers.improve_slots(
        problem, [0], solvers.SimulatedAnnealing(num_iterations=0), evaluation_params
    ).schedule == [0]
    assert solvers.improve_slots(
        problem, [0], solvers.LateAcceptance(num_iterations=0), evaluation_params
    ).schedule == [0]
    assert solvers.improve_slots(
        problem, [0], solvers.GreatDeluge(num_iterations=0), evaluation_params
    ).schedule == [0]


@pytest.mark.parametrize(
    ("field", "value"),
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
    ("code", "capacity", "campus", "match"),
    [
        ("", 10, "campus", "code"),
        ("R", 0, "campus", "capacity"),
        ("R", -5, "campus", "capacity"),
        ("R", 10, "", "campus"),
    ],
)
def test_room_rejects_invalid_constructor_arguments(code, capacity, campus, match):
    with pytest.raises(ValueError, match=match):
        solvers.Room(code, capacity, campus)


@pytest.mark.parametrize(
    ("field", "value"),
    [("code", "R2"), ("capacity", 20), ("campus", "other")],
)
def test_room_properties_are_read_only(field, value):
    room = solvers.Room("R", 10, "campus")
    with pytest.raises(AttributeError):
        setattr(room, field, value)


@pytest.mark.parametrize(
    ("code", "students", "eligible_rooms", "match"),
    [
        ("", ["a"], ["R0"], "Section code"),
        ("S", [], ["R0"], "students"),
        ("S", [""], ["R0"], "students"),
        ("S", ["a", "a"], ["R0"], "students"),
        ("S", ["a"], [], "eligible_rooms"),
        ("S", ["a"], [""], "eligible_rooms"),
        ("S", ["a"], ["R0", "R0"], "eligible_rooms"),
    ],
)
def test_exam_section_rejects_invalid_constructor_arguments(code, students, eligible_rooms, match):
    with pytest.raises(ValueError, match=match):
        solvers.ExamSection(code, students, eligible_rooms)


@pytest.mark.parametrize(
    ("field", "value"),
    [("code", "S2"), ("students", ["b"]), ("eligible_rooms", ["R1"])],
)
def test_exam_section_properties_are_read_only(field, value):
    section = solvers.ExamSection("S1", ["a"], ["R0"])
    with pytest.raises(AttributeError):
        setattr(section, field, value)


@pytest.mark.parametrize(
    ("code", "credits", "eligible_timestamps", "match"),
    [
        ("", 3, [0], "Exam code"),
        ("E", 0, [0], "credits"),
        ("E", -1, [0], "credits"),
        ("E", 3, [], "eligible_timestamps"),
        ("E", 3, [100, 100], "eligible_timestamps"),
        ("E", 3, [200, 100, 200], "eligible_timestamps"),
    ],
)
def test_exam_rejects_invalid_constructor_arguments(code, credits, eligible_timestamps, match):
    section = solvers.ExamSection("S", ["student"], ["R0"])
    with pytest.raises(ValueError, match=match):
        solvers.Exam(code, credits, [section], eligible_timestamps)


@pytest.mark.parametrize(
    ("case", "match"),
    [
        ("empty", "sections must not be empty"),
        ("duplicate_codes", "duplicate section code"),
        ("overlapping_students", "belongs to both sections"),
    ],
)
def test_exam_rejects_invalid_sections(case, match):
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
    with pytest.raises(ValueError, match=match):
        solvers.Exam("E", 3, candidates[case], [0])


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("code", "E2"),
        ("credits", 4),
        ("sections", [solvers.ExamSection("S2", ["b"], ["R0"])]),
        ("eligible_timestamps", [100]),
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
        with pytest.raises(ValueError, match={f"{argument} must not be empty"!r}):
            solvers.ProblemData(**kwargs)
        """)


def test_problem_rejects_duplicate_exam_codes():
    exams = [
        solvers.Exam("same", 3, [solvers.ExamSection("S0", ["a"], ["R0"])], [0]),
        solvers.Exam("same", 3, [solvers.ExamSection("S1", ["b"], ["R0"])], [0]),
    ]
    with pytest.raises(ValueError, match="Duplicate exam code"):
        solvers.ProblemData(exams, [solvers.Room("R0", 10)])


def test_problem_rejects_duplicate_room_codes_without_crashing():
    assert_native_rejects("""
        import pytest
        import solvers

        exam = solvers.Exam("E", 3, [solvers.ExamSection("S", ["student"], ["R0"])], [0])
        rooms = [solvers.Room("R0", 10), solvers.Room("R0", 20)]
        with pytest.raises(ValueError, match="Duplicate room code"):
            solvers.ProblemData([exam], rooms)
        """)


def test_problem_rejects_unknown_feasible_room_code_without_crashing():
    assert_native_rejects("""
        import pytest
        import solvers

        exam = solvers.Exam("E", 3, [solvers.ExamSection("S", ["student"], ["MISSING"])], [0])
        with pytest.raises(ValueError, match="unknown eligible room code"):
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
        ls_params = solvers.LocalSearch()
        ls_params.max_improvements = 0
        evaluation_params = solvers.EvaluationParams()
        problem = solvers.ProblemData([exam], [solvers.Room("R0", 10)])
        with pytest.raises(ValueError):
            solvers.improve_slots(problem, {schedule!r}, ls_params, evaluation_params)
        assert solvers.improve_slots(problem, [0], ls_params, evaluation_params).schedule == [0]
        """)


def test_local_search_rejects_ineligible_slots_and_student_conflicts():
    assert_native_rejects("""
        import pytest
        import solvers

        exams = [
            solvers.Exam("E0", 3, [solvers.ExamSection("S0", ["shared"], ["R0"])], [0]),
            solvers.Exam("E1", 3, [solvers.ExamSection("S1", ["shared"], ["R0"])], [0, 28800]),
        ]
        ls_params = solvers.LocalSearch()
        ls_params.max_improvements = 0
        evaluation_params = solvers.EvaluationParams()
        problem = solvers.ProblemData(exams, [solvers.Room("R0", 10), solvers.Room("R1", 10)])
        for schedule in ([1, 0], [0, 0]):
            with pytest.raises(ValueError):
                solvers.improve_slots(problem, schedule, ls_params, evaluation_params)
        improved = solvers.improve_slots(problem, [0, 1], ls_params, evaluation_params)
        assert improved.schedule == [0, 1]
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

    # Exceeds global room count (3 sections need >= 3 rooms > 2, while min seats 5*3 = 15 <= 25).
    p_rooms = solvers.ProblemData(
        [
            make_exam(0, 1, ["R0", "R1"], TIMESTAMPS),
            make_exam(1, 1, ["R0", "R1"], TIMESTAMPS),
            make_exam(2, 1, ["R0", "R1"], TIMESTAMPS),
        ],
        [solvers.Room("R0", 5), solvers.Room("R1", 20)],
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

    # Exceeds restricted pool room count (pool {R0, R1} has 25 seats >= 15, but 2 rooms < 3).
    p_pool_rooms = solvers.ProblemData(
        [
            make_exam(0, 2, ["R0", "R1"], TIMESTAMPS),
            make_exam(1, 2, ["R0", "R1"], TIMESTAMPS),
            make_exam(2, 2, ["R0", "R1"], TIMESTAMPS),
        ],
        [solvers.Room("R0", 5), solvers.Room("R1", 20), solvers.Room("R2", 50)],
    )
    with pytest.raises(ValueError, match="room pool .* room count"):
        solvers.validate_schedule(p_pool_rooms, [0, 0, 0])


def test_validate_schedule_rejects_nested_superset_room_pool_overload():
    # Pool {R0} is a subset of restricted pool {R0, R1} (R2 exists so {R0, R1} is restricted).
    # Individually 8 <= 10 and 14 <= 20, but combined 22 > 20 in superset pool {R0, R1}.
    problem_seats = solvers.ProblemData(
        [
            make_exam(0, 8, ["R0"], TIMESTAMPS),
            make_exam(1, 14, ["R0", "R1"], TIMESTAMPS),
        ],
        [solvers.Room("R0", 10), solvers.Room("R1", 10), solvers.Room("R2", 50)],
    )
    with pytest.raises(ValueError, match="room pool .* capacity"):
        solvers.validate_schedule(problem_seats, [0, 0])

    # Nested room-count overload: min seats 5*3 = 15 <= 25, but 3 rooms > 2 in {R0, R1}.
    problem_rooms = solvers.ProblemData(
        [
            make_exam(0, 2, ["R0"], TIMESTAMPS),
            make_exam(1, 2, ["R0", "R1"], TIMESTAMPS),
            make_exam(2, 2, ["R0", "R1"], TIMESTAMPS),
        ],
        [solvers.Room("R0", 5), solvers.Room("R1", 20), solvers.Room("R2", 50)],
    )
    with pytest.raises(ValueError, match="room pool .* room count"):
        solvers.validate_schedule(problem_rooms, [0, 0, 0])


def test_validate_schedule_enforces_exact_min_seat_and_room_demands():
    # Single-room discrete seat footprint: rooms [30, 30, 45] (105 seats).
    # Sections (12, 42, 35) have raw students = 89 <= 105, but exact min seats = 30 + 45 + 45 = 120.
    single_room_gap = solvers.ProblemData(
        [
            make_exam(0, 12, ["R0", "R1", "R2"], TIMESTAMPS),
            make_exam(1, 42, ["R0", "R1", "R2"], TIMESTAMPS),
            make_exam(2, 35, ["R0", "R1", "R2"], TIMESTAMPS),
        ],
        [solvers.Room("R0", 30), solvers.Room("R1", 30), solvers.Room("R2", 45)],
    )
    with pytest.raises(ValueError, match="total room capacity"):
        solvers.validate_schedule(single_room_gap, [0, 0, 0])

    # Exact fit (12, 30, 42) has exact min seats = 30 + 30 + 45 = 105 <= 105 and passes Stage 1.
    single_room_fit = solvers.ProblemData(
        [
            make_exam(0, 12, ["R0", "R1", "R2"], TIMESTAMPS),
            make_exam(1, 30, ["R0", "R1", "R2"], TIMESTAMPS),
            make_exam(2, 42, ["R0", "R1", "R2"], TIMESTAMPS),
        ],
        [solvers.Room("R0", 30), solvers.Room("R1", 30), solvers.Room("R2", 45)],
    )
    solvers.validate_schedule(single_room_fit, [0, 0, 0])

    # Multi-room subset-sum footprint: rooms [30, 30, 30, 50] (140 seats, 4 rooms).
    # Sections (52, 31, 31) have raw students = 114 <= 140 and min_rooms = 2 + 1 + 1 = 4 <= 4,
    # but exact min seats = 60 (30+30) + 50 + 50 = 160 > 140.
    multi_room_gap = solvers.ProblemData(
        [
            make_exam(0, 52, ["R0", "R1", "R2", "R3"], TIMESTAMPS),
            make_exam(1, 31, ["R0", "R1", "R2", "R3"], TIMESTAMPS),
            make_exam(2, 31, ["R0", "R1", "R2", "R3"], TIMESTAMPS),
        ],
        [
            solvers.Room("R0", 30),
            solvers.Room("R1", 30),
            solvers.Room("R2", 30),
            solvers.Room("R3", 50),
        ],
    )
    with pytest.raises(ValueError, match="total room capacity"):
        solvers.validate_schedule(multi_room_gap, [0, 0, 0])

    # Exact min_rooms on heterogeneous rooms [50, 10, 10] (70 seats, 3 rooms):
    # 65 students needs all 3 rooms (50 + 10 < 65), so pairing with a 5-student section is rejected,
    # whereas 55 + 5 fits in (50+10) + 10 = 70 seats and 2 + 1 = 3 rooms.
    heterogeneous_rooms = [solvers.Room("R0", 50), solvers.Room("R1", 10), solvers.Room("R2", 10)]
    tight_rooms_infeasible = solvers.ProblemData(
        [
            make_exam(0, 65, ["R0", "R1", "R2"], TIMESTAMPS),
            make_exam(1, 5, ["R0", "R1", "R2"], TIMESTAMPS),
        ],
        heterogeneous_rooms,
    )
    with pytest.raises(ValueError, match="total room capacity"):
        solvers.validate_schedule(tight_rooms_infeasible, [0, 0])

    tight_rooms_feasible = solvers.ProblemData(
        [
            make_exam(0, 55, ["R0", "R1", "R2"], TIMESTAMPS),
            make_exam(1, 5, ["R0", "R1", "R2"], TIMESTAMPS),
        ],
        heterogeneous_rooms,
    )
    solvers.validate_schedule(tight_rooms_feasible, [0, 0])


@pytest.mark.parametrize(
    ("schedule", "match"),
    [
        ([], "Schedule length"),
        ([0, 1], "Schedule length"),
        ([-1], "out-of-range slot"),
        ([2], "out-of-range slot"),
    ],
)
def test_assign_rooms_rejects_incomplete_or_out_of_range_schedule(schedule, match):
    with pytest.raises(ValueError, match=match):
        assign_rooms_for([make_exam(0, 5, ["R0"])], [10], schedule)


def test_assign_rooms_rejects_an_ineligible_slot():
    exams = [
        make_exam(0, 5, ["R0"], [TIMESTAMPS[0]]),
        make_exam(1, 5, ["R0"], [TIMESTAMPS[1]]),
    ]
    with pytest.raises(ValueError, match="ineligible slot"):
        assign_rooms_for(exams, [10], [1, 1])


def test_assign_rooms_rejects_student_conflicts():
    exams = [
        solvers.Exam(f"E{i}", 3, [solvers.ExamSection(f"S{i}", ["shared"], ["R0"])], TIMESTAMPS)
        for i in range(2)
    ]
    with pytest.raises(ValueError, match="conflict"):
        assign_rooms_for(exams, [10, 10], [0, 0])


def test_evaluate_schedule_rejects_invalid_schedules():
    exams = [
        solvers.Exam("E0", 3, [solvers.ExamSection("S0", ["shared"], ["R0"])], [0, 86400]),
        solvers.Exam("E1", 3, [solvers.ExamSection("S1", ["shared"], ["R0"])], [0]),
    ]
    problem = solvers.ProblemData(exams, [solvers.Room("R0", 10)])

    with pytest.raises(ValueError, match="Schedule length"):
        solvers.evaluate_schedule(problem, [0])
    with pytest.raises(ValueError, match="ineligible slot"):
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
    ("factory", "match"),
    [
        (lambda: solvers.EvaluationParams(penalty_decay_base=1.0), "penalty_decay_base"),
        (lambda: solvers.DsaturConstruction(candidate_list_size=0), "candidate_list_size"),
        (lambda: solvers.DsaturConstruction(max_retries=0), "max_retries"),
        (lambda: solvers.AntColonyOptimization(num_iterations=0), "num_iterations"),
        (lambda: solvers.AntColonyOptimization(tau_min=2.0, tau_max=1.0), "tau_"),
        (lambda: solvers.AntColonyOptimization(heuristic_smoothing=0.0), "heuristic_smoothing"),
        (
            lambda: solvers.LocalSearch(weight_1_move=0.0, weight_kempe=0.0, weight_2_swap=0.0),
            "finite positive sum",
        ),
        (lambda: solvers.LocalSearch(patience=-1), "patience"),
        (lambda: solvers.RoomAssignmentParams(slot_time_limit=0.0), "slot_time_limit"),
        (lambda: solvers.RoomAssignmentParams(num_workers=0), "num_workers"),
    ],
)
def test_param_kwargs_constructors_reject_invalid_values(factory, match):
    with pytest.raises(ValueError, match=match):
        factory()


def test_diagnose_schedule_reports_violations_and_high_load_without_throwing():
    exams = [
        solvers.Exam("E0", 3, [solvers.ExamSection("S0", ["shared", "a"], ["R0"])], [0, 86400]),
        solvers.Exam("E1", 2, [solvers.ExamSection("S1", ["shared", "b"], ["R0"])], [0, 86400]),
        solvers.Exam("E2", 4, [solvers.ExamSection("S2", ["a", "c"], ["R0"])], [86400]),
    ]
    problem = solvers.ProblemData(exams, [solvers.Room("R0", 4)])

    high_load_params = solvers.EvaluationParams(
        penalty_decay_base=2.0,
        high_load_penalty_weight=500.0,
        high_load_threshold=0.5,
    )
    # Slot 0 has E0 (2/4 seats, 1/1 room -> room util 1.0 > 0.5 -> excess 1.0 -> 500.0);
    # Slot 1 has E1+E2 (4/4 seats, 2 min_rooms > 1 room -> pool violation).
    overloaded_schedule = [0, 1, 1]
    overloaded = solvers.diagnose_schedule(problem, overloaded_schedule, high_load_params)
    assert overloaded.is_stage_1_feasible is False
    assert overloaded.weighted_student_conflicts == 0
    assert overloaded.conflicting_exam_pairs == 0
    assert overloaded.pool_violations == 1
    assert overloaded.ineligible_slot_assignments == 0
    assert overloaded.high_load_penalty > 0.0
    assert overloaded.total_penalty == pytest.approx(
        overloaded.proximity_penalty + overloaded.high_load_penalty
    )

    # Conflicting + infeasible-slot schedule stays finite and reports exact counts.
    infeasible_schedule = [0, 0, 0]
    diagnosed = solvers.diagnose_schedule(problem, infeasible_schedule, high_load_params)
    assert diagnosed.is_stage_1_feasible is False
    assert diagnosed.weighted_student_conflicts == 2
    assert diagnosed.conflicting_exam_pairs == 2
    assert diagnosed.ineligible_slot_assignments == 1
    assert diagnosed.pool_violations == 1
    assert diagnosed.proximity_penalty == 0.0
    assert diagnosed.high_load_penalty > 0.0
    assert diagnosed.to_dict()["is_stage_1_feasible"] is False

    # Feasible two-room problem with strictly positive high-load penalty matches evaluate_schedule.
    two_room_problem = solvers.ProblemData(
        [
            solvers.Exam(
                "E0", 3, [solvers.ExamSection("S0", ["shared", "a"], ["R0", "R1"])], [0, 86400]
            ),
            solvers.Exam(
                "E1", 2, [solvers.ExamSection("S1", ["shared", "b"], ["R0", "R1"])], [0, 86400]
            ),
        ],
        [solvers.Room("R0", 4), solvers.Room("R1", 4)],
    )
    low_threshold_params = solvers.EvaluationParams(
        penalty_decay_base=2.0,
        high_load_penalty_weight=500.0,
        high_load_threshold=0.25,
    )
    feasible_diagnostics = solvers.diagnose_schedule(two_room_problem, [0, 1], low_threshold_params)
    expected_total = solvers.evaluate_schedule(two_room_problem, [0, 1], low_threshold_params)
    assert feasible_diagnostics.is_stage_1_feasible is True
    assert feasible_diagnostics.high_load_penalty > 0.0
    assert feasible_diagnostics.total_penalty == pytest.approx(expected_total, rel=1e-12, abs=1e-12)


def test_diagnose_schedule_rejects_structural_input_errors():
    problem = solvers.ProblemData(
        [make_exam(0, 3, ["R0"], [0, 86400])],
        [solvers.Room("R0", 10)],
    )
    with pytest.raises(ValueError, match="Schedule length"):
        solvers.diagnose_schedule(problem, [])
    with pytest.raises(ValueError, match="out-of-range slot"):
        solvers.diagnose_schedule(problem, [-1])
    with pytest.raises(ValueError, match="out-of-range slot"):
        solvers.diagnose_schedule(problem, [2])


def test_stage_1_feasibility_validation_and_diagnostics_agree_across_all_categories():
    # Pool {R0} has 10 seats, 1 room; global pool has 20 seats, 2 rooms.
    # E0 (slot 0 or 1, {R0}, students s0, s1) and E1 (slot 0 or 1, {R0}, students s1, s2) conflict.
    # E2 (slot 0 only, {R0, R1}, 6 students) shares no students with E0/E1.
    rooms = [solvers.Room("R0", 10), solvers.Room("R1", 10)]
    timestamps = [0, 86400]
    exams = [
        solvers.Exam(
            "E0",
            3,
            [solvers.ExamSection("S0", [f"e0_{index}" for index in range(5)] + ["shared"], ["R0"])],
            timestamps,
        ),
        solvers.Exam(
            "E1",
            2,
            [solvers.ExamSection("S1", [f"e1_{index}" for index in range(5)] + ["shared"], ["R0"])],
            timestamps,
        ),
        solvers.Exam(
            "E2",
            4,
            [solvers.ExamSection("S2", [f"e2_{index}" for index in range(6)], ["R0", "R1"])],
            [0],
        ),
    ]
    problem = solvers.ProblemData(exams, rooms)

    # 1. Valid Stage-1 schedule agrees across validate_schedule, evaluate_schedule,
    # and diagnose_schedule.
    valid_schedule = [0, 1, 0]
    solvers.validate_schedule(problem, valid_schedule)
    for evaluation_params in (
        solvers.EvaluationParams(high_load_penalty_weight=0.0),
        solvers.EvaluationParams(high_load_penalty_weight=50.0, high_load_threshold=0.4),
    ):
        evaluated_penalty = solvers.evaluate_schedule(problem, valid_schedule, evaluation_params)
        diagnostics = solvers.diagnose_schedule(problem, valid_schedule, evaluation_params)
        assert diagnostics.is_stage_1_feasible is True
        assert diagnostics.ineligible_slot_assignments == 0
        assert diagnostics.weighted_student_conflicts == 0
        assert diagnostics.conflicting_exam_pairs == 0
        assert diagnostics.pool_violations == 0
        assert diagnostics.total_penalty == pytest.approx(evaluated_penalty)

    # 2. Ineligible time slot (E2 only permits slot 0).
    ineligible_schedule = [0, 1, 1]
    with pytest.raises(ValueError, match="ineligible slot"):
        solvers.validate_schedule(problem, ineligible_schedule)
    with pytest.raises(ValueError, match="ineligible slot"):
        solvers.evaluate_schedule(problem, ineligible_schedule)
    ineligible_diagnostics = solvers.diagnose_schedule(problem, ineligible_schedule)
    assert ineligible_diagnostics.is_stage_1_feasible is False
    assert ineligible_diagnostics.ineligible_slot_assignments == 1
    assert ineligible_diagnostics.weighted_student_conflicts == 0
    assert ineligible_diagnostics.pool_violations == 0

    # 3. Student conflict (E0 and E1 share "shared" in slot 0 with ample room capacity).
    room_pair_problem = solvers.ProblemData(
        [
            solvers.Exam(
                "E0", 3, [solvers.ExamSection("S0", ["shared", "a"], ["R0", "R1"])], [0, 86400]
            ),
            solvers.Exam(
                "E1", 2, [solvers.ExamSection("S1", ["shared", "b"], ["R0", "R1"])], [0, 86400]
            ),
        ],
        [solvers.Room("R0", 10), solvers.Room("R1", 10)],
    )
    conflict_schedule = [0, 0]
    with pytest.raises(ValueError, match="conflict in slot"):
        solvers.validate_schedule(room_pair_problem, conflict_schedule)
    with pytest.raises(ValueError, match="conflict in slot"):
        solvers.evaluate_schedule(room_pair_problem, conflict_schedule)
    conflict_diagnostics = solvers.diagnose_schedule(room_pair_problem, conflict_schedule)
    assert conflict_diagnostics.is_stage_1_feasible is False
    assert conflict_diagnostics.weighted_student_conflicts == 1
    assert conflict_diagnostics.conflicting_exam_pairs == 1
    assert conflict_diagnostics.ineligible_slot_assignments == 0
    assert conflict_diagnostics.pool_violations == 0

    # 4. Restricted room pool overload (seat overload and room-count-only overload).
    seat_overload_problem = solvers.ProblemData(
        [
            make_exam(0, 6, ["R0"], timestamps),
            make_exam(1, 6, ["R0"], timestamps),
        ],
        rooms,
    )
    with pytest.raises(ValueError, match="exceeds room pool"):
        solvers.validate_schedule(seat_overload_problem, [0, 0])
    with pytest.raises(ValueError, match="exceeds room pool"):
        solvers.evaluate_schedule(seat_overload_problem, [0, 0])
    seat_overload_diagnostics = solvers.diagnose_schedule(seat_overload_problem, [0, 0])
    assert seat_overload_diagnostics.is_stage_1_feasible is False
    assert seat_overload_diagnostics.pool_violations >= 1
    assert seat_overload_diagnostics.weighted_student_conflicts == 0
    assert seat_overload_diagnostics.ineligible_slot_assignments == 0

    # Room-count-only overload: 3 * 5 = 15 <= 25 seats in {R0, R1}, but 3 min_rooms > 2 rooms.
    room_overload_problem = solvers.ProblemData(
        [
            make_exam(0, 1, ["R0", "R1"], timestamps),
            make_exam(1, 1, ["R0", "R1"], timestamps),
            make_exam(2, 1, ["R0", "R1"], timestamps),
        ],
        [solvers.Room("R0", 5), solvers.Room("R1", 20), solvers.Room("R2", 20)],
    )
    with pytest.raises(ValueError, match="exceeds room pool .* room count"):
        solvers.validate_schedule(room_overload_problem, [0, 0, 0])
    with pytest.raises(ValueError, match="exceeds room pool .* room count"):
        solvers.evaluate_schedule(room_overload_problem, [0, 0, 0])
    room_overload_diagnostics = solvers.diagnose_schedule(room_overload_problem, [0, 0, 0])
    assert room_overload_diagnostics.is_stage_1_feasible is False
    assert room_overload_diagnostics.pool_violations == 1
    assert room_overload_diagnostics.weighted_student_conflicts == 0
    assert room_overload_diagnostics.ineligible_slot_assignments == 0

    # 5. Structural errors (length mismatch and out-of-range slots).
    for bad_schedule, expected_pattern in (
        ([], "Schedule length"),
        ([-1, 0, 0], "out-of-range slot"),
        ([2, 0, 0], "out-of-range slot"),
    ):
        with pytest.raises(ValueError, match=expected_pattern):
            solvers.validate_schedule(problem, bad_schedule)
        with pytest.raises(ValueError, match=expected_pattern):
            solvers.evaluate_schedule(problem, bad_schedule)
        with pytest.raises(ValueError, match=expected_pattern):
            solvers.diagnose_schedule(problem, bad_schedule)


# --- Per-campus feasibility, tight bounds, and room-pool pruning ---


def test_problem_data_rejects_section_infeasible_on_every_single_campus():
    # 65 students cannot fit on Xuan Thuy (40 seats) or Hoa Lac (40 seats) individually.
    rooms = [
        solvers.Room("XT1", 40, "Xuan Thuy"),
        solvers.Room("HL1", 40, "Hoa Lac"),
    ]
    exam = solvers.Exam(
        "E0",
        3,
        [solvers.ExamSection("S0", [f"student_{index}" for index in range(65)], ["XT1", "HL1"])],
        [TIMESTAMPS[0]],
    )
    with pytest.raises(ValueError, match="no single campus"):
        solvers.ProblemData([exam], rooms)

    # Single-campus section exceeding total capacity on its only campus also fails fast.
    single_campus_exam = solvers.Exam(
        "E1",
        3,
        [solvers.ExamSection("S1", [f"student_{index}" for index in range(11)], ["R0", "R1"])],
        [TIMESTAMPS[0]],
    )
    with pytest.raises(ValueError, match="no single campus"):
        solvers.ProblemData(
            [single_campus_exam],
            [solvers.Room("R0", 5, "Main"), solvers.Room("R1", 5, "Main")],
        )


def test_asymmetric_two_campus_tight_bounds_reject_overloaded_slot():
    # Campus A: [30, 30, 30] -> 70 students requires m=3 rooms, a=90 seats.
    # Campus B: [40, 20, 20] -> 70 students requires m=3 rooms, a=80 seats.
    # Total capacity: 6 rooms, 170 seats.
    # Per-campus bounds: m_k = min(3, 3) = 3, a_k = min(90, 80) = 80 (strictly tighter than the
    # cross-campus subset 40+30=70 which gave m=2, a=70).
    rooms = [
        solvers.Room("A1", 30, "CampusA"),
        solvers.Room("A2", 30, "CampusA"),
        solvers.Room("A3", 30, "CampusA"),
        solvers.Room("B1", 40, "CampusB"),
        solvers.Room("B2", 20, "CampusB"),
        solvers.Room("B3", 20, "CampusB"),
    ]
    all_rooms = ["A1", "A2", "A3", "B1", "B2", "B3"]
    timestamps = [TIMESTAMPS[0], TIMESTAMPS[1]]
    exams = [
        solvers.Exam(
            "E0",
            3,
            [solvers.ExamSection("S0", [f"e0_{index}" for index in range(70)], all_rooms)],
            timestamps,
        ),
        solvers.Exam(
            "E1",
            3,
            [solvers.ExamSection("S1", [f"e1_{index}" for index in range(70)], all_rooms)],
            timestamps,
        ),
        solvers.Exam(
            "E2",
            3,
            [solvers.ExamSection("S2", [f"e2_{index}" for index in range(15)], all_rooms)],
            timestamps,
        ),
    ]
    problem = solvers.ProblemData(exams, rooms)

    # All three in slot 0 requires 3+3+1=7 > 6 rooms and 80+80+20=180 > 170 seats.
    with pytest.raises(ValueError, match="exceeds total room capacity"):
        solvers.validate_schedule(problem, [0, 0, 0])
    with pytest.raises(ValueError, match="exceeds total room capacity"):
        solvers.evaluate_schedule(problem, [0, 0, 0])
    overloaded_diagnostics = solvers.diagnose_schedule(problem, [0, 0, 0])
    assert overloaded_diagnostics.is_stage_1_feasible is False
    assert overloaded_diagnostics.pool_violations >= 1

    # Splitting E2 into slot 1 leaves 6 <= 6 rooms and 160 <= 170 seats in slot 0.
    solvers.validate_schedule(problem, [0, 0, 1])
    feasible_diagnostics = solvers.diagnose_schedule(problem, [0, 0, 1])
    assert feasible_diagnostics.is_stage_1_feasible is True

    # Constructive Stage-1 search must respect the tightened per-campus bounds.
    constructed = solvers.construct_slots(
        problem, solvers.DsaturConstruction(), solvers.EvaluationParams(), base_seed=42
    )
    assert constructed.is_found is True
    assert len(set(constructed.schedule)) >= 2


def test_infeasible_campus_rooms_are_pruned_before_building_room_pools():
    # Campus A: A1(40), A2(40) = 80 seats; Campus B: B1(40) = 40 seats; Campus C: C1(100).
    # S0 (50 students, eligible [A1, A2, B1]) cannot fit on Campus B, so B1 is pruned and S0's
    # effective pool becomes {A1, A2} (80 seats, 2 rooms). S1 (20 students, eligible [A1]) has
    # pool {A1} subset of {A1, A2}, so placing [0, 0] exceeds {A1, A2} (80+40=120 > 80 seats).
    rooms = [
        solvers.Room("A1", 40, "CampusA"),
        solvers.Room("A2", 40, "CampusA"),
        solvers.Room("B1", 40, "CampusB"),
        solvers.Room("C1", 100, "CampusC"),
    ]
    timestamps = [TIMESTAMPS[0], TIMESTAMPS[1]]
    exams = [
        solvers.Exam(
            "E0",
            3,
            [solvers.ExamSection("S0", [f"e0_{index}" for index in range(50)], ["A1", "A2", "B1"])],
            timestamps,
        ),
        solvers.Exam(
            "E1",
            3,
            [solvers.ExamSection("S1", [f"e1_{index}" for index in range(20)], ["A1"])],
            timestamps,
        ),
    ]
    problem = solvers.ProblemData(exams, rooms)

    with pytest.raises(ValueError, match="exceeds room pool"):
        solvers.validate_schedule(problem, [0, 0])
    with pytest.raises(ValueError, match="exceeds room pool"):
        solvers.evaluate_schedule(problem, [0, 0])
    diagnostics = solvers.diagnose_schedule(problem, [0, 0])
    assert diagnostics.is_stage_1_feasible is False
    assert diagnostics.pool_violations >= 1
    solvers.validate_schedule(problem, [0, 1])

    # Pruning an infeasible campus turns a section that listed all rooms into a restricted pool.
    pruned_to_restricted = solvers.ProblemData(
        [
            solvers.Exam(
                "E_PRUNED",
                3,
                [
                    solvers.ExamSection(
                        "S_PRUNED", [f"p_{index}" for index in range(50)], ["A1", "B1"]
                    )
                ],
                [TIMESTAMPS[0]],
            )
        ],
        [solvers.Room("A1", 60, "CampusA"), solvers.Room("B1", 30, "CampusB")],
    )
    assert pruned_to_restricted.room_pools.count == 2


def test_single_room_section_checks_per_campus_room_existence_regardless_of_student_count():
    # Oral exam sections (`is_single_room=True`) occupy exactly 1 room regardless of student count,
    # so any campus with at least one eligible room is feasible even when min seats > room capacity.
    rooms = [
        solvers.Room("XT1", 20, "Xuan Thuy"),
        solvers.Room("HL1", 30, "Hoa Lac"),
    ]
    timestamps = [TIMESTAMPS[0], TIMESTAMPS[1]]
    exams = [
        solvers.Exam(
            f"E_ORAL_{exam_index}",
            3,
            [
                solvers.ExamSection(
                    f"S_ORAL_{exam_index}",
                    [f"o_{exam_index}_{student}" for student in range(60)],
                    ["XT1", "HL1"],
                    is_single_room=True,
                )
            ],
            timestamps,
        )
        for exam_index in range(3)
    ]
    problem = solvers.ProblemData(exams, rooms)

    # Neither campus is pruned, so all sections remain in the global pool (pool 0 only).
    assert problem.room_pools.count == 1
    # Two oral exams fit in 2 rooms (2 * 20 = 40 <= 50 seats, 2 <= 2 rooms).
    solvers.validate_schedule(problem, [0, 0, 1])
    # Three oral exams in one slot exceed the 2-room / 50-seat capacity (3 * 20 = 60 > 50).
    with pytest.raises(ValueError, match="exceeds total room capacity"):
        solvers.validate_schedule(problem, [0, 0, 0])

    # A single_room section with no eligible room on any campus is rejected immediately.
    with pytest.raises(ValueError, match="eligible_rooms must not be empty"):
        solvers.ExamSection("S_ORAL_EMPTY", ["o_0"], [], is_single_room=True)
