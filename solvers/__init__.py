"""C++ and Python solvers for the Capacitated Examination Timetabling Problem (CETP)."""

try:
    from .cetp_solvers import (
        AntColonyOptimization,
        DsaturConstruction,
        EvaluationParams,
        Exam,
        ExamSection,
        GreatDeluge,
        LateAcceptance,
        LocalSearch,
        ProblemData,
        ProgressPoint,
        Room,
        RoomAssignment,
        RoomAssignmentDiagnostics,
        RoomAssignmentParams,
        RoomAssignmentStatus,
        ScheduleDiagnostics,
        SearchBudget,
        SimulatedAnnealing,
        SlotResult,
        TabuSearch,
        assign_rooms,
        construct_slots,
        diagnose_room_assignment,
        diagnose_schedule,
        evaluate_schedule,
        improve_slots,
        validate_schedule,
    )
except ImportError as exc:
    raise ImportError(
        "Could not load the cetp C++ extension. Configure and build it with "
        "'cmake -S solvers -B solvers/build' and "
        "'cmake --build solvers/build --config Release'."
    ) from exc

from .pipeline import (
    ProgressCallback,
    SlotConstructorConfig,
    SlotImproverConfig,
    TimetablePlan,
    TimetableResult,
    prepare_timetable_plan,
    solve_slots,
    solve_timetable,
    validate_stage_1a_time_fraction,
)

__all__ = [
    "AntColonyOptimization",
    "DsaturConstruction",
    "EvaluationParams",
    "Exam",
    "ExamSection",
    "GreatDeluge",
    "LateAcceptance",
    "LocalSearch",
    "ProblemData",
    "ProgressCallback",
    "ProgressPoint",
    "Room",
    "RoomAssignment",
    "RoomAssignmentDiagnostics",
    "RoomAssignmentParams",
    "RoomAssignmentStatus",
    "ScheduleDiagnostics",
    "SearchBudget",
    "SimulatedAnnealing",
    "SlotConstructorConfig",
    "SlotImproverConfig",
    "SlotResult",
    "TabuSearch",
    "TimetablePlan",
    "TimetableResult",
    "assign_rooms",
    "construct_slots",
    "diagnose_room_assignment",
    "diagnose_schedule",
    "evaluate_schedule",
    "improve_slots",
    "prepare_timetable_plan",
    "solve_slots",
    "solve_timetable",
    "validate_schedule",
    "validate_stage_1a_time_fraction",
]
