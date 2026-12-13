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
        RoomAssignmentParams,
        RoomAssignmentStatus,
        ScheduleDiagnostics,
        SearchBudget,
        SimulatedAnnealing,
        SlotResult,
        TabuSearch,
        assign_rooms,
        construct_slots,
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
    TimetableResult,
    solve_slots,
    solve_timetable,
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
    "RoomAssignmentParams",
    "RoomAssignmentStatus",
    "ScheduleDiagnostics",
    "SearchBudget",
    "SimulatedAnnealing",
    "SlotConstructorConfig",
    "SlotImproverConfig",
    "SlotResult",
    "TabuSearch",
    "TimetableResult",
    "assign_rooms",
    "construct_slots",
    "diagnose_schedule",
    "evaluate_schedule",
    "improve_slots",
    "solve_slots",
    "solve_timetable",
    "validate_schedule",
]
