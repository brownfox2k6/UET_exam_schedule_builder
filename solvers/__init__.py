"""C++ and Python solvers for the Capacitated Examination Timetabling Problem (CETP)."""

try:
    from .cetp_solvers import (
        AcoParams,
        ConstructionParams,
        EvaluationParams,
        Exam,
        ExamSection,
        GdParams,
        LahcParams,
        LsParams,
        ProblemData,
        ProgressPoint,
        Room,
        RoomAssignment,
        RoomAssignmentParams,
        RoomAssignmentStatus,
        SaParams,
        SearchBudget,
        SlotResult,
        TabuParams,
        assign_rooms,
        construct_slots,
        evaluate_schedule,
        improve_slots,
        improve_slots_gd,
        improve_slots_lahc,
        improve_slots_sa,
        improve_slots_tabu,
        solve_slots_aco,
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
    SlotConstructor,
    SlotImprover,
    TimetableResult,
    solve_timetable,
)

__all__ = [
    "AcoParams",
    "ConstructionParams",
    "EvaluationParams",
    "Exam",
    "ExamSection",
    "GdParams",
    "LahcParams",
    "LsParams",
    "ProblemData",
    "ProgressCallback",
    "ProgressPoint",
    "Room",
    "RoomAssignment",
    "RoomAssignmentParams",
    "RoomAssignmentStatus",
    "SaParams",
    "SearchBudget",
    "SlotConstructor",
    "SlotImprover",
    "SlotResult",
    "TabuParams",
    "TimetableResult",
    "assign_rooms",
    "construct_slots",
    "evaluate_schedule",
    "improve_slots",
    "improve_slots_gd",
    "improve_slots_lahc",
    "improve_slots_sa",
    "improve_slots_tabu",
    "solve_slots_aco",
    "solve_timetable",
    "validate_schedule",
]
