"""Python-level pipeline orchestration over C++ slot solvers and room allocation."""

from __future__ import annotations

from collections.abc import Callable
import copy
from dataclasses import dataclass
from typing import Protocol, TypeVar

from .cetp_solvers import (
    EvalParams,
    LsParams,
    ProblemData,
    ProgressPoint,
    RoomAssignment,
    RoomAssignmentParams,
    SearchBudget,
    SlotResult,
    assign_rooms,
    improve_slots,
)

DEFAULT_BASE_SEED = 42

SlotParamsT = TypeVar("SlotParamsT", contravariant=True)
ProgressCallback = Callable[[int, float, float], bool | None]


class SlotSolver(Protocol[SlotParamsT]):
    """Callable interface satisfied by every C++ slot metaheuristic binding."""

    def __call__(
        self,
        problem: ProblemData,
        params: SlotParamsT,
        eval_params: EvalParams,
        *,
        budget: SearchBudget = ...,
        base_seed: int = ...,
        callback: ProgressCallback | None = ...,
    ) -> SlotResult: ...


@dataclass(frozen=True, slots=True)
class TimetableResult:
    """Two-stage timetable pairing the slot search result with optional room allocation."""

    slots: SlotResult
    rooms: RoomAssignment | None


def _merge_polished_result(primary: SlotResult, polished: SlotResult) -> SlotResult:
    """Concatenates primary metaheuristic and LS polish telemetry on a single t=0 timeline."""
    base_elapsed = primary.elapsed_seconds
    merged_history = list(primary.history)
    last_penalty = merged_history[-1].penalty if merged_history else primary.penalty

    for point in polished.history:
        if not merged_history or point.penalty < last_penalty:
            merged_history.append(
                ProgressPoint(
                    elapsed_seconds=base_elapsed + point.elapsed_seconds,
                    penalty=point.penalty,
                )
            )
            last_penalty = point.penalty

    return SlotResult(
        schedule=polished.schedule,
        penalty=polished.penalty,
        elapsed_seconds=base_elapsed + polished.elapsed_seconds,
        iterations=primary.iterations + polished.iterations,
        stopped_early=primary.stopped_early or polished.stopped_early,
        history=merged_history,
    )


def solve_timetable(
    problem: ProblemData,
    slot_solver: SlotSolver[SlotParamsT],
    slot_params: SlotParamsT,
    eval_params: EvalParams | None = None,
    *,
    ls_params: LsParams | None = None,
    room_params: RoomAssignmentParams | None = None,
    budget: SearchBudget | None = None,
    ls_budget: SearchBudget | None = None,
    base_seed: int = DEFAULT_BASE_SEED,
    callback: ProgressCallback | None = None,
) -> TimetableResult:
    """Run a slot solver, optionally polish with local search, and complete with room allocation."""
    slot_snapshot = copy.copy(slot_params)
    eval_snapshot = copy.copy(eval_params) if eval_params is not None else EvalParams()
    local_search_snapshot = copy.copy(ls_params) if ls_params is not None else None
    room_snapshot = (
        copy.copy(room_params) if room_params is not None else RoomAssignmentParams()
    )
    slot_budget = copy.copy(budget) if budget is not None else SearchBudget()
    polish_budget = copy.copy(ls_budget) if ls_budget is not None else SearchBudget()

    cancelled = False

    def make_stage_callback(
        iteration_offset: int, time_offset: float
    ) -> ProgressCallback | None:
        if callback is None:
            return None

        def forward(
            iteration: int, elapsed_seconds: float, best_penalty: float
        ) -> bool:
            nonlocal cancelled
            keep_going = callback(
                iteration_offset + iteration,
                time_offset + elapsed_seconds,
                best_penalty,
            )  # type: ignore
            if keep_going is False:
                cancelled = True
                return False
            return True

        return forward

    slot_result = slot_solver(
        problem,
        slot_snapshot,
        eval_snapshot,
        budget=slot_budget,
        base_seed=base_seed,
        callback=make_stage_callback(0, 0.0),
    )

    if slot_result.found and local_search_snapshot is not None and not cancelled:
        polished = improve_slots(
            problem,
            slot_result.schedule,
            local_search_snapshot,
            eval_snapshot,
            budget=polish_budget,
            base_seed=base_seed,
            callback=make_stage_callback(
                slot_result.iterations, slot_result.elapsed_seconds
            ),
        )
        slot_result = _merge_polished_result(slot_result, polished)

    rooms = (
        assign_rooms(problem, slot_result.schedule, room_snapshot, base_seed=base_seed)
        if slot_result.found
        else None
    )
    return TimetableResult(slots=slot_result, rooms=rooms)
