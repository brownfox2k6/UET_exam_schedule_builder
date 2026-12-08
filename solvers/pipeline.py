"""Python-level pipeline orchestration over C++ slot search and Room Assignment."""

from __future__ import annotations

import copy
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol, TypeVar

from .cetp_solvers import (
    EvalParams,
    ProblemData,
    ProgressPoint,
    RoomAssignment,
    RoomAssignmentParams,
    SearchBudget,
    SlotResult,
    assign_rooms,
)

DEFAULT_BASE_SEED = 42

SlotParamsT = TypeVar("SlotParamsT", contravariant=True)
ImproverParamsT = TypeVar("ImproverParamsT", contravariant=True)
ProgressCallback = Callable[[int, float, float], bool | None]


class SlotConstructor(Protocol[SlotParamsT]):
    """Callable interface satisfied by every Stage-1a slot constructor binding."""

    def __call__(
        self,
        problem: ProblemData,
        params: SlotParamsT = ...,
        /,
        eval_params: EvalParams = ...,
        *,
        budget: SearchBudget = ...,
        base_seed: int = ...,
        callback: ProgressCallback | None = ...,
    ) -> SlotResult: ...


class SlotImprover(Protocol[ImproverParamsT]):
    """Callable interface satisfied by every Stage-1b slot improver binding."""

    def __call__(
        self,
        problem: ProblemData,
        schedule: Sequence[int],
        params: ImproverParamsT = ...,
        /,
        eval_params: EvalParams = ...,
        *,
        budget: SearchBudget = ...,
        base_seed: int = ...,
        callback: ProgressCallback | None = ...,
    ) -> SlotResult: ...


@dataclass(frozen=True, slots=True)
class TimetableResult:
    """Two-stage Timetable pairing a Slot Schedule result with Room Assignment."""

    slots: SlotResult
    rooms: RoomAssignment | None


def _merge_slot_results(primary: SlotResult, improved: SlotResult) -> SlotResult:
    """Concatenate Stage-1a and Stage-1b telemetry onto a single t=0 timeline."""
    base_elapsed = primary.elapsed_seconds
    merged_history = list(primary.history)
    last_penalty = merged_history[-1].penalty if merged_history else primary.penalty

    for point in improved.history:
        if not merged_history or point.penalty < last_penalty:
            merged_history.append(
                ProgressPoint(
                    elapsed_seconds=base_elapsed + point.elapsed_seconds,
                    penalty=point.penalty,
                )
            )
            last_penalty = point.penalty

    return SlotResult(
        schedule=improved.schedule,
        penalty=improved.penalty,
        elapsed_seconds=base_elapsed + improved.elapsed_seconds,
        iterations=primary.iterations + improved.iterations,
        stopped_early=primary.stopped_early or improved.stopped_early,
        history=merged_history,
    )


def solve_timetable(
    problem: ProblemData,
    slot_constructor: SlotConstructor[SlotParamsT],
    slot_params: SlotParamsT | None = None,
    eval_params: EvalParams | None = None,
    *,
    improver: SlotImprover[ImproverParamsT] | None = None,
    improver_params: ImproverParamsT | None = None,
    room_params: RoomAssignmentParams | None = None,
    budget: SearchBudget | None = None,
    improver_budget: SearchBudget | None = None,
    base_seed: int = DEFAULT_BASE_SEED,
    callback: ProgressCallback | None = None,
) -> TimetableResult:
    """Compose a Time Slot constructor, optional slot improver, and Room Assignment."""
    if improver is None and (
        improver_params is not None or improver_budget is not None
    ):
        raise ValueError(
            "improver_params and improver_budget require an improver callable"
        )

    slot_snapshot = copy.copy(slot_params) if slot_params is not None else None
    eval_snapshot = copy.copy(eval_params) if eval_params is not None else EvalParams()
    improver_snapshot = (
        copy.copy(improver_params) if improver_params is not None else None
    )
    room_snapshot = (
        copy.copy(room_params) if room_params is not None else RoomAssignmentParams()
    )
    slot_budget = copy.copy(budget) if budget is not None else SearchBudget()
    stage_improver_budget = (
        copy.copy(improver_budget) if improver_budget is not None else SearchBudget()
    )

    cancelled = False

    def make_stage_callback(
        iteration_offset: int, time_offset: float
    ) -> ProgressCallback | None:
        user_callback = callback
        if user_callback is None:
            return None

        def forward(
            iteration: int, elapsed_seconds: float, best_penalty: float
        ) -> bool:
            nonlocal cancelled
            keep_going = user_callback(
                iteration_offset + iteration,
                time_offset + elapsed_seconds,
                best_penalty,
            )
            if keep_going is not None and not keep_going:
                cancelled = True
                return False
            return True

        return forward

    stage_1a_callback = make_stage_callback(0, 0.0)
    if slot_snapshot is None:
        slot_result = slot_constructor(
            problem,
            eval_params=eval_snapshot,
            budget=slot_budget,
            base_seed=base_seed,
            callback=stage_1a_callback,
        )
    else:
        slot_result = slot_constructor(
            problem,
            slot_snapshot,
            eval_snapshot,
            budget=slot_budget,
            base_seed=base_seed,
            callback=stage_1a_callback,
        )

    if slot_result.found and improver is not None and not cancelled:
        stage_1b_callback = make_stage_callback(
            slot_result.iterations, slot_result.elapsed_seconds
        )
        if improver_snapshot is None:
            improved = improver(
                problem,
                slot_result.schedule,
                eval_params=eval_snapshot,
                budget=stage_improver_budget,
                base_seed=base_seed,
                callback=stage_1b_callback,
            )
        else:
            improved = improver(
                problem,
                slot_result.schedule,
                improver_snapshot,
                eval_snapshot,
                budget=stage_improver_budget,
                base_seed=base_seed,
                callback=stage_1b_callback,
            )
        slot_result = _merge_slot_results(slot_result, improved)

    rooms = (
        assign_rooms(problem, slot_result.schedule, room_snapshot, base_seed=base_seed)
        if slot_result.found
        else None
    )
    return TimetableResult(slots=slot_result, rooms=rooms)
