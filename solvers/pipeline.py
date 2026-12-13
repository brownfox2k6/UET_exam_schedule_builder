"""Python-level pipeline orchestration over C++ slot search and Room Assignment."""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, get_args

from .cetp_solvers import (
    AntColonyOptimization,
    DsaturConstruction,
    EvaluationParams,
    GreatDeluge,
    LateAcceptance,
    LocalSearch,
    ProblemData,
    ProgressPoint,
    RoomAssignment,
    RoomAssignmentParams,
    SearchBudget,
    SimulatedAnnealing,
    SlotResult,
    TabuSearch,
    assign_rooms,
    construct_slots,
    improve_slots,
)

DEFAULT_BASE_SEED = 42

ProgressCallback = Callable[[int, float, float], bool | None]
SlotConstructorConfig = DsaturConstruction | AntColonyOptimization
SlotImproverConfig = LocalSearch | TabuSearch | SimulatedAnnealing | LateAcceptance | GreatDeluge


def validate_stage_1a_time_fraction(fraction: Any) -> float:
    """Validate that a Stage-1a split time fraction lies strictly in (0.0, 1.0)."""
    if (
        isinstance(fraction, bool)
        or not isinstance(fraction, (int, float))
        or not math.isfinite(fraction)
        or fraction <= 0.0
        or fraction >= 1.0
    ):
        raise ValueError(f"stage_1a_time_fraction must lie in (0.0, 1.0), got {fraction!r}")
    return float(fraction)


def validate_split_stage_1_budget(
    *,
    stage_1a_time_fraction: Any,
    has_improver: bool,
    has_improver_budget: bool,
    has_time_limit: bool,
) -> float | None:
    """Validate split Stage-1a/1b budget constraints and return the normalized fraction."""
    if stage_1a_time_fraction is None:
        return None
    validated_fraction = validate_stage_1a_time_fraction(stage_1a_time_fraction)
    if not has_improver:
        raise ValueError("stage_1a_time_fraction requires an improver config")
    if has_improver_budget:
        raise ValueError("stage_1a_time_fraction cannot be combined with improver_budget")
    if not has_time_limit:
        raise ValueError("stage_1a_time_fraction requires a finite budget.time_limit")
    return validated_fraction


def _format_config_type_names(config_union: object) -> str:
    names = [cls.__name__ for cls in get_args(config_union)]
    if len(names) == 2:
        return f"{names[0]} or {names[1]}"
    return ", ".join(names[:-1]) + f", or {names[-1]}"


@dataclass(frozen=True, slots=True)
class TimetableResult:
    """Two-stage Timetable pairing a Slot Schedule result with Room Assignment."""

    slots: SlotResult
    rooms: RoomAssignment | None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "slots": self.slots.to_dict(),
            "rooms": self.rooms.to_dict() if self.rooms is not None else None,
        }


def _mark_stopped_early(result: SlotResult) -> SlotResult:
    """Return a SlotResult preserving Stage-1a output with stopped_early=True."""
    if result.stopped_early:
        return result
    return SlotResult(
        schedule=result.schedule,
        penalty=result.penalty,
        elapsed_seconds=result.elapsed_seconds,
        iterations=result.iterations,
        stopped_early=True,
        history=result.history,
    )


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


def solve_slots(
    problem: ProblemData,
    constructor: SlotConstructorConfig | None = None,
    evaluation_params: EvaluationParams | None = None,
    *,
    improver: SlotImproverConfig | None = None,
    budget: SearchBudget | None = None,
    improver_budget: SearchBudget | None = None,
    stage_1a_time_fraction: float | None = None,
    base_seed: int = DEFAULT_BASE_SEED,
    callback: ProgressCallback | None = None,
) -> SlotResult:
    """Run Stage-1a slot construction and optional Stage-1b improvement."""
    if constructor is not None and not isinstance(constructor, get_args(SlotConstructorConfig)):
        raise TypeError(
            "constructor must be a Stage-1a config "
            f"({_format_config_type_names(SlotConstructorConfig)}), "
            f"got {type(constructor).__name__}"
        )
    if improver is not None and not isinstance(improver, get_args(SlotImproverConfig)):
        raise TypeError(
            "improver must be a Stage-1b config "
            f"({_format_config_type_names(SlotImproverConfig)}), "
            f"got {type(improver).__name__}"
        )
    if improver is None and improver_budget is not None:
        raise ValueError("improver_budget requires an improver config")

    validated_stage_1a_fraction = validate_split_stage_1_budget(
        stage_1a_time_fraction=stage_1a_time_fraction,
        has_improver=improver is not None,
        has_improver_budget=improver_budget is not None,
        has_time_limit=budget is not None and budget.time_limit is not None,
    )

    constructor_snapshot = (
        copy.copy(constructor) if constructor is not None else DsaturConstruction()
    )
    evaluation_snapshot = (
        copy.copy(evaluation_params) if evaluation_params is not None else EvaluationParams()
    )
    improver_snapshot = copy.copy(improver) if improver is not None else None
    slot_budget = copy.copy(budget) if budget is not None else SearchBudget()
    explicit_improver_budget = copy.copy(improver_budget) if improver_budget is not None else None
    stage_1a_budget = (
        SearchBudget(time_limit=slot_budget.time_limit * validated_stage_1a_fraction)
        if validated_stage_1a_fraction is not None and slot_budget.time_limit is not None
        else slot_budget
    )

    cancelled = False

    def make_stage_callback(iteration_offset: int, time_offset: float) -> ProgressCallback | None:
        user_callback = callback
        if user_callback is None:
            return None

        def forward(iteration: int, elapsed_seconds: float, best_penalty: float) -> bool:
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
    slot_result = construct_slots(
        problem,
        constructor_snapshot,
        evaluation_snapshot,
        budget=stage_1a_budget,
        base_seed=base_seed,
        callback=stage_1a_callback,
    )

    if slot_result.found and improver_snapshot is not None and not cancelled:
        if explicit_improver_budget is not None:
            stage_improver_budget = explicit_improver_budget
        elif slot_budget.time_limit is not None:
            remaining_time = max(0.0, slot_budget.time_limit - slot_result.elapsed_seconds)
            if remaining_time <= 0.0:
                return _mark_stopped_early(slot_result)
            stage_improver_budget = SearchBudget(time_limit=remaining_time)
        else:
            stage_improver_budget = SearchBudget()

        stage_1b_callback = make_stage_callback(slot_result.iterations, slot_result.elapsed_seconds)
        improved = improve_slots(
            problem,
            slot_result.schedule,
            improver_snapshot,
            evaluation_snapshot,
            budget=stage_improver_budget,
            base_seed=base_seed,
            callback=stage_1b_callback,
        )
        slot_result = _merge_slot_results(slot_result, improved)

    return slot_result


def solve_timetable(
    problem: ProblemData,
    constructor: SlotConstructorConfig | None = None,
    evaluation_params: EvaluationParams | None = None,
    *,
    improver: SlotImproverConfig | None = None,
    room_params: RoomAssignmentParams | None = None,
    budget: SearchBudget | None = None,
    improver_budget: SearchBudget | None = None,
    stage_1a_time_fraction: float | None = None,
    base_seed: int = DEFAULT_BASE_SEED,
    callback: ProgressCallback | None = None,
) -> TimetableResult:
    """Compose Stage-1 slot search with Stage-2 Room Assignment."""
    room_snapshot = copy.copy(room_params) if room_params is not None else RoomAssignmentParams()
    slot_result = solve_slots(
        problem,
        constructor,
        evaluation_params,
        improver=improver,
        budget=budget,
        improver_budget=improver_budget,
        stage_1a_time_fraction=stage_1a_time_fraction,
        base_seed=base_seed,
        callback=callback,
    )
    rooms = (
        assign_rooms(problem, slot_result.schedule, room_snapshot, base_seed=base_seed)
        if slot_result.found
        else None
    )
    return TimetableResult(slots=slot_result, rooms=rooms)
