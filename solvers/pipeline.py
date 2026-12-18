"""Python-level pipeline orchestration over C++ slot search and Room Assignment."""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from dataclasses import dataclass, field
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
    construct_slots_memetic_aco,
    improve_slots,
    validate_stopping_condition,
)

DEFAULT_BASE_SEED = 42
DEFAULT_MEMETIC_LOCAL_SEARCH_MAX_IMPROVEMENTS = 50
DEFAULT_MEMETIC_LOCAL_SEARCH_PATIENCE = 200

ProgressCallback = Callable[[int, float, float], bool | None]


def _default_memetic_local_search() -> LocalSearch:
    return LocalSearch(
        max_improvements=DEFAULT_MEMETIC_LOCAL_SEARCH_MAX_IMPROVEMENTS,
        patience=DEFAULT_MEMETIC_LOCAL_SEARCH_PATIENCE,
    )


@dataclass(frozen=True, slots=True)
class MemeticAntColonyOptimization:
    """Pipeline-level memetic SMMAS ACO intensifying each iteration-best with LocalSearch."""

    ant_colony: AntColonyOptimization = field(default_factory=AntColonyOptimization)
    local_search: LocalSearch = field(default_factory=_default_memetic_local_search)

    def __post_init__(self) -> None:
        if not isinstance(self.ant_colony, AntColonyOptimization):
            raise TypeError(
                f"ant_colony must be AntColonyOptimization, got {type(self.ant_colony).__name__}"
            )
        if not isinstance(self.local_search, LocalSearch):
            raise TypeError(
                f"local_search must be LocalSearch, got {type(self.local_search).__name__}"
            )
        object.__setattr__(self, "ant_colony", copy.copy(self.ant_colony))
        object.__setattr__(self, "local_search", copy.copy(self.local_search))

    def __copy__(self) -> MemeticAntColonyOptimization:
        return MemeticAntColonyOptimization(
            ant_colony=copy.copy(self.ant_colony),
            local_search=copy.copy(self.local_search),
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "ant_colony": self.ant_colony.to_dict(),
            "local_search": self.local_search.to_dict(),
        }


SlotConstructorConfig = DsaturConstruction | AntColonyOptimization | MemeticAntColonyOptimization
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


def _validate_callback(callback: ProgressCallback | None) -> None:
    if callback is not None and not callable(callback):
        raise TypeError("callback must be callable or None")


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
        proximity_penalty=result.proximity_penalty,
        high_load_penalty=result.high_load_penalty,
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
        proximity_penalty=improved.proximity_penalty,
        high_load_penalty=improved.high_load_penalty,
    )


@dataclass(frozen=True, slots=True)
class TimetablePlan:
    """Validated, defensively snapshotted Stage-1 and Stage-2 execution plan."""

    _constructor: SlotConstructorConfig
    _evaluation_params: EvaluationParams
    _improver: SlotImproverConfig | None
    _room_params: RoomAssignmentParams | None
    _budget: SearchBudget
    _improver_budget: SearchBudget | None
    _stage_1a_time_fraction: float | None
    _stage_1a_budget: SearchBudget

    @property
    def constructor(self) -> SlotConstructorConfig:
        """Return a defensive copy of the Stage-1a constructor config."""
        return copy.copy(self._constructor)

    @property
    def evaluation_params(self) -> EvaluationParams:
        """Return a defensive copy of the evaluation parameters."""
        return copy.copy(self._evaluation_params)

    @property
    def improver(self) -> SlotImproverConfig | None:
        """Return a defensive copy of the optional Stage-1b improver config."""
        return copy.copy(self._improver) if self._improver is not None else None

    @property
    def room_params(self) -> RoomAssignmentParams | None:
        """Return a defensive copy of the optional Stage-2 Room Assignment config."""
        return copy.copy(self._room_params) if self._room_params is not None else None

    @property
    def budget(self) -> SearchBudget:
        """Return a defensive copy of the shared Stage-1 search budget."""
        return copy.copy(self._budget)

    @property
    def improver_budget(self) -> SearchBudget | None:
        """Return a defensive copy of the optional explicit Stage-1b search budget."""
        return copy.copy(self._improver_budget) if self._improver_budget is not None else None

    @property
    def stage_1a_time_fraction(self) -> float | None:
        """Return the split Stage-1a time fraction, if configured."""
        return self._stage_1a_time_fraction

    @property
    def stage_1a_budget(self) -> SearchBudget:
        """Return a defensive copy of the resolved Stage-1a search budget."""
        return copy.copy(self._stage_1a_budget)

    def _validate_stopping(self, has_callback: bool) -> None:
        if isinstance(self._constructor, MemeticAntColonyOptimization):
            validate_stopping_condition(
                self._constructor.ant_colony, self._stage_1a_budget, has_callback
            )
            validate_stopping_condition(
                self._constructor.local_search, self._stage_1a_budget, False
            )
        else:
            validate_stopping_condition(self._constructor, self._stage_1a_budget, has_callback)
        if self._improver is not None:
            stage_1b_budget = (
                self._improver_budget if self._improver_budget is not None else self._budget
            )
            validate_stopping_condition(self._improver, stage_1b_budget, has_callback)

    def run_slots(
        self,
        problem: ProblemData,
        *,
        base_seed: int = DEFAULT_BASE_SEED,
        callback: ProgressCallback | None = None,
    ) -> SlotResult:
        """Execute Stage-1a slot construction and optional Stage-1b improvement."""
        _validate_callback(callback)
        if callback is None:
            self._validate_stopping(False)

        cancelled = False

        def make_stage_callback(
            iteration_offset: int, time_offset: float
        ) -> ProgressCallback | None:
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
        if isinstance(self._constructor, MemeticAntColonyOptimization):
            slot_result = construct_slots_memetic_aco(
                problem,
                self._constructor.ant_colony,
                self._constructor.local_search,
                self._evaluation_params,
                budget=self._stage_1a_budget,
                base_seed=base_seed,
                callback=stage_1a_callback,
            )
        else:
            slot_result = construct_slots(
                problem,
                self._constructor,
                self._evaluation_params,
                budget=self._stage_1a_budget,
                base_seed=base_seed,
                callback=stage_1a_callback,
            )

        if slot_result.found and self._improver is not None and not cancelled:
            if self._improver_budget is not None:
                stage_improver_budget = self._improver_budget
            elif self._budget.time_limit is not None:
                remaining_time = max(0.0, self._budget.time_limit - slot_result.elapsed_seconds)
                if remaining_time <= 0.0:
                    return _mark_stopped_early(slot_result)
                stage_improver_budget = SearchBudget(time_limit=remaining_time)
            else:
                stage_improver_budget = SearchBudget()

            stage_1b_callback = make_stage_callback(
                slot_result.iterations, slot_result.elapsed_seconds
            )
            improved = improve_slots(
                problem,
                slot_result.schedule,
                self._improver,
                self._evaluation_params,
                budget=stage_improver_budget,
                base_seed=base_seed,
                callback=stage_1b_callback,
            )
            slot_result = _merge_slot_results(slot_result, improved)

        return slot_result

    def run_timetable(
        self,
        problem: ProblemData,
        *,
        base_seed: int = DEFAULT_BASE_SEED,
        callback: ProgressCallback | None = None,
    ) -> TimetableResult:
        """Execute Stage-1 slot search and optional Stage-2 Room Assignment."""
        slot_result = self.run_slots(problem, base_seed=base_seed, callback=callback)
        rooms = (
            assign_rooms(problem, slot_result.schedule, self._room_params, base_seed=base_seed)
            if slot_result.found and self._room_params is not None
            else None
        )
        return TimetableResult(slots=slot_result, rooms=rooms)


def prepare_timetable_plan(
    constructor: SlotConstructorConfig | None = None,
    evaluation_params: EvaluationParams | None = None,
    *,
    improver: SlotImproverConfig | None = None,
    room_params: RoomAssignmentParams | None = None,
    run_stage_2: bool = True,
    budget: SearchBudget | None = None,
    improver_budget: SearchBudget | None = None,
    stage_1a_time_fraction: float | None = None,
    has_callback: bool = False,
) -> TimetablePlan:
    """Validate Stage-1/Stage-2 configs, budgets, and stopping rules into an immutable plan."""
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
    if evaluation_params is not None and not isinstance(evaluation_params, EvaluationParams):
        raise TypeError(
            f"evaluation_params must be EvaluationParams or None, "
            f"got {type(evaluation_params).__name__}"
        )
    if room_params is not None and not isinstance(room_params, RoomAssignmentParams):
        raise TypeError(
            f"room_params must be RoomAssignmentParams or None, got {type(room_params).__name__}"
        )
    if budget is not None and not isinstance(budget, SearchBudget):
        raise TypeError(f"budget must be SearchBudget or None, got {type(budget).__name__}")
    if improver_budget is not None and not isinstance(improver_budget, SearchBudget):
        raise TypeError(
            f"improver_budget must be SearchBudget or None, got {type(improver_budget).__name__}"
        )
    if not isinstance(run_stage_2, bool):
        raise ValueError(f"run_stage_2 must be a boolean, got {run_stage_2!r}")
    if not isinstance(has_callback, bool):
        raise ValueError(f"has_callback must be a boolean, got {has_callback!r}")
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
    room_snapshot = (
        (copy.copy(room_params) if room_params is not None else RoomAssignmentParams())
        if run_stage_2
        else None
    )
    slot_budget = copy.copy(budget) if budget is not None else SearchBudget()
    explicit_improver_budget = copy.copy(improver_budget) if improver_budget is not None else None
    stage_1a_budget = (
        SearchBudget(time_limit=slot_budget.time_limit * validated_stage_1a_fraction)
        if validated_stage_1a_fraction is not None and slot_budget.time_limit is not None
        else slot_budget
    )

    plan = TimetablePlan(
        _constructor=constructor_snapshot,
        _evaluation_params=evaluation_snapshot,
        _improver=improver_snapshot,
        _room_params=room_snapshot,
        _budget=slot_budget,
        _improver_budget=explicit_improver_budget,
        _stage_1a_time_fraction=validated_stage_1a_fraction,
        _stage_1a_budget=stage_1a_budget,
    )
    plan._validate_stopping(has_callback)
    return plan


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
    _validate_callback(callback)
    plan = prepare_timetable_plan(
        constructor,
        evaluation_params,
        improver=improver,
        run_stage_2=False,
        budget=budget,
        improver_budget=improver_budget,
        stage_1a_time_fraction=stage_1a_time_fraction,
        has_callback=callback is not None,
    )
    return plan.run_slots(problem, base_seed=base_seed, callback=callback)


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
    _validate_callback(callback)
    plan = prepare_timetable_plan(
        constructor,
        evaluation_params,
        improver=improver,
        room_params=room_params,
        run_stage_2=True,
        budget=budget,
        improver_budget=improver_budget,
        stage_1a_time_fraction=stage_1a_time_fraction,
        has_callback=callback is not None,
    )
    return plan.run_timetable(problem, base_seed=base_seed, callback=callback)
