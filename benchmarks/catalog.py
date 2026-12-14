"""Standard Stage-1/Stage-2 benchmark algorithm catalog and selection helpers."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    import solvers

DEFAULT_HYBRID_STAGE_1A_TIME_FRACTION = 0.5

ConstructorKind = Literal["dsatur", "ant_colony"]
ImproverKind = Literal[
    "local_search",
    "tabu_search",
    "simulated_annealing",
    "late_acceptance",
    "great_deluge",
]


@dataclass(frozen=True, slots=True)
class _StandardAlgorithmDefinition:
    name: str
    constructor_kind: ConstructorKind
    improver_kind: ImproverKind | None = None
    uses_stage_1a_fraction: bool = False


_STANDARD_ALGORITHM_DEFINITIONS: tuple[_StandardAlgorithmDefinition, ...] = (
    _StandardAlgorithmDefinition(name="DSATUR", constructor_kind="dsatur"),
    _StandardAlgorithmDefinition(
        name="DSATUR+LS", constructor_kind="dsatur", improver_kind="local_search"
    ),
    _StandardAlgorithmDefinition(
        name="DSATUR+TS", constructor_kind="dsatur", improver_kind="tabu_search"
    ),
    _StandardAlgorithmDefinition(
        name="DSATUR+SA", constructor_kind="dsatur", improver_kind="simulated_annealing"
    ),
    _StandardAlgorithmDefinition(
        name="DSATUR+LAHC", constructor_kind="dsatur", improver_kind="late_acceptance"
    ),
    _StandardAlgorithmDefinition(
        name="DSATUR+GD", constructor_kind="dsatur", improver_kind="great_deluge"
    ),
    _StandardAlgorithmDefinition(name="ACO", constructor_kind="ant_colony"),
    _StandardAlgorithmDefinition(
        name="ACO+LS",
        constructor_kind="ant_colony",
        improver_kind="local_search",
        uses_stage_1a_fraction=True,
    ),
    _StandardAlgorithmDefinition(
        name="ACO+TS",
        constructor_kind="ant_colony",
        improver_kind="tabu_search",
        uses_stage_1a_fraction=True,
    ),
    _StandardAlgorithmDefinition(
        name="ACO+SA",
        constructor_kind="ant_colony",
        improver_kind="simulated_annealing",
        uses_stage_1a_fraction=True,
    ),
    _StandardAlgorithmDefinition(
        name="ACO+LAHC",
        constructor_kind="ant_colony",
        improver_kind="late_acceptance",
        uses_stage_1a_fraction=True,
    ),
    _StandardAlgorithmDefinition(
        name="ACO+GD",
        constructor_kind="ant_colony",
        improver_kind="great_deluge",
        uses_stage_1a_fraction=True,
    ),
)

STANDARD_ALGORITHM_NAMES: tuple[str, ...] = tuple(
    definition.name for definition in _STANDARD_ALGORITHM_DEFINITIONS
)


@dataclass(frozen=True, slots=True)
class AlgorithmConfig:
    """Named Stage-1a + optional Stage-1b solver configuration."""

    name: str
    constructor: solvers.SlotConstructorConfig
    improver: solvers.SlotImproverConfig | None = None
    stage_1a_time_fraction: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize algorithm identity and solver parameters into a JSON-compatible dict."""
        return {
            "name": self.name,
            "constructor": {
                "type": type(self.constructor).__name__,
                "params": self.constructor.to_dict(),
            },
            "improver": (
                {
                    "type": type(self.improver).__name__,
                    "params": self.improver.to_dict(),
                }
                if self.improver is not None
                else None
            ),
            "stage_1a_time_fraction": self.stage_1a_time_fraction,
        }


def build_standard_algorithms(
    *,
    stage_1a_time_fraction: float = DEFAULT_HYBRID_STAGE_1A_TIME_FRACTION,
    time_budgeted: bool = True,
) -> tuple[AlgorithmConfig, ...]:
    """Return the standard pure and hybrid Stage-1 algorithm suite for thesis benchmarks."""
    import solvers

    solvers.validate_stage_1a_time_fraction(stage_1a_time_fraction)

    def make_local_search() -> solvers.LocalSearch:
        if time_budgeted:
            return solvers.LocalSearch(max_improvements=None, patience=None)
        return solvers.LocalSearch()

    def make_tabu_search() -> solvers.TabuSearch:
        if time_budgeted:
            return solvers.TabuSearch(num_iterations=None)
        return solvers.TabuSearch()

    def make_simulated_annealing() -> solvers.SimulatedAnnealing:
        # Horizon cooling activates in C++ SimulatedAnnealing when cooling_rate is None.
        if time_budgeted:
            return solvers.SimulatedAnnealing(num_iterations=None, cooling_rate=None)
        return solvers.SimulatedAnnealing()

    def make_late_acceptance() -> solvers.LateAcceptance:
        if time_budgeted:
            return solvers.LateAcceptance(num_iterations=None)
        return solvers.LateAcceptance()

    def make_great_deluge() -> solvers.GreatDeluge:
        if time_budgeted:
            return solvers.GreatDeluge(num_iterations=None)
        return solvers.GreatDeluge()

    def make_ant_colony() -> solvers.AntColonyOptimization:
        if time_budgeted:
            return solvers.AntColonyOptimization(num_iterations=None, num_workers=1)
        return solvers.AntColonyOptimization(num_workers=1)

    constructor_factories: dict[ConstructorKind, Callable[[], solvers.SlotConstructorConfig]] = {
        "dsatur": solvers.DsaturConstruction,
        "ant_colony": make_ant_colony,
    }
    improver_factories: dict[ImproverKind, Callable[[], solvers.SlotImproverConfig]] = {
        "local_search": make_local_search,
        "tabu_search": make_tabu_search,
        "simulated_annealing": make_simulated_annealing,
        "late_acceptance": make_late_acceptance,
        "great_deluge": make_great_deluge,
    }

    configs: list[AlgorithmConfig] = []
    for definition in _STANDARD_ALGORITHM_DEFINITIONS:
        constructor = constructor_factories[definition.constructor_kind]()
        improver = (
            improver_factories[definition.improver_kind]()
            if definition.improver_kind is not None
            else None
        )
        hybrid_fraction = stage_1a_time_fraction if definition.uses_stage_1a_fraction else None
        configs.append(
            AlgorithmConfig(
                name=definition.name,
                constructor=constructor,
                improver=improver,
                stage_1a_time_fraction=hybrid_fraction,
            )
        )
    return tuple(configs)


def select_standard_algorithms(
    selected_names: Sequence[str],
    *,
    stage_1a_time_fraction: float = DEFAULT_HYBRID_STAGE_1A_TIME_FRACTION,
    time_budgeted: bool = True,
) -> tuple[AlgorithmConfig, ...]:
    """Validate, deduplicate, and return standard AlgorithmConfig entries for selected names."""
    if not selected_names:
        raise ValueError("selected_names must specify at least one algorithm name")
    catalog = {
        algorithm.name: algorithm
        for algorithm in build_standard_algorithms(
            stage_1a_time_fraction=stage_1a_time_fraction,
            time_budgeted=time_budgeted,
        )
    }
    unknown = [name for name in selected_names if name not in catalog]
    if unknown:
        valid_names = ", ".join(catalog)
        raise ValueError(f"Unknown algorithm name(s) {unknown}; expected subset of [{valid_names}]")

    deduplicated: list[AlgorithmConfig] = []
    seen: set[str] = set()
    for name in selected_names:
        if name not in seen:
            seen.add(name)
            deduplicated.append(catalog[name])
    return tuple(deduplicated)


__all__ = [
    "DEFAULT_HYBRID_STAGE_1A_TIME_FRACTION",
    "STANDARD_ALGORITHM_NAMES",
    "AlgorithmConfig",
    "build_standard_algorithms",
    "select_standard_algorithms",
]
