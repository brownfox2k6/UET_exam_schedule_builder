"""Standard Stage-1/Stage-2 benchmark algorithm catalog and selection helpers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import solvers

DEFAULT_HYBRID_STAGE_1A_TIME_FRACTION = 0.5
STANDARD_ALGORITHM_NAMES: tuple[str, ...] = (
    "DSATUR",
    "DSATUR+LS",
    "DSATUR+TS",
    "DSATUR+SA",
    "DSATUR+LAHC",
    "DSATUR+GD",
    "ACO",
    "ACO+LS",
    "ACO+TS",
    "ACO+SA",
    "ACO+LAHC",
    "ACO+GD",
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

    return (
        AlgorithmConfig(name="DSATUR", constructor=solvers.DsaturConstruction()),
        AlgorithmConfig(
            name="DSATUR+LS",
            constructor=solvers.DsaturConstruction(),
            improver=make_local_search(),
        ),
        AlgorithmConfig(
            name="DSATUR+TS",
            constructor=solvers.DsaturConstruction(),
            improver=make_tabu_search(),
        ),
        AlgorithmConfig(
            name="DSATUR+SA",
            constructor=solvers.DsaturConstruction(),
            improver=make_simulated_annealing(),
        ),
        AlgorithmConfig(
            name="DSATUR+LAHC",
            constructor=solvers.DsaturConstruction(),
            improver=make_late_acceptance(),
        ),
        AlgorithmConfig(
            name="DSATUR+GD",
            constructor=solvers.DsaturConstruction(),
            improver=make_great_deluge(),
        ),
        AlgorithmConfig(name="ACO", constructor=make_ant_colony()),
        AlgorithmConfig(
            name="ACO+LS",
            constructor=make_ant_colony(),
            improver=make_local_search(),
            stage_1a_time_fraction=stage_1a_time_fraction,
        ),
        AlgorithmConfig(
            name="ACO+TS",
            constructor=make_ant_colony(),
            improver=make_tabu_search(),
            stage_1a_time_fraction=stage_1a_time_fraction,
        ),
        AlgorithmConfig(
            name="ACO+SA",
            constructor=make_ant_colony(),
            improver=make_simulated_annealing(),
            stage_1a_time_fraction=stage_1a_time_fraction,
        ),
        AlgorithmConfig(
            name="ACO+LAHC",
            constructor=make_ant_colony(),
            improver=make_late_acceptance(),
            stage_1a_time_fraction=stage_1a_time_fraction,
        ),
        AlgorithmConfig(
            name="ACO+GD",
            constructor=make_ant_colony(),
            improver=make_great_deluge(),
            stage_1a_time_fraction=stage_1a_time_fraction,
        ),
    )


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
