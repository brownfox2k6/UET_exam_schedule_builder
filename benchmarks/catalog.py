"""Standard Stage-1/Stage-2 benchmark algorithm catalog and selection helpers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import solvers

DEFAULT_HYBRID_STAGE_1A_TIME_FRACTION = 0.5


@dataclass(frozen=True, slots=True)
class AlgorithmConfig:
    """Named Stage-1a + optional Stage-1b solver configuration."""

    name: str
    constructor: solvers.SlotConstructorConfig
    improver: solvers.SlotImproverConfig | None = None
    stage_1a_time_fraction: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize algorithm identity and solver parameters into a JSON-compatible dict."""
        return serialize_algorithm(
            self.name,
            self.constructor,
            self.improver,
            self.stage_1a_time_fraction,
        )


def serialize_algorithm(
    name: str,
    constructor: solvers.SlotConstructorConfig,
    improver: solvers.SlotImproverConfig | None,
    stage_1a_time_fraction: float | None,
) -> dict[str, Any]:
    """Serialize algorithm identity and solver parameters into a JSON-compatible dict."""
    return {
        "name": name,
        "constructor": {
            "type": type(constructor).__name__,
            "params": constructor.to_dict(),
        },
        "improver": (
            {
                "type": type(improver).__name__,
                "params": improver.to_dict(),
            }
            if improver is not None
            else None
        ),
        "stage_1a_time_fraction": stage_1a_time_fraction,
    }


def build_standard_algorithms(
    *,
    stage_1a_time_fraction: float = DEFAULT_HYBRID_STAGE_1A_TIME_FRACTION,
    time_budgeted: bool = True,
) -> tuple[AlgorithmConfig, ...]:
    """Return the standard pure and hybrid Stage-1 algorithm suite for thesis benchmarks."""
    solvers.validate_stage_1a_time_fraction(stage_1a_time_fraction)
    tabu_iterations = None if time_budgeted else 500
    trajectory_iterations = None if time_budgeted else 10000
    ant_colony_iterations = None if time_budgeted else 100
    local_search_improvements = None if time_budgeted else 10
    local_search_patience = None if time_budgeted else 100
    # Horizon cooling activates in C++ SimulatedAnnealing when cooling_rate is None.
    annealing_cooling_rate = None if time_budgeted else 0.999

    return (
        AlgorithmConfig(name="DSATUR", constructor=solvers.DsaturConstruction()),
        AlgorithmConfig(
            name="DSATUR+LS",
            constructor=solvers.DsaturConstruction(),
            improver=solvers.LocalSearch(
                max_improvements=local_search_improvements,
                patience=local_search_patience,
            ),
        ),
        AlgorithmConfig(
            name="DSATUR+TS",
            constructor=solvers.DsaturConstruction(),
            improver=solvers.TabuSearch(num_iterations=tabu_iterations),
        ),
        AlgorithmConfig(
            name="DSATUR+SA",
            constructor=solvers.DsaturConstruction(),
            improver=solvers.SimulatedAnnealing(
                num_iterations=trajectory_iterations,
                cooling_rate=annealing_cooling_rate,
            ),
        ),
        AlgorithmConfig(
            name="DSATUR+LAHC",
            constructor=solvers.DsaturConstruction(),
            improver=solvers.LateAcceptance(num_iterations=trajectory_iterations),
        ),
        AlgorithmConfig(
            name="DSATUR+GD",
            constructor=solvers.DsaturConstruction(),
            improver=solvers.GreatDeluge(num_iterations=trajectory_iterations),
        ),
        AlgorithmConfig(
            name="ACO",
            constructor=solvers.AntColonyOptimization(
                num_iterations=ant_colony_iterations,
                num_workers=1,
            ),
        ),
        AlgorithmConfig(
            name="ACO+LS",
            constructor=solvers.AntColonyOptimization(
                num_iterations=ant_colony_iterations,
                num_workers=1,
            ),
            improver=solvers.LocalSearch(
                max_improvements=local_search_improvements,
                patience=local_search_patience,
            ),
            stage_1a_time_fraction=stage_1a_time_fraction,
        ),
        AlgorithmConfig(
            name="ACO+TS",
            constructor=solvers.AntColonyOptimization(
                num_iterations=ant_colony_iterations,
                num_workers=1,
            ),
            improver=solvers.TabuSearch(num_iterations=tabu_iterations),
            stage_1a_time_fraction=stage_1a_time_fraction,
        ),
        AlgorithmConfig(
            name="ACO+SA",
            constructor=solvers.AntColonyOptimization(
                num_iterations=ant_colony_iterations,
                num_workers=1,
            ),
            improver=solvers.SimulatedAnnealing(
                num_iterations=trajectory_iterations,
                cooling_rate=annealing_cooling_rate,
            ),
            stage_1a_time_fraction=stage_1a_time_fraction,
        ),
    )


STANDARD_ALGORITHM_NAMES: tuple[str, ...] = tuple(
    algorithm.name for algorithm in build_standard_algorithms()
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
    "serialize_algorithm",
]
