"""Command-line interface with presets, filter flags, and safe --resume support."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Literal

import solvers
from benchmarks.catalog import (
    DEFAULT_HYBRID_STAGE_1A_TIME_FRACTION,
    KEMPE_ABLATION_ALGORITHM_NAMES,
    STANDARD_ALGORITHM_NAMES,
    select_kempe_ablation_algorithms,
    select_standard_algorithms,
)
from benchmarks.high_load_penalty_sensitivity import (
    HIGH_LOAD_PENALTY_SENSITIVITY_ALGORITHM_NAMES,
    HIGH_LOAD_PENALTY_SENSITIVITY_SEEDS,
    run_high_load_penalty_sensitivity_sweep,
)
from benchmarks.runner import (
    BenchmarkInstance,
    BenchmarkRunConfig,
    BenchmarkSuiteEvent,
    RunCompletedEvent,
    RunStartedEvent,
    SuiteCompletedEvent,
    SuitePreparedEvent,
    SuiteProgressCallback,
    run_benchmark_suite,
)
from benchmarks.store import DEFAULT_RESULTS_DIRECTORY, BenchmarkRecord
from benchmarks.synthetic import SyntheticTier, generate_synthetic_instance
from benchmarks.toronto_dataset import (
    TORONTO_INSTANCE_NAMES,
    TORONTO_MAX_PENALTY_DAYS,
    load_toronto_dataset,
)
from benchmarks.uet_dataset import evaluate_official_baseline, load_uet_dataset

PresetName = Literal[
    "quick",
    "uet-242-1",
    "uet-242-2",
    "synthetic",
    "hybrid",
    "kempe-ablation",
    "high-load-penalty-sensitivity",
    "toronto",
]

_DEFAULT_BENCHMARK_SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46)
_KEMPE_ABLATION_SEEDS: tuple[int, ...] = tuple(range(42, 52))
_QUICK_SEEDS: tuple[int, ...] = (42, 43)
_SYNTHETIC_INSTANCE_SEED = 42
_QUICK_ALGORITHM_NAMES: tuple[str, ...] = (
    "DSATUR",
    "DSATUR+LS",
    "DSATUR+TS",
    "ACO+TS",
)
_HYBRID_ALGORITHM_NAMES: tuple[str, ...] = (
    "DSATUR+TS",
    "DSATUR+SA",
    "ACO",
    "ACO+LS",
    "ACO+TS",
    "ACO+SA",
    "ACO+LAHC",
    "ACO+GD",
)


@dataclass(frozen=True, slots=True)
class BenchmarkPreset:
    """Named benchmark experiment preset bundling datasets, algorithms, seeds, and budget."""

    name: PresetName
    description: str
    uet_datasets: tuple[str, ...]
    synthetic_tiers: tuple[SyntheticTier, ...]
    default_algorithms: tuple[str, ...]
    default_seeds: tuple[int, ...]
    default_time_limit: float
    default_run_stage_2: bool = True
    default_stage_1a_time_fraction: float = DEFAULT_HYBRID_STAGE_1A_TIME_FRACTION
    toronto_datasets: tuple[str, ...] = ()
    default_max_penalty_days: float | None = None


BENCHMARK_PRESETS: Mapping[PresetName, BenchmarkPreset] = MappingProxyType(
    {
        "quick": BenchmarkPreset(
            name="quick",
            description="Fast smoke preset on UET_242_1 completing in a few seconds.",
            uet_datasets=("UET_242_1",),
            synthetic_tiers=(),
            default_algorithms=_QUICK_ALGORITHM_NAMES,
            default_seeds=_QUICK_SEEDS,
            default_time_limit=0.25,
        ),
        "uet-242-1": BenchmarkPreset(
            name="uet-242-1",
            description="Full 10-algorithm multi-seed benchmark on UET_242_1.",
            uet_datasets=("UET_242_1",),
            synthetic_tiers=(),
            default_algorithms=STANDARD_ALGORITHM_NAMES,
            default_seeds=_DEFAULT_BENCHMARK_SEEDS,
            default_time_limit=10.0,
        ),
        "uet-242-2": BenchmarkPreset(
            name="uet-242-2",
            description="Full 10-algorithm multi-seed benchmark on UET_242_2.",
            uet_datasets=("UET_242_2",),
            synthetic_tiers=(),
            default_algorithms=STANDARD_ALGORITHM_NAMES,
            default_seeds=_DEFAULT_BENCHMARK_SEEDS,
            default_time_limit=30.0,
        ),
        "synthetic": BenchmarkPreset(
            name="synthetic",
            description="Scaling benchmark across small, medium, and large synthetic tiers.",
            uet_datasets=(),
            synthetic_tiers=("small", "medium", "large"),
            default_algorithms=STANDARD_ALGORITHM_NAMES,
            default_seeds=_DEFAULT_BENCHMARK_SEEDS,
            default_time_limit=10.0,
        ),
        "hybrid": BenchmarkPreset(
            name="hybrid",
            description="ACO and hybrid ACO+Improver comparison on UET_242_1 and UET_242_2.",
            uet_datasets=("UET_242_1", "UET_242_2"),
            synthetic_tiers=(),
            default_algorithms=_HYBRID_ALGORITHM_NAMES,
            default_seeds=_DEFAULT_BENCHMARK_SEEDS,
            default_time_limit=20.0,
        ),
        "kempe-ablation": BenchmarkPreset(
            name="kempe-ablation",
            description=(
                "2x2 Kempe-chain ablation on UET_242_2 comparing (0.5, 0.5, 0.0) vs. "
                "(0.7, 0.15, 0.15) on DSATUR+LS and DSATUR+SA across 10 paired seeds."
            ),
            uet_datasets=("UET_242_2",),
            synthetic_tiers=(),
            default_algorithms=KEMPE_ABLATION_ALGORITHM_NAMES,
            default_seeds=_KEMPE_ABLATION_SEEDS,
            default_time_limit=30.0,
        ),
        "high-load-penalty-sensitivity": BenchmarkPreset(
            name="high-load-penalty-sensitivity",
            description=(
                "1D high-load penalty sensitivity sweep on UET_242_2 across weight in "
                "{0, 10, 50, 100, 250, 500} at threshold=0.8 and threshold in {0.7, 0.8, 0.9} "
                "at weight=500 for DSATUR, DSATUR+SA, and ACO+SA across 5 seeds."
            ),
            uet_datasets=("UET_242_2",),
            synthetic_tiers=(),
            default_algorithms=HIGH_LOAD_PENALTY_SENSITIVITY_ALGORITHM_NAMES,
            default_seeds=HIGH_LOAD_PENALTY_SENSITIVITY_SEEDS,
            default_time_limit=30.0,
        ),
        "toronto": BenchmarkPreset(
            name="toronto",
            description=(
                "Full 13-instance Capacitated Toronto Stage-1 campaign "
                "(run_stage_2=False, max_penalty_days=6.0)."
            ),
            uet_datasets=(),
            synthetic_tiers=(),
            toronto_datasets=TORONTO_INSTANCE_NAMES,
            default_algorithms=STANDARD_ALGORITHM_NAMES,
            default_seeds=_DEFAULT_BENCHMARK_SEEDS,
            default_time_limit=30.0,
            default_run_stage_2=False,
            default_max_penalty_days=TORONTO_MAX_PENALTY_DAYS,
        ),
    }
)


def get_benchmark_preset(name: PresetName) -> BenchmarkPreset:
    """Return the predefined BenchmarkPreset for a named experiment preset."""
    if name not in BENCHMARK_PRESETS:
        valid_names = sorted(BENCHMARK_PRESETS)
        raise ValueError(f"Unknown benchmark preset {name!r}; expected one of {valid_names}")
    return BENCHMARK_PRESETS[name]


def _parse_comma_or_space_tokens(raw_values: Sequence[str]) -> list[str]:
    tokens: list[str] = []
    for raw_value in raw_values:
        for piece in raw_value.split(","):
            stripped = piece.strip()
            if stripped:
                tokens.append(stripped)
    return tokens


def _parse_seed_tokens(raw_values: Sequence[str]) -> tuple[int, ...]:
    tokens = _parse_comma_or_space_tokens(raw_values)
    if not tokens:
        raise ValueError("--seeds must specify at least one integer seed")
    seeds: list[int] = []
    seen: set[int] = set()
    for token in tokens:
        try:
            parsed = int(token)
        except ValueError as error:
            raise ValueError(f"Invalid seed {token!r}; expected an integer") from error
        if parsed not in seen:
            seen.add(parsed)
            seeds.append(parsed)
    return tuple(seeds)


def _select_preset_dataset_names(
    available_names: Sequence[str],
    requested_names: Sequence[str] | None,
) -> tuple[str, ...]:
    if requested_names is None:
        return tuple(available_names)
    available_set = set(available_names)
    unknown = [name for name in requested_names if name not in available_set]
    if unknown:
        valid = ", ".join(available_names)
        raise ValueError(f"Unknown instance name(s) {unknown}; expected subset of [{valid}]")
    deduplicated: list[str] = []
    seen: set[str] = set()
    for name in requested_names:
        if name not in seen:
            seen.add(name)
            deduplicated.append(name)
    return tuple(deduplicated)


def _load_preset_instances(
    preset: BenchmarkPreset,
    evaluation_params: solvers.EvaluationParams,
    *,
    selected_instances: Sequence[str] | None = None,
) -> tuple[BenchmarkInstance, ...]:
    available_names = (
        *preset.uet_datasets,
        *preset.synthetic_tiers,
        *preset.toronto_datasets,
    )
    selected_set = set(_select_preset_dataset_names(available_names, selected_instances))

    instances: list[BenchmarkInstance] = []
    for dataset_name in preset.uet_datasets:
        if dataset_name not in selected_set:
            continue
        dataset = load_uet_dataset(dataset_name)
        baseline = evaluate_official_baseline(dataset, evaluation_params)
        instances.append(BenchmarkInstance.from_uet_dataset(dataset, baseline=baseline))
    for tier in preset.synthetic_tiers:
        if tier not in selected_set:
            continue
        synthetic = generate_synthetic_instance(tier, seed=_SYNTHETIC_INSTANCE_SEED)
        instances.append(BenchmarkInstance.from_synthetic_instance(synthetic))
    for toronto_name in preset.toronto_datasets:
        if toronto_name not in selected_set:
            continue
        toronto_dataset = load_toronto_dataset(toronto_name)
        instances.append(BenchmarkInstance.from_toronto_dataset(toronto_dataset))
    return tuple(instances)


def build_argument_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the CETP benchmark CLI."""
    default_evaluation = solvers.EvaluationParams()
    default_room_params = solvers.RoomAssignmentParams()
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks",
        description="Run CETP benchmark presets with filter flags and safe --resume support.",
    )
    parser.add_argument(
        "--preset",
        choices=tuple(BENCHMARK_PRESETS.keys()),
        default="quick",
        help="Named benchmark preset to execute (default: quick).",
    )
    parser.add_argument(
        "--instances",
        nargs="+",
        default=None,
        help="Optional subset of preset instance names to run (space- or comma-separated).",
    )
    parser.add_argument(
        "--algorithms",
        nargs="+",
        default=None,
        help=(
            "Subset of algorithm names to run (space- or comma-separated), "
            f"e.g. DSATUR,DSATUR+TS. Standard presets: {', '.join(STANDARD_ALGORITHM_NAMES)}. "
            f"kempe-ablation preset: {', '.join(KEMPE_ABLATION_ALGORITHM_NAMES)}."
        ),
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        default=None,
        help="Override base seeds (space- or comma-separated integers), e.g. 42,43,44.",
    )
    parser.add_argument(
        "--time-limit",
        type=float,
        default=None,
        help="Override Stage-1 wall-clock time limit in seconds.",
    )
    parser.add_argument(
        "--stage-1a-fraction",
        type=float,
        default=None,
        help="Override Stage-1a time fraction in (0.0, 1.0) for hybrid ACO+Improver runs.",
    )
    parser.add_argument(
        "--max-penalty-days",
        type=float,
        default=default_evaluation.max_penalty_days,
        help=(
            "Optional proximity penalty cutoff window in days; gaps >= this threshold "
            "incur zero penalty (default: unbounded exponential decay)."
        ),
    )
    parser.add_argument(
        "--high-load-weight",
        type=float,
        default=default_evaluation.high_load_penalty_weight,
        help=(
            "Weight for the convex quadratic soft high-load penalty on saturated (slot, pool) "
            f"pairs (default: {default_evaluation.high_load_penalty_weight:g})."
        ),
    )
    parser.add_argument(
        "--high-load-threshold",
        type=float,
        default=default_evaluation.high_load_threshold,
        help=(
            "Utilization ratio in [0.0, 1.0) above which a (slot, pool) incurs soft high-load "
            f"penalty when --high-load-weight > 0 "
            f"(default: {default_evaluation.high_load_threshold:g})."
        ),
    )
    parser.add_argument(
        "--slot-time-limit",
        type=float,
        default=default_room_params.slot_time_limit,
        help=(
            "Per-slot Stage-2 CP-SAT wall-clock time limit in seconds "
            f"(default: {default_room_params.slot_time_limit:g})."
        ),
    )
    parser.add_argument(
        "--skip-stage2",
        action="store_true",
        help="Run Stage-1 slot scheduling only and skip Stage-2 Room Assignment.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Path to the append-only JSONL output file (default: results/<preset>.jsonl).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Skip (instance, algorithm, seed) runs already present in --output and "
            "safely truncate a crashed trailing JSONL line if present."
        ),
    )
    return parser


def _format_run_completion(record: BenchmarkRecord) -> str:
    """Format a compact one-line summary for a completed benchmark run."""
    stage_1_elapsed = float(record.stage_1["elapsed_seconds"])
    raw_penalty = record.stage_1.get("penalty")
    if record.stage_1.get("is_found") and raw_penalty is not None:
        summary = f"penalty={float(raw_penalty):.2f} | stage1={stage_1_elapsed:.2f}s"
    else:
        summary = f"infeasible | stage1={stage_1_elapsed:.2f}s"
    if record.stage_2 is not None:
        stage_2_elapsed = float(record.stage_2["elapsed_seconds"])
        raw_room_count = record.stage_2.get("room_count")
        if record.stage_2.get("is_found") and raw_room_count is not None:
            summary += f" | stage2={stage_2_elapsed:.2f}s (rooms={int(raw_room_count)})"
        else:
            status = record.stage_2.get("status", "UNKNOWN")
            summary += f" | stage2={stage_2_elapsed:.2f}s ({status})"
    return summary


def _make_cli_progress_callback(
    *,
    preset_name: PresetName,
    output_path: Path,
    run_config: BenchmarkRunConfig,
    evaluation_params: solvers.EvaluationParams,
) -> SuiteProgressCallback:
    stage_2_label = "on" if run_config.run_stage_2 else "off"
    cutoff_suffix = (
        f" | max_penalty_days={evaluation_params.max_penalty_days:g}"
        if evaluation_params.max_penalty_days is not None
        else ""
    )
    high_load_suffix = (
        f" | high_load={evaluation_params.high_load_penalty_weight:g}"
        f"@{evaluation_params.high_load_threshold:g}"
        if evaluation_params.high_load_penalty_weight > 0.0
        else ""
    )

    def handle_progress(event: BenchmarkSuiteEvent) -> None:
        if isinstance(event, SuitePreparedEvent):
            if event.resume_state.repaired_truncated_tail:
                print(
                    f"Warning: removed truncated trailing JSONL line in {output_path} "
                    "before resuming.",
                    file=sys.stderr,
                )
            print(
                f"Preset: {preset_name} | output: {output_path} | "
                f"time_limit={run_config.stage_1_time_limit}s | stage_2={stage_2_label}"
                f"{cutoff_suffix}{high_load_suffix} | "
                f"runs={event.total_pending}/{event.total_planned} (skipped={event.skipped_count})",
                flush=True,
            )
            if event.total_pending == 0:
                print(
                    f"All {event.total_planned} planned runs are already complete "
                    f"in {output_path}.",
                    flush=True,
                )
        elif isinstance(event, RunStartedEvent):
            print(
                f"[{event.run_index}/{event.total_pending}] {event.instance_name} | "
                f"{event.algorithm_name} | seed={event.base_seed} ... ",
                end="",
                flush=True,
            )
        elif isinstance(event, RunCompletedEvent):
            print(_format_run_completion(event.record), flush=True)
        elif isinstance(event, SuiteCompletedEvent) and event.completed_count > 0:
            print(
                f"Completed {event.completed_count}/{event.completed_count} runs "
                f"in {event.elapsed_seconds:.2f}s -> {output_path}",
                flush=True,
            )

    return handle_progress


def run_cli(argv: Sequence[str] | None = None) -> list[BenchmarkRecord]:
    """Parse CLI arguments, execute the selected benchmark runs, and return new records."""
    parser = build_argument_parser()
    parsed = parser.parse_args(list(argv) if argv is not None else None)

    preset = get_benchmark_preset(parsed.preset)
    stage_1a_time_fraction = (
        parsed.stage_1a_fraction
        if parsed.stage_1a_fraction is not None
        else preset.default_stage_1a_time_fraction
    )
    if parsed.algorithms is not None:
        algorithm_names: Sequence[str] = _parse_comma_or_space_tokens(parsed.algorithms)
        if not algorithm_names:
            raise ValueError("--algorithms must specify at least one algorithm name")
    else:
        algorithm_names = preset.default_algorithms
    algorithms = (
        select_kempe_ablation_algorithms(algorithm_names, time_budgeted=True)
        if preset.name == "kempe-ablation"
        else select_standard_algorithms(
            algorithm_names,
            stage_1a_time_fraction=stage_1a_time_fraction,
            time_budgeted=True,
        )
    )
    seeds = _parse_seed_tokens(parsed.seeds) if parsed.seeds is not None else preset.default_seeds
    stage_1_time_limit = (
        parsed.time_limit if parsed.time_limit is not None else preset.default_time_limit
    )
    run_stage_2 = False if parsed.skip_stage2 else preset.default_run_stage_2
    output_path = (
        parsed.output
        if parsed.output is not None
        else DEFAULT_RESULTS_DIRECTORY / f"{preset.name}.jsonl"
    )

    max_penalty_days = (
        parsed.max_penalty_days
        if parsed.max_penalty_days is not None
        else preset.default_max_penalty_days
    )
    evaluation_params = solvers.EvaluationParams(
        max_penalty_days=max_penalty_days,
        high_load_penalty_weight=parsed.high_load_weight,
        high_load_threshold=parsed.high_load_threshold,
    )
    room_params = (
        solvers.RoomAssignmentParams(slot_time_limit=float(parsed.slot_time_limit))
        if run_stage_2
        else None
    )
    run_config = BenchmarkRunConfig(
        stage_1_time_limit=float(stage_1_time_limit),
        run_stage_2=run_stage_2,
        evaluation_params=evaluation_params,
        room_params=room_params,
        enforce_single_thread=True,
    )
    baseline_evaluation_params = (
        solvers.EvaluationParams(
            penalty_decay_base=evaluation_params.penalty_decay_base,
            max_penalty_days=evaluation_params.max_penalty_days,
            high_load_penalty_weight=0.0,
            high_load_threshold=evaluation_params.high_load_threshold,
        )
        if preset.name == "high-load-penalty-sensitivity"
        else evaluation_params
    )
    selected_instances: Sequence[str] | None = None
    if parsed.instances is not None:
        selected_instances = _parse_comma_or_space_tokens(parsed.instances)
        if not selected_instances:
            raise ValueError("--instances must specify at least one instance name")
    instances = _load_preset_instances(
        preset,
        baseline_evaluation_params,
        selected_instances=selected_instances,
    )

    progress_callback = _make_cli_progress_callback(
        preset_name=preset.name,
        output_path=output_path,
        run_config=run_config,
        evaluation_params=evaluation_params,
    )
    if preset.name == "high-load-penalty-sensitivity":
        return run_high_load_penalty_sensitivity_sweep(
            instances,
            algorithms,
            seeds,
            run_config=run_config,
            output_path=output_path,
            resume=parsed.resume,
            progress_callback=progress_callback,
        )
    return run_benchmark_suite(
        instances,
        algorithms,
        seeds,
        run_config=run_config,
        output_path=output_path,
        resume=parsed.resume,
        progress_callback=progress_callback,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning POSIX exit code 0 on success or 2 on validation errors."""
    try:
        run_cli(argv)
    except ValueError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    return 0


__all__ = [
    "BENCHMARK_PRESETS",
    "BenchmarkPreset",
    "PresetName",
    "build_argument_parser",
    "get_benchmark_preset",
    "main",
    "run_cli",
]
