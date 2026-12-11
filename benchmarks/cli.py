"""Command-line interface with presets, filter flags, and safe --resume support."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Literal

import solvers
from benchmarks.runner import (
    DEFAULT_HYBRID_STAGE_1A_TIME_FRACTION,
    DEFAULT_RESULTS_DIRECTORY,
    AlgorithmConfig,
    BenchmarkInstance,
    BenchmarkRecord,
    BenchmarkRunConfig,
    build_standard_algorithms,
    resolve_git_commit,
    run_benchmark_run,
)
from benchmarks.synthetic import SyntheticTier, generate_synthetic_instance
from benchmarks.uet_dataset import evaluate_official_baseline, load_uet_dataset

PresetName = Literal["quick", "uet-242-1", "uet-242-2", "synthetic", "hybrid"]
RunKey = tuple[str, str, int]

_DEFAULT_BENCHMARK_SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46)
_QUICK_SEEDS: tuple[int, ...] = (42, 43)
_SYNTHETIC_INSTANCE_SEED = 42
_ALL_STANDARD_ALGORITHM_NAMES: tuple[str, ...] = (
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
)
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
            default_algorithms=_ALL_STANDARD_ALGORITHM_NAMES,
            default_seeds=_DEFAULT_BENCHMARK_SEEDS,
            default_time_limit=10.0,
        ),
        "uet-242-2": BenchmarkPreset(
            name="uet-242-2",
            description="Full 10-algorithm multi-seed benchmark on UET_242_2.",
            uet_datasets=("UET_242_2",),
            synthetic_tiers=(),
            default_algorithms=_ALL_STANDARD_ALGORITHM_NAMES,
            default_seeds=_DEFAULT_BENCHMARK_SEEDS,
            default_time_limit=30.0,
        ),
        "synthetic": BenchmarkPreset(
            name="synthetic",
            description="Scaling benchmark across small, medium, and large synthetic tiers.",
            uet_datasets=(),
            synthetic_tiers=("small", "medium", "large"),
            default_algorithms=_ALL_STANDARD_ALGORITHM_NAMES,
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
    }
)


@dataclass(frozen=True, slots=True)
class ResumeState:
    """Summary of completed runs recovered from an existing JSONL output file."""

    completed_keys: frozenset[RunKey]
    existing_record_count: int
    repaired_truncated_tail: bool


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


def _select_algorithms(
    selected_names: Sequence[str],
    *,
    stage_1a_time_fraction: float,
) -> tuple[AlgorithmConfig, ...]:
    catalog = {
        algorithm.name: algorithm
        for algorithm in build_standard_algorithms(
            stage_1a_time_fraction=stage_1a_time_fraction,
            time_budgeted=True,
        )
    }
    if not selected_names:
        raise ValueError("--algorithms must specify at least one algorithm name")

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


def _validate_positive_time_limit(time_limit: float) -> float:
    if isinstance(time_limit, bool) or not math.isfinite(time_limit) or time_limit <= 0.0:
        raise ValueError(f"--time-limit must be a positive finite number, got {time_limit!r}")
    return float(time_limit)


def _validate_optional_positive_days(max_penalty_days: float | None) -> float | None:
    if max_penalty_days is None:
        return None
    if (
        isinstance(max_penalty_days, bool)
        or not math.isfinite(max_penalty_days)
        or max_penalty_days <= 0.0
    ):
        raise ValueError(
            f"--max-penalty-days must be a positive finite number, got {max_penalty_days!r}"
        )
    return float(max_penalty_days)


def _validate_non_negative_weight(weight: float) -> float:
    if isinstance(weight, bool) or not math.isfinite(weight) or weight < 0.0:
        raise ValueError(f"--high-load-weight must be a finite non-negative number, got {weight!r}")
    return float(weight)


def _validate_high_load_threshold(threshold: float) -> float:
    if isinstance(threshold, bool) or not math.isfinite(threshold) or not (0.0 <= threshold < 1.0):
        raise ValueError(
            f"--high-load-threshold must be finite and in [0.0, 1.0), got {threshold!r}"
        )
    return float(threshold)


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temp_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    temp_path = Path(temp_name)
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise


def _load_preset_instances(
    preset: BenchmarkPreset,
    evaluation_params: solvers.EvaluationParams,
) -> tuple[BenchmarkInstance, ...]:
    instances: list[BenchmarkInstance] = []
    for dataset_name in preset.uet_datasets:
        dataset = load_uet_dataset(dataset_name)
        baseline = evaluate_official_baseline(dataset, evaluation_params)
        instances.append(BenchmarkInstance.from_uet_dataset(dataset, baseline=baseline))
    for tier in preset.synthetic_tiers:
        synthetic = generate_synthetic_instance(tier, seed=_SYNTHETIC_INSTANCE_SEED)
        instances.append(BenchmarkInstance.from_synthetic_instance(synthetic))
    return tuple(instances)


def _floats_match(left: float | None, right: float | None) -> bool:
    if left is None or right is None:
        return left is right
    return math.isclose(float(left), float(right), rel_tol=1e-9, abs_tol=1e-9)


def _require_matching_float_field(
    field_name: str,
    existing_value: float | None,
    current_value: float | None,
    *,
    line_number: int,
    output_path: Path,
) -> None:
    if not _floats_match(existing_value, current_value):
        raise ValueError(
            f"Cannot resume {output_path}: record at line {line_number} used "
            f"{field_name}={existing_value!r}, but current run uses {current_value!r}"
        )


def _verify_resume_compatibility(
    record: BenchmarkRecord,
    run_config: BenchmarkRunConfig,
    *,
    stage_1a_time_fraction: float,
    line_number: int,
    output_path: Path,
) -> None:
    existing_budget = record.budget
    existing_limit = existing_budget.get("stage_1_time_limit")
    if not _floats_match(existing_limit, run_config.stage_1_time_limit):
        raise ValueError(
            f"Cannot resume {output_path}: record at line {line_number} used "
            f"stage_1_time_limit={existing_limit!r}, but current run uses "
            f"{run_config.stage_1_time_limit!r}"
        )
    existing_run_stage_2 = existing_budget.get("run_stage_2")
    if existing_run_stage_2 != run_config.run_stage_2:
        raise ValueError(
            f"Cannot resume {output_path}: record at line {line_number} used "
            f"run_stage_2={existing_run_stage_2!r}, but current run uses "
            f"{run_config.run_stage_2!r}"
        )
    existing_single_thread = existing_budget.get("enforce_single_thread")
    if existing_single_thread != run_config.enforce_single_thread:
        raise ValueError(
            f"Cannot resume {output_path}: record at line {line_number} used "
            f"enforce_single_thread={existing_single_thread!r}, but current run uses "
            f"{run_config.enforce_single_thread!r}"
        )
    existing_fraction = existing_budget.get("stage_1a_time_fraction")
    if existing_fraction is not None and not _floats_match(
        existing_fraction, stage_1a_time_fraction
    ):
        raise ValueError(
            f"Cannot resume {output_path}: record at line {line_number} used "
            f"stage_1a_time_fraction={existing_fraction!r}, but current run uses "
            f"{stage_1a_time_fraction!r}"
        )
    default_evaluation_params = solvers.EvaluationParams()
    active_evaluation_params = (
        run_config.evaluation_params
        if run_config.evaluation_params is not None
        else default_evaluation_params
    )
    existing_evaluation_params = record.evaluation_params
    existing_decay_base = existing_evaluation_params.get("penalty_decay_base")
    if existing_decay_base is not None:
        _require_matching_float_field(
            "penalty_decay_base",
            existing_decay_base,
            active_evaluation_params.penalty_decay_base,
            line_number=line_number,
            output_path=output_path,
        )
    _require_matching_float_field(
        "max_penalty_days",
        existing_evaluation_params.get("max_penalty_days"),
        active_evaluation_params.max_penalty_days,
        line_number=line_number,
        output_path=output_path,
    )
    existing_load_weight = existing_evaluation_params.get(
        "high_load_penalty_weight", default_evaluation_params.high_load_penalty_weight
    )
    _require_matching_float_field(
        "high_load_penalty_weight",
        existing_load_weight,
        active_evaluation_params.high_load_penalty_weight,
        line_number=line_number,
        output_path=output_path,
    )
    if active_evaluation_params.high_load_penalty_weight > 0.0 or (
        existing_load_weight is not None and float(existing_load_weight) > 0.0
    ):
        existing_threshold = existing_evaluation_params.get(
            "high_load_threshold", default_evaluation_params.high_load_threshold
        )
        _require_matching_float_field(
            "high_load_threshold",
            existing_threshold,
            active_evaluation_params.high_load_threshold,
            line_number=line_number,
            output_path=output_path,
        )


def prepare_resume_state(
    output_path: Path,
    run_config: BenchmarkRunConfig,
    *,
    stage_1a_time_fraction: float = DEFAULT_HYBRID_STAGE_1A_TIME_FRACTION,
) -> ResumeState:
    """Inspect an existing JSONL file for --resume, atomically repairing a truncated tail."""
    if output_path.exists() and output_path.is_dir():
        raise ValueError(f"--output must be a file path, got directory {output_path}")
    if not output_path.exists():
        return ResumeState(
            completed_keys=frozenset(),
            existing_record_count=0,
            repaired_truncated_tail=False,
        )

    raw_text = output_path.read_text(encoding="utf-8")
    raw_lines = raw_text.splitlines(keepends=True)
    non_empty_indices = [index for index, line in enumerate(raw_lines) if line.strip()]
    if not non_empty_indices:
        return ResumeState(
            completed_keys=frozenset(),
            existing_record_count=0,
            repaired_truncated_tail=False,
        )

    last_non_empty_index = non_empty_indices[-1]
    valid_records: list[BenchmarkRecord] = []
    valid_lines: list[str] = []
    repaired_truncated_tail = False

    for index, raw_line in enumerate(raw_lines):
        stripped = raw_line.strip()
        if not stripped:
            continue
        line_number = index + 1
        try:
            parsed = json.loads(stripped)
            if not isinstance(parsed, Mapping):
                raise ValueError(f"Expected JSON object at {output_path}:{line_number}")
            record = BenchmarkRecord.from_dict(parsed)
        except (json.JSONDecodeError, ValueError) as error:
            if index == last_non_empty_index:
                repaired_truncated_tail = True
                break
            raise ValueError(
                f"Corrupt non-final JSONL record at {output_path}:{line_number}: {error}"
            ) from error

        _verify_resume_compatibility(
            record,
            run_config,
            stage_1a_time_fraction=stage_1a_time_fraction,
            line_number=line_number,
            output_path=output_path,
        )
        valid_records.append(record)
        valid_lines.append(raw_line if raw_line.endswith("\n") else raw_line + "\n")

    if repaired_truncated_tail or (
        valid_lines and not raw_lines[last_non_empty_index].endswith("\n")
    ):
        _atomic_write_text(output_path, "".join(valid_lines))

    completed_keys: set[RunKey] = set()
    for record in valid_records:
        algorithm_name = record.algorithm.get("name")
        if not isinstance(algorithm_name, str):
            raise ValueError(f"Existing record in {output_path} is missing algorithm.name")
        completed_keys.add((record.instance_name, algorithm_name, record.base_seed))

    return ResumeState(
        completed_keys=frozenset(completed_keys),
        existing_record_count=len(valid_records),
        repaired_truncated_tail=repaired_truncated_tail,
    )


def build_argument_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the CETP benchmark CLI."""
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
        "--algorithms",
        nargs="+",
        default=None,
        help=(
            "Subset of algorithm names to run (space- or comma-separated), "
            f"e.g. DSATUR,DSATUR+TS. Available: {', '.join(_ALL_STANDARD_ALGORITHM_NAMES)}."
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
        default=None,
        help=(
            "Optional proximity penalty cutoff window in days; gaps >= this threshold "
            "incur zero penalty (default: unbounded exponential decay)."
        ),
    )
    parser.add_argument(
        "--high-load-weight",
        type=float,
        default=0.0,
        help=(
            "Weight for the convex quadratic soft high-load penalty on saturated (slot, pool) "
            "pairs (default: 0.0, disabled)."
        ),
    )
    parser.add_argument(
        "--high-load-threshold",
        type=float,
        default=0.8,
        help=(
            "Utilization ratio in [0.0, 1.0) above which a (slot, pool) incurs soft high-load "
            "penalty when --high-load-weight > 0 (default: 0.8)."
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
    if record.stage_1.get("found") and raw_penalty is not None:
        summary = f"penalty={float(raw_penalty):.2f} | stage1={stage_1_elapsed:.2f}s"
    else:
        summary = f"infeasible | stage1={stage_1_elapsed:.2f}s"
    if record.stage_2 is not None:
        stage_2_elapsed = float(record.stage_2["elapsed_seconds"])
        raw_room_count = record.stage_2.get("room_count")
        if record.stage_2.get("found") and raw_room_count is not None:
            summary += f" | stage2={stage_2_elapsed:.2f}s (rooms={int(raw_room_count)})"
        else:
            status = record.stage_2.get("status", "UNKNOWN")
            summary += f" | stage2={stage_2_elapsed:.2f}s ({status})"
    return summary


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
    algorithm_names = (
        _parse_comma_or_space_tokens(parsed.algorithms)
        if parsed.algorithms is not None
        else list(preset.default_algorithms)
    )
    algorithms = _select_algorithms(
        algorithm_names,
        stage_1a_time_fraction=stage_1a_time_fraction,
    )
    seeds = _parse_seed_tokens(parsed.seeds) if parsed.seeds is not None else preset.default_seeds
    stage_1_time_limit = _validate_positive_time_limit(
        parsed.time_limit if parsed.time_limit is not None else preset.default_time_limit
    )
    run_stage_2 = False if parsed.skip_stage2 else preset.default_run_stage_2
    output_path = (
        parsed.output
        if parsed.output is not None
        else DEFAULT_RESULTS_DIRECTORY / f"{preset.name}.jsonl"
    )
    if output_path.exists() and output_path.is_dir():
        raise ValueError(f"--output must be a file path, got directory {output_path}")

    max_penalty_days = _validate_optional_positive_days(parsed.max_penalty_days)
    high_load_weight = _validate_non_negative_weight(parsed.high_load_weight)
    high_load_threshold = _validate_high_load_threshold(parsed.high_load_threshold)
    evaluation_params = solvers.EvaluationParams(
        max_penalty_days=max_penalty_days,
        high_load_penalty_weight=high_load_weight,
        high_load_threshold=high_load_threshold,
    )
    run_config = BenchmarkRunConfig(
        stage_1_time_limit=stage_1_time_limit,
        run_stage_2=run_stage_2,
        evaluation_params=evaluation_params,
        enforce_single_thread=True,
    )

    resume_state = (
        prepare_resume_state(
            output_path,
            run_config,
            stage_1a_time_fraction=stage_1a_time_fraction,
        )
        if parsed.resume
        else ResumeState(
            completed_keys=frozenset(),
            existing_record_count=0,
            repaired_truncated_tail=False,
        )
    )
    if resume_state.repaired_truncated_tail:
        print(
            f"Warning: removed truncated trailing JSONL line in {output_path} before resuming.",
            file=sys.stderr,
        )

    instances = _load_preset_instances(preset, evaluation_params)
    planned_runs = [
        (instance, algorithm, seed)
        for instance in instances
        for algorithm in algorithms
        for seed in seeds
    ]
    pending_runs = [
        (instance, algorithm, seed)
        for instance, algorithm, seed in planned_runs
        if (instance.name, algorithm.name, seed) not in resume_state.completed_keys
    ]

    total_planned = len(planned_runs)
    total_pending = len(pending_runs)
    skipped_count = total_planned - total_pending
    stage_2_label = "on" if run_stage_2 else "off"
    cutoff_suffix = (
        f" | max_penalty_days={max_penalty_days:g}" if max_penalty_days is not None else ""
    )
    high_load_suffix = (
        f" | high_load={high_load_weight:g}@{high_load_threshold:g}"
        if high_load_weight > 0.0
        else ""
    )
    print(
        f"Preset: {preset.name} | output: {output_path} | "
        f"time_limit={stage_1_time_limit}s | stage_2={stage_2_label}"
        f"{cutoff_suffix}{high_load_suffix} | "
        f"runs={total_pending}/{total_planned} (skipped={skipped_count})",
        flush=True,
    )
    if total_pending == 0:
        print(
            f"All {total_planned} planned runs are already complete in {output_path}.",
            flush=True,
        )
        return []

    commit_sha = resolve_git_commit()
    suite_start_time = time.monotonic()
    executed_records: list[BenchmarkRecord] = []
    for run_index, (instance, algorithm, seed) in enumerate(pending_runs, start=1):
        print(
            f"[{run_index}/{total_pending}] {instance.name} | {algorithm.name} | seed={seed} ... ",
            end="",
            flush=True,
        )
        record = run_benchmark_run(
            instance,
            algorithm,
            base_seed=seed,
            run_config=run_config,
            output_path=output_path,
            git_commit=commit_sha,
        )
        print(_format_run_completion(record), flush=True)
        executed_records.append(record)

    total_elapsed = time.monotonic() - suite_start_time
    print(
        f"Completed {total_pending}/{total_pending} runs in {total_elapsed:.2f}s -> {output_path}",
        flush=True,
    )
    return executed_records


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning POSIX exit code 0 on success or 2 on validation errors."""
    try:
        run_cli(argv)
    except ValueError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    return 0
