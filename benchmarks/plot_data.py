"""Pure-Python anytime trace alignment and grouped plot-data builder for CETP benchmarks."""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from benchmarks.store import BenchmarkRecord
from benchmarks.tables import (
    BaselineReference,
    SummaryRow,
    aggregate_benchmark_records,
    finite_float,
)

_MIN_LOG_TIME_SECONDS = 1e-6


@dataclass(frozen=True, slots=True)
class TracePoint:
    """Single incumbent penalty timestamp along a seed's Stage-1 search trajectory."""

    elapsed_seconds: float
    penalty: float


@dataclass(frozen=True, slots=True)
class ConvergenceCurve:
    """Aggregated anytime Stage-1 penalty mean and std deviation over shared wall-clock time."""

    instance_name: str
    series_label: str | None
    algorithm_name: str
    times: tuple[float, ...]
    means: tuple[float, ...]
    standard_deviations: tuple[float, ...]
    active_feasible_counts: tuple[int, ...]
    total_runs: int


@dataclass(frozen=True, slots=True)
class DistributionGroup:
    """Final feasible Stage-1 penalty distribution across seeds for one benchmark group."""

    instance_name: str
    series_label: str | None
    algorithm_name: str
    feasible_penalties: tuple[float, ...]
    total_runs: int


@dataclass(frozen=True, slots=True)
class InstancePlotData:
    """Complete Stage-1 and Stage-2 plot inputs for a single benchmark instance."""

    instance_name: str
    has_series_labels: bool
    convergence_curves: tuple[ConvergenceCurve, ...]
    distributions: tuple[DistributionGroup, ...]
    summary_rows: tuple[SummaryRow, ...]
    baselines: tuple[BaselineReference, ...]


def _normalize_monotonic_trace(raw_points: Sequence[TracePoint]) -> tuple[TracePoint, ...]:
    if not raw_points:
        return ()
    ordered = sorted(raw_points, key=lambda point: (point.elapsed_seconds, point.penalty))
    deduplicated: list[TracePoint] = []
    for point in ordered:
        clamped_time = max(0.0, point.elapsed_seconds)
        if not deduplicated or clamped_time > deduplicated[-1].elapsed_seconds:
            deduplicated.append(TracePoint(elapsed_seconds=clamped_time, penalty=point.penalty))
        elif point.penalty < deduplicated[-1].penalty:
            deduplicated[-1] = TracePoint(elapsed_seconds=clamped_time, penalty=point.penalty)

    monotonic: list[TracePoint] = []
    best_penalty = math.inf
    for point in deduplicated:
        if point.penalty < best_penalty:
            best_penalty = point.penalty
            monotonic.append(point)
    return tuple(monotonic)


def extract_seed_trace(record: BenchmarkRecord) -> tuple[TracePoint, ...]:
    """Extract a monotonic non-increasing Stage-1 incumbent trace from a feasible record."""
    stage_1 = record.stage_1
    final_penalty = finite_float(stage_1.get("penalty"))
    if not bool(stage_1.get("found")) or final_penalty is None:
        return ()

    points: list[TracePoint] = []
    raw_history = stage_1.get("history")
    if isinstance(raw_history, list):
        for entry in raw_history:
            if not isinstance(entry, Mapping):
                continue
            elapsed = finite_float(entry.get("elapsed_seconds"))
            penalty = finite_float(entry.get("penalty"))
            if elapsed is not None and penalty is not None:
                points.append(TracePoint(elapsed_seconds=max(0.0, elapsed), penalty=penalty))

    normalized = list(_normalize_monotonic_trace(points))
    raw_final_time = finite_float(stage_1.get("elapsed_seconds"))
    final_time = max(0.0, raw_final_time) if raw_final_time is not None else 0.0

    if not normalized:
        return (TracePoint(elapsed_seconds=final_time, penalty=final_penalty),)
    if final_penalty < normalized[-1].penalty:
        terminal_time = max(final_time, normalized[-1].elapsed_seconds)
        normalized.append(TracePoint(elapsed_seconds=terminal_time, penalty=final_penalty))
        return _normalize_monotonic_trace(normalized)
    return tuple(normalized)


def evaluate_step_trace(
    trace: Sequence[TracePoint],
    grid_times: Sequence[float],
) -> tuple[float | None, ...]:
    """Evaluate a sorted step trace via right-continuous piecewise-constant interpolation."""
    if not trace:
        return tuple(None for _ in grid_times)

    evaluated: list[float | None] = []
    trace_index = -1
    for query_time in grid_times:
        while trace_index + 1 < len(trace) and trace[trace_index + 1].elapsed_seconds <= query_time:
            trace_index += 1
        evaluated.append(trace[trace_index].penalty if trace_index >= 0 else None)
    return tuple(evaluated)


def _clamp_trace_for_log_axis(
    trace: Sequence[TracePoint],
    minimum_positive_time: float,
) -> tuple[TracePoint, ...]:
    if not trace:
        return ()
    clamped = [
        TracePoint(
            elapsed_seconds=max(minimum_positive_time, point.elapsed_seconds),
            penalty=point.penalty,
        )
        for point in trace
    ]
    return _normalize_monotonic_trace(clamped)


def _build_time_grid(
    traces_by_group: Sequence[Sequence[tuple[TracePoint, ...]]],
    maximum_time_input: float,
    *,
    log_x: bool,
    grid_size: int,
) -> tuple[float, tuple[float, ...]]:
    effective_maximum_time = max(maximum_time_input, _MIN_LOG_TIME_SECONDS if log_x else 0.0)
    if effective_maximum_time <= 0.0:
        effective_maximum_time = 1.0

    if not log_x:
        step = effective_maximum_time / float(max(grid_size - 1, 1))
        grid_points = {round(step * index, 12) for index in range(grid_size)}
        grid_points.add(0.0)
        grid_points.add(effective_maximum_time)
        for seed_traces in traces_by_group:
            for trace in seed_traces:
                for point in trace:
                    grid_points.add(point.elapsed_seconds)
        return 0.0, tuple(sorted(grid_points))

    positive_times = [
        point.elapsed_seconds
        for seed_traces in traces_by_group
        for trace in seed_traces
        for point in trace
        if point.elapsed_seconds > 0.0
    ]
    fallback_floor = max(effective_maximum_time * 1e-4, 1e-4)
    minimum_positive = (
        min(fallback_floor, min(positive_times)) if positive_times else fallback_floor
    )
    minimum_positive = max(_MIN_LOG_TIME_SECONDS, min(minimum_positive, effective_maximum_time))

    log_start = math.log10(minimum_positive)
    log_end = math.log10(effective_maximum_time)
    count = max(grid_size, 2)
    grid_points = {
        10.0 ** (log_start + (log_end - log_start) * index / float(count - 1))
        for index in range(count)
    }
    grid_points.add(minimum_positive)
    grid_points.add(effective_maximum_time)
    for seed_traces in traces_by_group:
        for trace in seed_traces:
            for point in trace:
                grid_points.add(max(minimum_positive, point.elapsed_seconds))
    return minimum_positive, tuple(sorted(grid_points))


def build_plot_data(
    records: Sequence[BenchmarkRecord] | Sequence[tuple[str | None, BenchmarkRecord]],
    *,
    algorithms: Sequence[str] | None = None,
    log_x: bool = False,
    grid_size: int = 200,
) -> tuple[InstancePlotData, ...]:
    """Aggregate saved benchmark records into anytime curves, distributions, and summaries."""
    if grid_size < 2:
        raise ValueError(f"grid_size must be at least 2, got {grid_size}")

    summary_table = aggregate_benchmark_records(records, algorithms=algorithms)

    normalized_records: list[tuple[str | None, BenchmarkRecord]] = [
        entry if isinstance(entry, tuple) else (None, entry) for entry in records
    ]
    grouped_records: dict[tuple[str, str | None, str], list[BenchmarkRecord]] = {}
    for series_label, record in normalized_records:
        algorithm_name = str(record.algorithm["name"])
        group_key = (record.instance_name, series_label, algorithm_name)
        grouped_records.setdefault(group_key, []).append(record)

    instance_names: list[str] = []
    seen_instances: set[str] = set()
    for row in summary_table.rows:
        if row.instance_name not in seen_instances:
            seen_instances.add(row.instance_name)
            instance_names.append(row.instance_name)

    instance_bundles: list[InstancePlotData] = []
    for instance_name in instance_names:
        instance_rows = tuple(
            row for row in summary_table.rows if row.instance_name == instance_name
        )
        instance_baselines = tuple(
            baseline
            for baseline in summary_table.baselines
            if baseline.instance_name == instance_name
        )

        group_traces: list[list[tuple[TracePoint, ...]]] = []
        group_penalties: list[tuple[float, ...]] = []
        maximum_time = 0.0

        for row in instance_rows:
            matching_records = grouped_records[
                (row.instance_name, row.series_label, row.algorithm_name)
            ]
            seed_traces: list[tuple[TracePoint, ...]] = []
            feasible_penalties: list[float] = []
            for record in matching_records:
                elapsed = finite_float(record.stage_1.get("elapsed_seconds"))
                if elapsed is not None and elapsed > maximum_time:
                    maximum_time = elapsed
                trace = extract_seed_trace(record)
                if trace:
                    seed_traces.append(trace)
                    if trace[-1].elapsed_seconds > maximum_time:
                        maximum_time = trace[-1].elapsed_seconds
                final_penalty = finite_float(record.stage_1.get("penalty"))
                if bool(record.stage_1.get("found")) and final_penalty is not None:
                    feasible_penalties.append(final_penalty)
            group_traces.append(seed_traces)
            group_penalties.append(tuple(feasible_penalties))

        minimum_positive_time, time_grid = _build_time_grid(
            group_traces, maximum_time, log_x=log_x, grid_size=grid_size
        )

        convergence_curves: list[ConvergenceCurve] = []
        distributions: list[DistributionGroup] = []
        for row, raw_traces, penalties in zip(
            instance_rows, group_traces, group_penalties, strict=True
        ):
            prepared_traces = (
                [_clamp_trace_for_log_axis(trace, minimum_positive_time) for trace in raw_traces]
                if log_x
                else raw_traces
            )
            evaluated_traces = [
                evaluate_step_trace(trace, time_grid) for trace in prepared_traces if trace
            ]

            active_times: list[float] = []
            curve_means: list[float] = []
            curve_standard_deviations: list[float] = []
            active_counts: list[int] = []
            if evaluated_traces:
                for time_index, query_time in enumerate(time_grid):
                    active_values = [
                        trace_values[time_index]
                        for trace_values in evaluated_traces
                        if trace_values[time_index] is not None
                    ]
                    resolved_values = [value for value in active_values if value is not None]
                    if not resolved_values:
                        continue
                    active_times.append(query_time)
                    curve_means.append(statistics.fmean(resolved_values))
                    curve_standard_deviations.append(
                        statistics.stdev(resolved_values) if len(resolved_values) >= 2 else 0.0
                    )
                    active_counts.append(len(resolved_values))

            convergence_curves.append(
                ConvergenceCurve(
                    instance_name=row.instance_name,
                    series_label=row.series_label,
                    algorithm_name=row.algorithm_name,
                    times=tuple(active_times),
                    means=tuple(curve_means),
                    standard_deviations=tuple(curve_standard_deviations),
                    active_feasible_counts=tuple(active_counts),
                    total_runs=row.total_runs,
                )
            )
            distributions.append(
                DistributionGroup(
                    instance_name=row.instance_name,
                    series_label=row.series_label,
                    algorithm_name=row.algorithm_name,
                    feasible_penalties=penalties,
                    total_runs=row.total_runs,
                )
            )

        instance_bundles.append(
            InstancePlotData(
                instance_name=instance_name,
                has_series_labels=summary_table.has_series_labels,
                convergence_curves=tuple(convergence_curves),
                distributions=tuple(distributions),
                summary_rows=instance_rows,
                baselines=instance_baselines,
            )
        )

    return tuple(instance_bundles)


__all__ = [
    "ConvergenceCurve",
    "DistributionGroup",
    "InstancePlotData",
    "TracePoint",
    "build_plot_data",
    "evaluate_step_trace",
    "extract_seed_trace",
]
