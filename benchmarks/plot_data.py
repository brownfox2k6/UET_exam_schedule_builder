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

_MINIMUM_LOG_TIME_SECONDS = 1e-6


@dataclass(frozen=True, slots=True)
class TracePoint:
    """Single incumbent penalty timestamp along a seed's Stage-1 search trajectory."""

    elapsed_seconds: float
    penalty: float


@dataclass(frozen=True, slots=True)
class _PlotSeriesIdentity:
    """Shared identity fields for one (instance, optional series, algorithm) group."""

    instance_name: str
    series_label: str | None
    algorithm_name: str


@dataclass(frozen=True, slots=True)
class ConvergenceCurve(_PlotSeriesIdentity):
    """Aggregated anytime Stage-1 penalty mean and std deviation over shared wall-clock time."""

    times: tuple[float, ...]
    means: tuple[float, ...]
    standard_deviations: tuple[float, ...]
    active_feasible_counts: tuple[int, ...]
    total_runs: int


@dataclass(frozen=True, slots=True)
class DistributionGroup(_PlotSeriesIdentity):
    """Final feasible Stage-1 penalty distribution across seeds for one benchmark group."""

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
    if not bool(stage_1.get("is_found")) or final_penalty is None:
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
    extra_timestamps: Sequence[float] = (),
) -> tuple[float, tuple[float, ...]]:
    effective_maximum_time = max(maximum_time_input, _MINIMUM_LOG_TIME_SECONDS if log_x else 0.0)
    if effective_maximum_time <= 0.0:
        effective_maximum_time = 1.0

    if not log_x:
        floor_time = 0.0
        step = effective_maximum_time / float(max(grid_size - 1, 1))
        grid_points = {round(step * index, 12) for index in range(grid_size)}
    else:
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
        floor_time = max(_MINIMUM_LOG_TIME_SECONDS, min(minimum_positive, effective_maximum_time))
        log_start = math.log10(floor_time)
        log_end = math.log10(effective_maximum_time)
        count = max(grid_size, 2)
        grid_points = {
            10.0 ** (log_start + (log_end - log_start) * index / float(count - 1))
            for index in range(count)
        }

    grid_points.add(floor_time)
    grid_points.add(effective_maximum_time)
    for timestamp in extra_timestamps:
        if math.isfinite(timestamp) and timestamp >= 0.0:
            grid_points.add(max(floor_time, min(effective_maximum_time, timestamp)))
    for seed_traces in traces_by_group:
        for trace in seed_traces:
            for point in trace:
                grid_points.add(max(floor_time, point.elapsed_seconds))
    return floor_time, tuple(sorted(grid_points))


def _collect_group_traces_and_penalties(
    matching_records: Sequence[BenchmarkRecord],
) -> tuple[list[tuple[TracePoint, ...]], tuple[float, ...], float, float | None]:
    seed_traces: list[tuple[TracePoint, ...]] = []
    feasible_penalties: list[float] = []
    observed_maximum_time = 0.0
    group_time_limit: float | None = None

    for record in matching_records:
        budget_limit = finite_float(record.budget.get("stage_1_time_limit"))
        if budget_limit is not None and budget_limit > 0.0:
            group_time_limit = budget_limit

        elapsed = finite_float(record.stage_1.get("elapsed_seconds"))
        if elapsed is not None and elapsed > observed_maximum_time:
            observed_maximum_time = elapsed

        trace = extract_seed_trace(record)
        if trace:
            seed_traces.append(trace)
            if trace[-1].elapsed_seconds > observed_maximum_time:
                observed_maximum_time = trace[-1].elapsed_seconds

        final_penalty = finite_float(record.stage_1.get("penalty"))
        if bool(record.stage_1.get("is_found")) and final_penalty is not None:
            feasible_penalties.append(final_penalty)

    return seed_traces, tuple(feasible_penalties), observed_maximum_time, group_time_limit


def _compute_series_horizons(
    series_observed_maximum_times: Mapping[str | None, float],
    series_time_limits: Mapping[str | None, float | None],
    global_maximum_time: float,
) -> dict[str | None, float]:
    series_horizons: dict[str | None, float] = {}
    for series_label, observed_maximum in series_observed_maximum_times.items():
        series_time_limit = series_time_limits.get(series_label)
        if series_time_limit is not None and series_time_limit > 0.0:
            series_horizons[series_label] = min(
                global_maximum_time, max(observed_maximum, series_time_limit)
            )
        else:
            series_horizons[series_label] = observed_maximum
    return series_horizons


def _build_convergence_curve(
    row: SummaryRow,
    raw_traces: Sequence[tuple[TracePoint, ...]],
    *,
    time_grid: Sequence[float],
    minimum_positive_time: float,
    series_horizon: float,
    log_x: bool,
) -> ConvergenceCurve:
    prepared_traces = (
        [_clamp_trace_for_log_axis(trace, minimum_positive_time) for trace in raw_traces]
        if log_x
        else raw_traces
    )
    evaluated_traces = [evaluate_step_trace(trace, time_grid) for trace in prepared_traces if trace]
    curve_horizon = max(minimum_positive_time, series_horizon) if log_x else series_horizon

    active_times: list[float] = []
    curve_means: list[float] = []
    curve_standard_deviations: list[float] = []
    active_counts: list[int] = []
    if evaluated_traces:
        for time_index, query_time in enumerate(time_grid):
            if query_time > curve_horizon:
                break
            resolved_values = [
                value
                for trace_values in evaluated_traces
                if (value := trace_values[time_index]) is not None
            ]
            if not resolved_values:
                continue
            active_times.append(query_time)
            curve_means.append(statistics.fmean(resolved_values))
            curve_standard_deviations.append(
                statistics.stdev(resolved_values) if len(resolved_values) >= 2 else 0.0
            )
            active_counts.append(len(resolved_values))

    return ConvergenceCurve(
        instance_name=row.instance_name,
        series_label=row.series_label,
        algorithm_name=row.algorithm_name,
        times=tuple(active_times),
        means=tuple(curve_means),
        standard_deviations=tuple(curve_standard_deviations),
        active_feasible_counts=tuple(active_counts),
        total_runs=row.total_runs,
    )


def _build_instance_plot_data(
    instance_name: str,
    instance_rows: tuple[SummaryRow, ...],
    instance_baselines: tuple[BaselineReference, ...],
    grouped_records: Mapping[_PlotSeriesIdentity, list[BenchmarkRecord]],
    *,
    has_series_labels: bool,
    log_x: bool,
    grid_size: int,
) -> InstancePlotData:
    group_traces: list[list[tuple[TracePoint, ...]]] = []
    group_penalties: list[tuple[float, ...]] = []
    series_observed_maximum_times: dict[str | None, float] = {}
    series_time_limits: dict[str | None, float | None] = {}

    for row in instance_rows:
        matching_records = grouped_records[
            _PlotSeriesIdentity(
                instance_name=row.instance_name,
                series_label=row.series_label,
                algorithm_name=row.algorithm_name,
            )
        ]
        seed_traces, feasible_penalties, group_maximum_time, group_time_limit = (
            _collect_group_traces_and_penalties(matching_records)
        )
        previous_series_maximum = series_observed_maximum_times.get(row.series_label, 0.0)
        series_observed_maximum_times[row.series_label] = max(
            previous_series_maximum, group_maximum_time
        )
        if group_time_limit is not None:
            series_time_limits[row.series_label] = group_time_limit
        else:
            series_time_limits.setdefault(row.series_label, None)
        group_traces.append(seed_traces)
        group_penalties.append(feasible_penalties)

    global_maximum_time = max(series_observed_maximum_times.values(), default=0.0)
    series_horizons = _compute_series_horizons(
        series_observed_maximum_times, series_time_limits, global_maximum_time
    )
    minimum_positive_time, time_grid = _build_time_grid(
        group_traces,
        global_maximum_time,
        log_x=log_x,
        grid_size=grid_size,
        extra_timestamps=tuple(series_horizons.values()),
    )

    convergence_curves: list[ConvergenceCurve] = []
    distributions: list[DistributionGroup] = []
    for row, raw_traces, penalties in zip(
        instance_rows, group_traces, group_penalties, strict=True
    ):
        convergence_curves.append(
            _build_convergence_curve(
                row,
                raw_traces,
                time_grid=time_grid,
                minimum_positive_time=minimum_positive_time,
                series_horizon=series_horizons[row.series_label],
                log_x=log_x,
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

    return InstancePlotData(
        instance_name=instance_name,
        has_series_labels=has_series_labels,
        convergence_curves=tuple(convergence_curves),
        distributions=tuple(distributions),
        summary_rows=instance_rows,
        baselines=instance_baselines,
    )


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

    grouped_records: dict[_PlotSeriesIdentity, list[BenchmarkRecord]] = {}
    for entry in records:
        series_label, record = entry if isinstance(entry, tuple) else (None, entry)
        group_identity = _PlotSeriesIdentity(
            instance_name=record.instance_name,
            series_label=series_label,
            algorithm_name=str(record.algorithm["name"]),
        )
        grouped_records.setdefault(group_identity, []).append(record)

    instance_names = list(dict.fromkeys(row.instance_name for row in summary_table.rows))
    return tuple(
        _build_instance_plot_data(
            instance_name,
            tuple(row for row in summary_table.rows if row.instance_name == instance_name),
            tuple(
                baseline
                for baseline in summary_table.baselines
                if baseline.instance_name == instance_name
            ),
            grouped_records,
            has_series_labels=summary_table.has_series_labels,
            log_x=log_x,
            grid_size=grid_size,
        )
        for instance_name in instance_names
    )


__all__ = [
    "ConvergenceCurve",
    "DistributionGroup",
    "InstancePlotData",
    "TracePoint",
    "build_plot_data",
    "evaluate_step_trace",
    "extract_seed_trace",
]
