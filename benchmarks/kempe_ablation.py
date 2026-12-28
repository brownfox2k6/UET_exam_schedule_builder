"""Paired Kempe-chain ablation aggregation, exact Wilcoxon test, and table rendering."""

from __future__ import annotations

import csv
import io
import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass

from scipy.stats import wilcoxon

from benchmarks.store import BenchmarkRecord
from benchmarks.table_renderers import (
    ExportFormat,
    LatexTableOptions,
    escape_latex,
    render_for_export_format,
)

_ZERO_DIFFERENCE_TOLERANCE = 1e-12
_DEFAULT_ALPHA = 0.05


@dataclass(frozen=True, slots=True)
class _KempePairSpecification:
    base_algorithm: str
    no_kempe_name: str
    with_kempe_name: str


_KEMPE_PAIR_SPECIFICATIONS: tuple[_KempePairSpecification, ...] = (
    _KempePairSpecification(
        base_algorithm="DSATUR+LS",
        no_kempe_name="DSATUR+LS (no Kempe)",
        with_kempe_name="DSATUR+LS (with Kempe)",
    ),
    _KempePairSpecification(
        base_algorithm="DSATUR+SA",
        no_kempe_name="DSATUR+SA (no Kempe)",
        with_kempe_name="DSATUR+SA (with Kempe)",
    ),
)


@dataclass(frozen=True, slots=True)
class WilcoxonTestResult:
    """Two-sided paired Wilcoxon signed-rank test result."""

    statistic: float
    p_value: float
    nonzero_pairs: int


@dataclass(frozen=True, slots=True)
class KempeAblationRow:
    """Paired statistical comparison between no-Kempe and with-Kempe variants."""

    instance_name: str
    algorithm_name: str
    paired_seeds: int
    no_kempe_mean: float
    no_kempe_standard_deviation: float
    no_kempe_median: float
    with_kempe_mean: float
    with_kempe_standard_deviation: float
    with_kempe_median: float
    delta_percent: float | None
    wilcoxon_statistic: float
    p_value: float
    is_significant: bool


@dataclass(frozen=True, slots=True)
class KempeAblationTable:
    """Aggregated 2x2 Kempe-chain ablation comparison table."""

    rows: tuple[KempeAblationRow, ...]
    alpha: float = _DEFAULT_ALPHA


def wilcoxon_signed_rank_test(
    baseline_values: Sequence[float],
    treatment_values: Sequence[float],
) -> WilcoxonTestResult:
    """Run a two-sided paired Wilcoxon signed-rank test via ``scipy.stats.wilcoxon``."""
    if len(baseline_values) != len(treatment_values):
        raise ValueError(
            "Paired Wilcoxon test requires equal-length sequences "
            f"(got {len(baseline_values)} and {len(treatment_values)})"
        )
    if not baseline_values:
        raise ValueError("Paired Wilcoxon test requires at least one observation pair")

    differences: list[float] = []
    for baseline, treatment in zip(baseline_values, treatment_values, strict=True):
        if not (math.isfinite(baseline) and math.isfinite(treatment)):
            raise ValueError("Paired Wilcoxon test requires finite numeric observations")
        delta = treatment - baseline
        if abs(delta) > _ZERO_DIFFERENCE_TOLERANCE:
            differences.append(delta)

    nonzero_count = len(differences)
    if nonzero_count == 0:
        return WilcoxonTestResult(statistic=0.0, p_value=1.0, nonzero_pairs=0)

    result = wilcoxon(
        differences,
        zero_method="wilcox",
        alternative="two-sided",
        method="auto",
    )
    return WilcoxonTestResult(
        statistic=float(result.statistic),
        p_value=float(result.pvalue),
        nonzero_pairs=nonzero_count,
    )


def _extract_feasible_penalty(record: BenchmarkRecord) -> float | None:
    if not record.stage_1.get("is_found"):
        return None
    raw_penalty = record.stage_1.get("penalty")
    if raw_penalty is None or isinstance(raw_penalty, bool):
        return None
    penalty = float(raw_penalty)
    return penalty if math.isfinite(penalty) else None


def build_kempe_ablation_table(
    records: Sequence[BenchmarkRecord],
    *,
    algorithms: Sequence[str] | None = None,
    alpha: float = _DEFAULT_ALPHA,
) -> KempeAblationTable:
    """Aggregate paired Kempe-chain ablation records and compute Wilcoxon p-values."""
    if not math.isfinite(alpha) or not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be finite and in (0, 1) (got {alpha!r})")
    if not records:
        raise ValueError("Cannot build Kempe ablation table from empty benchmark records")

    penalties_by_key: dict[tuple[str, str], dict[int, float]] = {}
    instance_names: list[str] = []
    seen_instances: set[str] = set()
    for record in records:
        if record.instance_name not in seen_instances:
            seen_instances.add(record.instance_name)
            instance_names.append(record.instance_name)
        penalty = _extract_feasible_penalty(record)
        if penalty is None:
            continue
        algorithm_name = str(record.algorithm["name"])
        bucket = penalties_by_key.setdefault((record.instance_name, algorithm_name), {})
        bucket[record.base_seed] = penalty

    selected_algorithms = (
        {
            piece.strip()
            for raw_value in algorithms
            for piece in raw_value.split(",")
            if piece.strip()
        }
        if algorithms is not None
        else None
    )

    rows: list[KempeAblationRow] = []
    for instance_name in instance_names:
        for specification in _KEMPE_PAIR_SPECIFICATIONS:
            if (
                selected_algorithms is not None
                and specification.base_algorithm not in selected_algorithms
            ):
                continue
            no_kempe_map = penalties_by_key.get((instance_name, specification.no_kempe_name), {})
            with_kempe_map = penalties_by_key.get(
                (instance_name, specification.with_kempe_name), {}
            )
            shared_seeds = sorted(set(no_kempe_map) & set(with_kempe_map))
            if not shared_seeds:
                continue

            no_kempe_values = [no_kempe_map[seed] for seed in shared_seeds]
            with_kempe_values = [with_kempe_map[seed] for seed in shared_seeds]
            wilcoxon = wilcoxon_signed_rank_test(no_kempe_values, with_kempe_values)

            no_kempe_mean = statistics.fmean(no_kempe_values)
            with_kempe_mean = statistics.fmean(with_kempe_values)
            no_kempe_standard_deviation = (
                statistics.stdev(no_kempe_values) if len(no_kempe_values) > 1 else 0.0
            )
            with_kempe_standard_deviation = (
                statistics.stdev(with_kempe_values) if len(with_kempe_values) > 1 else 0.0
            )
            delta_percent = (
                ((with_kempe_mean - no_kempe_mean) / no_kempe_mean) * 100.0
                if abs(no_kempe_mean) > _ZERO_DIFFERENCE_TOLERANCE
                else None
            )
            rows.append(
                KempeAblationRow(
                    instance_name=instance_name,
                    algorithm_name=specification.base_algorithm,
                    paired_seeds=len(shared_seeds),
                    no_kempe_mean=no_kempe_mean,
                    no_kempe_standard_deviation=no_kempe_standard_deviation,
                    no_kempe_median=statistics.median(no_kempe_values),
                    with_kempe_mean=with_kempe_mean,
                    with_kempe_standard_deviation=with_kempe_standard_deviation,
                    with_kempe_median=statistics.median(with_kempe_values),
                    delta_percent=delta_percent,
                    wilcoxon_statistic=wilcoxon.statistic,
                    p_value=wilcoxon.p_value,
                    is_significant=wilcoxon.p_value < alpha,
                )
            )

    if not rows:
        raise ValueError(
            "No paired Kempe-ablation records found; expected matching seeds for "
            "'(no Kempe)' and '(with Kempe)' variants of DSATUR+LS and/or DSATUR+SA"
        )
    return KempeAblationTable(rows=tuple(rows), alpha=alpha)


def _format_p_value(p_value: float) -> str:
    if p_value < 0.0001:
        return "< 0.0001"
    return f"{p_value:.4f}"


def _format_delta(delta_percent: float | None, *, latex: bool) -> str:
    if delta_percent is None:
        return "--"
    raw = f"{delta_percent:+.2f}%"
    return escape_latex(raw) if latex else raw


def render_kempe_ablation_markdown(table: KempeAblationTable) -> str:
    """Render a Kempe-chain ablation comparison table as GitHub-flavored Markdown."""
    headers = (
        "Instance",
        "Algorithm",
        "Pairs",
        "No Kempe (0.5/0.5/0.0)",
        "With Kempe (0.7/0.15/0.15)",
        "Delta (%)",
        "Wilcoxon W",
        "p-value",
        f"Sig. (a={table.alpha:g})",
    )
    lines = [
        "| " + " | ".join(headers) + " |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in table.rows:
        cells = (
            row.instance_name,
            row.algorithm_name,
            str(row.paired_seeds),
            f"{row.no_kempe_mean:.2f} ± {row.no_kempe_standard_deviation:.2f}",
            f"{row.with_kempe_mean:.2f} ± {row.with_kempe_standard_deviation:.2f}",
            _format_delta(row.delta_percent, latex=False),
            f"{row.wilcoxon_statistic:.1f}",
            _format_p_value(row.p_value),
            "Yes" if row.is_significant else "No",
        )
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def render_kempe_ablation_csv(table: KempeAblationTable) -> str:
    """Render a Kempe-chain ablation comparison table as RFC 4180 CSV."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(
        [
            "instance_name",
            "algorithm_name",
            "paired_seeds",
            "no_kempe_mean",
            "no_kempe_standard_deviation",
            "no_kempe_median",
            "with_kempe_mean",
            "with_kempe_standard_deviation",
            "with_kempe_median",
            "delta_percent",
            "wilcoxon_statistic",
            "p_value",
            "is_significant",
        ]
    )
    for row in table.rows:
        writer.writerow(
            [
                row.instance_name,
                row.algorithm_name,
                row.paired_seeds,
                f"{row.no_kempe_mean:.6f}",
                f"{row.no_kempe_standard_deviation:.6f}",
                f"{row.no_kempe_median:.6f}",
                f"{row.with_kempe_mean:.6f}",
                f"{row.with_kempe_standard_deviation:.6f}",
                f"{row.with_kempe_median:.6f}",
                "" if row.delta_percent is None else f"{row.delta_percent:.6f}",
                f"{row.wilcoxon_statistic:.2f}",
                f"{row.p_value:.6f}",
                str(row.is_significant).lower(),
            ]
        )
    return buffer.getvalue()


def render_kempe_ablation_latex(
    table: KempeAblationTable,
    *,
    options: LatexTableOptions | None = None,
) -> str:
    """Render a Kempe-chain ablation comparison table as LaTeX booktabs."""
    latex_options = options or LatexTableOptions()
    lines = [r"\begin{table}[htbp]", r"\centering"]
    if latex_options.caption is not None:
        lines.append(rf"\caption{{{escape_latex(latex_options.caption)}}}")
    if latex_options.label is not None:
        lines.append(rf"\label{{{latex_options.label}}}")
    lines.extend(
        [
            r"\begin{tabular}{llrrrrrrl}",
            r"\toprule",
            (
                r"Instance & Algorithm & Pairs & No Kempe (Mean $\pm$ Std) & "
                r"With Kempe (Mean $\pm$ Std) & Delta (\%) & $W$ & $p$-value & "
                rf"Sig. ($\alpha={table.alpha:g}$) \\"
            ),
            r"\midrule",
        ]
    )
    for row in table.rows:
        p_value_text = _format_p_value(row.p_value)
        p_value_cell = (
            rf"\textbf{{{escape_latex(p_value_text)}}}"
            if row.is_significant
            else escape_latex(p_value_text)
        )
        cells = (
            escape_latex(row.instance_name),
            escape_latex(row.algorithm_name),
            str(row.paired_seeds),
            rf"{row.no_kempe_mean:.2f} $\pm$ {row.no_kempe_standard_deviation:.2f}",
            rf"{row.with_kempe_mean:.2f} $\pm$ {row.with_kempe_standard_deviation:.2f}",
            _format_delta(row.delta_percent, latex=True),
            f"{row.wilcoxon_statistic:.1f}",
            p_value_cell,
            "Yes" if row.is_significant else "No",
        )
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def render_kempe_ablation_for_format(
    table: KempeAblationTable,
    export_format: ExportFormat,
    *,
    latex_options: LatexTableOptions | None = None,
) -> str:
    """Render a Kempe-chain ablation comparison table in Markdown, CSV, or LaTeX."""
    return render_for_export_format(
        export_format,
        render_markdown=lambda: render_kempe_ablation_markdown(table),
        render_csv=lambda: render_kempe_ablation_csv(table),
        render_latex=lambda: render_kempe_ablation_latex(table, options=latex_options),
    )


__all__ = [
    "KempeAblationRow",
    "KempeAblationTable",
    "WilcoxonTestResult",
    "build_kempe_ablation_table",
    "render_kempe_ablation_csv",
    "render_kempe_ablation_for_format",
    "render_kempe_ablation_latex",
    "render_kempe_ablation_markdown",
    "wilcoxon_signed_rank_test",
]
