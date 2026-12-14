"""Benchmark dataset adapters, synthetic generators, execution engine, store, and CLI for CETP."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from benchmarks.catalog import (
        DEFAULT_HYBRID_STAGE_1A_TIME_FRACTION,
        STANDARD_ALGORITHM_NAMES,
        AlgorithmConfig,
        build_standard_algorithms,
        select_standard_algorithms,
    )
    from benchmarks.cli import (
        BENCHMARK_PRESETS,
        BenchmarkPreset,
        PresetName,
        build_argument_parser,
        get_benchmark_preset,
        main,
        run_cli,
    )
    from benchmarks.resume import ExpectedResumeConfig, ResumeState, RunKey
    from benchmarks.runner import (
        BenchmarkInstance,
        BenchmarkRunConfig,
        BenchmarkSuiteEvent,
        RunCompletedEvent,
        RunStartedEvent,
        SuiteCompletedEvent,
        SuitePreparedEvent,
        SuiteProgressCallback,
        resolve_git_commit,
        run_benchmark_run,
        run_benchmark_suite,
    )
    from benchmarks.store import (
        DEFAULT_RESULTS_DIRECTORY,
        BenchmarkRecord,
        BenchmarkStore,
        StoredBenchmarkRecord,
        TailRepairResult,
    )
    from benchmarks.synthetic import (
        SYNTHETIC_TIERS,
        SyntheticGeneratorConfig,
        SyntheticInstance,
        SyntheticInstanceMetadata,
        SyntheticTier,
        generate_synthetic_instance,
        get_synthetic_tier_config,
    )
    from benchmarks.table_renderers import (
        ExportFormat,
        LatexTableOptions,
        escape_latex,
        render_csv_table,
        render_latex_table,
        render_markdown_table,
    )
    from benchmarks.tables import (
        BaselineReference,
        BenchmarkSummaryTable,
        SummaryRow,
        TableInput,
        aggregate_benchmark_records,
        build_tables_argument_parser,
        load_labeled_records,
        parse_input_specification,
        run_tables_cli,
    )
    from benchmarks.uet_dataset import (
        DEFAULT_UET_DATASET_DIRECTORY,
        ExamGrouping,
        OfficialBaseline,
        SectionRecord,
        UetDataset,
        UetDatasetMetadata,
        evaluate_official_baseline,
        load_uet_dataset,
    )

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "DEFAULT_HYBRID_STAGE_1A_TIME_FRACTION": (
        "benchmarks.catalog",
        "DEFAULT_HYBRID_STAGE_1A_TIME_FRACTION",
    ),
    "STANDARD_ALGORITHM_NAMES": ("benchmarks.catalog", "STANDARD_ALGORITHM_NAMES"),
    "AlgorithmConfig": ("benchmarks.catalog", "AlgorithmConfig"),
    "build_standard_algorithms": ("benchmarks.catalog", "build_standard_algorithms"),
    "select_standard_algorithms": ("benchmarks.catalog", "select_standard_algorithms"),
    "BENCHMARK_PRESETS": ("benchmarks.cli", "BENCHMARK_PRESETS"),
    "BenchmarkPreset": ("benchmarks.cli", "BenchmarkPreset"),
    "PresetName": ("benchmarks.cli", "PresetName"),
    "build_argument_parser": ("benchmarks.cli", "build_argument_parser"),
    "get_benchmark_preset": ("benchmarks.cli", "get_benchmark_preset"),
    "main": ("benchmarks.cli", "main"),
    "run_cli": ("benchmarks.cli", "run_cli"),
    "ExpectedResumeConfig": ("benchmarks.resume", "ExpectedResumeConfig"),
    "ResumeState": ("benchmarks.resume", "ResumeState"),
    "RunKey": ("benchmarks.resume", "RunKey"),
    "BenchmarkInstance": ("benchmarks.runner", "BenchmarkInstance"),
    "BenchmarkRunConfig": ("benchmarks.runner", "BenchmarkRunConfig"),
    "BenchmarkSuiteEvent": ("benchmarks.runner", "BenchmarkSuiteEvent"),
    "RunCompletedEvent": ("benchmarks.runner", "RunCompletedEvent"),
    "RunStartedEvent": ("benchmarks.runner", "RunStartedEvent"),
    "SuiteCompletedEvent": ("benchmarks.runner", "SuiteCompletedEvent"),
    "SuitePreparedEvent": ("benchmarks.runner", "SuitePreparedEvent"),
    "SuiteProgressCallback": ("benchmarks.runner", "SuiteProgressCallback"),
    "resolve_git_commit": ("benchmarks.runner", "resolve_git_commit"),
    "run_benchmark_run": ("benchmarks.runner", "run_benchmark_run"),
    "run_benchmark_suite": ("benchmarks.runner", "run_benchmark_suite"),
    "DEFAULT_RESULTS_DIRECTORY": ("benchmarks.store", "DEFAULT_RESULTS_DIRECTORY"),
    "BenchmarkRecord": ("benchmarks.store", "BenchmarkRecord"),
    "BenchmarkStore": ("benchmarks.store", "BenchmarkStore"),
    "StoredBenchmarkRecord": ("benchmarks.store", "StoredBenchmarkRecord"),
    "TailRepairResult": ("benchmarks.store", "TailRepairResult"),
    "SYNTHETIC_TIERS": ("benchmarks.synthetic", "SYNTHETIC_TIERS"),
    "SyntheticGeneratorConfig": ("benchmarks.synthetic", "SyntheticGeneratorConfig"),
    "SyntheticInstance": ("benchmarks.synthetic", "SyntheticInstance"),
    "SyntheticInstanceMetadata": ("benchmarks.synthetic", "SyntheticInstanceMetadata"),
    "SyntheticTier": ("benchmarks.synthetic", "SyntheticTier"),
    "generate_synthetic_instance": ("benchmarks.synthetic", "generate_synthetic_instance"),
    "get_synthetic_tier_config": ("benchmarks.synthetic", "get_synthetic_tier_config"),
    "ExportFormat": ("benchmarks.table_renderers", "ExportFormat"),
    "LatexTableOptions": ("benchmarks.table_renderers", "LatexTableOptions"),
    "escape_latex": ("benchmarks.table_renderers", "escape_latex"),
    "render_csv_table": ("benchmarks.table_renderers", "render_csv_table"),
    "render_latex_table": ("benchmarks.table_renderers", "render_latex_table"),
    "render_markdown_table": ("benchmarks.table_renderers", "render_markdown_table"),
    "BaselineReference": ("benchmarks.tables", "BaselineReference"),
    "BenchmarkSummaryTable": ("benchmarks.tables", "BenchmarkSummaryTable"),
    "SummaryRow": ("benchmarks.tables", "SummaryRow"),
    "TableInput": ("benchmarks.tables", "TableInput"),
    "aggregate_benchmark_records": ("benchmarks.tables", "aggregate_benchmark_records"),
    "build_tables_argument_parser": ("benchmarks.tables", "build_tables_argument_parser"),
    "load_labeled_records": ("benchmarks.tables", "load_labeled_records"),
    "parse_input_specification": ("benchmarks.tables", "parse_input_specification"),
    "run_tables_cli": ("benchmarks.tables", "run_tables_cli"),
    "DEFAULT_UET_DATASET_DIRECTORY": ("benchmarks.uet_dataset", "DEFAULT_UET_DATASET_DIRECTORY"),
    "ExamGrouping": ("benchmarks.uet_dataset", "ExamGrouping"),
    "OfficialBaseline": ("benchmarks.uet_dataset", "OfficialBaseline"),
    "SectionRecord": ("benchmarks.uet_dataset", "SectionRecord"),
    "UetDataset": ("benchmarks.uet_dataset", "UetDataset"),
    "UetDatasetMetadata": ("benchmarks.uet_dataset", "UetDatasetMetadata"),
    "evaluate_official_baseline": ("benchmarks.uet_dataset", "evaluate_official_baseline"),
    "load_uet_dataset": ("benchmarks.uet_dataset", "load_uet_dataset"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_path, attribute_name = target
    module = importlib.import_module(module_path)
    value = getattr(module, attribute_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted([*globals(), *__all__])


__all__ = [
    "BENCHMARK_PRESETS",
    "DEFAULT_HYBRID_STAGE_1A_TIME_FRACTION",
    "DEFAULT_RESULTS_DIRECTORY",
    "DEFAULT_UET_DATASET_DIRECTORY",
    "STANDARD_ALGORITHM_NAMES",
    "SYNTHETIC_TIERS",
    "AlgorithmConfig",
    "BaselineReference",
    "BenchmarkInstance",
    "BenchmarkPreset",
    "BenchmarkRecord",
    "BenchmarkRunConfig",
    "BenchmarkStore",
    "BenchmarkSuiteEvent",
    "BenchmarkSummaryTable",
    "ExamGrouping",
    "ExpectedResumeConfig",
    "ExportFormat",
    "LatexTableOptions",
    "OfficialBaseline",
    "PresetName",
    "ResumeState",
    "RunCompletedEvent",
    "RunKey",
    "RunStartedEvent",
    "SectionRecord",
    "StoredBenchmarkRecord",
    "SuiteCompletedEvent",
    "SuitePreparedEvent",
    "SuiteProgressCallback",
    "SummaryRow",
    "SyntheticGeneratorConfig",
    "SyntheticInstance",
    "SyntheticInstanceMetadata",
    "SyntheticTier",
    "TableInput",
    "TailRepairResult",
    "UetDataset",
    "UetDatasetMetadata",
    "aggregate_benchmark_records",
    "build_argument_parser",
    "build_standard_algorithms",
    "build_tables_argument_parser",
    "escape_latex",
    "evaluate_official_baseline",
    "generate_synthetic_instance",
    "get_benchmark_preset",
    "get_synthetic_tier_config",
    "load_labeled_records",
    "load_uet_dataset",
    "main",
    "parse_input_specification",
    "render_csv_table",
    "render_latex_table",
    "render_markdown_table",
    "resolve_git_commit",
    "run_benchmark_run",
    "run_benchmark_suite",
    "run_cli",
    "run_tables_cli",
    "select_standard_algorithms",
]
