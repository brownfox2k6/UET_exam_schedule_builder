"""Benchmark dataset adapters, synthetic generators, and baseline evaluators for CETP."""

from benchmarks.synthetic import (
    SYNTHETIC_TIERS,
    SyntheticGeneratorConfig,
    SyntheticInstance,
    SyntheticInstanceMetadata,
    SyntheticTier,
    generate_synthetic_instance,
    get_synthetic_tier_config,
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

__all__ = [
    "DEFAULT_UET_DATASET_DIRECTORY",
    "SYNTHETIC_TIERS",
    "ExamGrouping",
    "OfficialBaseline",
    "SectionRecord",
    "SyntheticGeneratorConfig",
    "SyntheticInstance",
    "SyntheticInstanceMetadata",
    "SyntheticTier",
    "UetDataset",
    "UetDatasetMetadata",
    "evaluate_official_baseline",
    "generate_synthetic_instance",
    "get_synthetic_tier_config",
    "load_uet_dataset",
]
