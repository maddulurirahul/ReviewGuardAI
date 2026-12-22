"""Phase 6 historical bug benchmarking package.

Key entry points:

* ``load_dataset`` — load, validate and fingerprint a benchmark dataset.
* ``run_benchmark`` — run one, selected or all cases through the existing
  five-agent review pipeline with ground truth kept out of review inputs.
* ``match_findings`` / ``compute_metrics`` — deterministic, explainable
  one-to-one matching and metrics with documented zero-denominator rules.
* ``JsonBenchmarkResultStore`` — JSON persistence/export for benchmark runs.
* ``build_local_history_repo`` — deterministic synthetic Git history builder.
"""

from __future__ import annotations

from reviewguard.benchmarking.dataset_loader import (
    BenchmarkDatasetError,
    LoadedBenchmarkDataset,
    dataset_fingerprint,
    load_dataset,
    parse_dataset,
)
from reviewguard.benchmarking.matcher import match_findings, text_similarity
from reviewguard.benchmarking.metrics import (
    aggregate_metrics,
    calculate_case_metrics,
    compute_metrics,
    eligible_changed_line_keys,
)
from reviewguard.benchmarking.models import (
    METRIC_FORMULAS,
    METRIC_LIMITATIONS,
    BenchmarkCase,
    BenchmarkCaseResult,
    BenchmarkCaseStatus,
    BenchmarkDataset,
    BenchmarkGroundTruth,
    BenchmarkMetrics,
    BenchmarkReviewInput,
    BenchmarkRun,
    BenchmarkRunStatus,
    MatchingConfig,
    MatchingResult,
    MatchDecision,
)
from reviewguard.benchmarking.report import run_summary_lines
from reviewguard.benchmarking.repository_builder import (
    BuiltHistory,
    build_local_history_repo,
)
from reviewguard.benchmarking.result_store import (
    BenchmarkResultStoreError,
    JsonBenchmarkResultStore,
)
from reviewguard.benchmarking.runner import (
    BenchmarkRunnerError,
    build_case_result,
    resolve_cases,
    run_benchmark,
)

__all__ = [
    "BenchmarkCase",
    "BenchmarkCaseResult",
    "BenchmarkCaseStatus",
    "BenchmarkDataset",
    "BenchmarkDatasetError",
    "BenchmarkGroundTruth",
    "BenchmarkMetrics",
    "BenchmarkResultStoreError",
    "BenchmarkReviewInput",
    "BenchmarkRun",
    "BenchmarkRunStatus",
    "BenchmarkRunnerError",
    "BuiltHistory",
    "JsonBenchmarkResultStore",
    "LoadedBenchmarkDataset",
    "METRIC_FORMULAS",
    "METRIC_LIMITATIONS",
    "MatchDecision",
    "MatchingConfig",
    "MatchingResult",
    "aggregate_metrics",
    "build_case_result",
    "build_local_history_repo",
    "calculate_case_metrics",
    "compute_metrics",
    "dataset_fingerprint",
    "eligible_changed_line_keys",
    "load_dataset",
    "match_findings",
    "parse_dataset",
    "resolve_cases",
    "run_benchmark",
    "run_summary_lines",
    "text_similarity",
]
