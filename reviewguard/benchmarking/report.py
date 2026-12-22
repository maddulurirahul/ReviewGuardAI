"""Benchmark summary helpers for console/UI use."""

from __future__ import annotations

from reviewguard.benchmarking.models import BenchmarkRun, BenchmarkRunStatus


def run_summary_lines(run: BenchmarkRun) -> list[str]:
    """Readable deterministic summary lines for a benchmark run."""
    metrics = run.metrics
    status = "COMPLETE" if run.complete else run.status.value.upper()
    lines = [
        f"Benchmark run: {run.run_id}",
        f"Dataset: {run.dataset_id} (fingerprint {run.dataset_fingerprint[:12]})",
        f"Model: {run.model}",
        f"Status: {status} ({run.completed_cases}/{run.total_cases} completed, "
        f"{run.incomplete_cases} incomplete, {run.failed_cases} failed, {run.skipped_cases} skipped)",
        f"TP={metrics.tp} FP={metrics.fp} FN={metrics.fn} TN={metrics.tn}",
        f"Precision={metrics.precision:.4f} Recall={metrics.recall:.4f} "
        f"F1={metrics.f1:.4f} FPR={metrics.fpr:.4f}",
    ]
    for case in run.cases:
        case_metrics = case.metrics
        lines.append(
            f"- {case.case_id}: {case.status.value} complete={case.complete} "
            f"TP={case_metrics.tp} FP={case_metrics.fp} FN={case_metrics.fn} "
            f"TN={case_metrics.tn}"
            + (f" error={case.error_type}: {case.error_message}" if case.error_message else "")
        )
    if not run.complete:
        lines.append(
            "WARNING: this benchmark run is not complete; do not treat its metrics as a full result."
        )
    return lines


def is_complete_run(run: BenchmarkRun) -> bool:
    return run.complete and run.status == BenchmarkRunStatus.COMPLETE
