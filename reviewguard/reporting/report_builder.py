"""Build structured, secret-free report documents for reviews and benchmarks.

The same :class:`ReportDocument` feeds the JSON, Markdown and HTML renderers so
every format contains consistent metadata, status, findings, metrics, errors
and limitations. Missing optional fields are tolerated and rendered as empty
sections rather than errors.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from reviewguard import APP_NAME, __version__
from reviewguard.benchmarking.models import BenchmarkRun, BenchmarkRunStatus
from reviewguard.storage.models import SEVERITY_ORDER, PersistedReview, utc_now_iso


class ReportDocument(BaseModel):
    """Format-independent report data shared by JSON, Markdown and HTML."""

    model_config = ConfigDict(extra="ignore")

    report_type: Literal["review", "benchmark"]
    schema_version: int = 1
    metadata: dict[str, Any] = Field(default_factory=dict)
    status: str = ""
    status_label: str = ""
    complete: bool = False
    summary: str = ""
    repository: dict[str, Any] = Field(default_factory=dict)
    commits: dict[str, Any] = Field(default_factory=dict)
    model: str = ""
    config: dict[str, Any] = Field(default_factory=dict)
    findings: list[dict[str, Any]] = Field(default_factory=list)
    rejected_findings: list[dict[str, Any]] = Field(default_factory=list)
    quality_decisions: list[dict[str, Any]] = Field(default_factory=list)
    agent_runs: list[dict[str, Any]] = Field(default_factory=list)
    chunks: list[dict[str, Any]] = Field(default_factory=list)
    understanding: dict[str, Any] | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)
    false_positives: list[dict[str, Any]] = Field(default_factory=list)
    false_negatives: list[dict[str, Any]] = Field(default_factory=list)
    benchmark: dict[str, Any] = Field(default_factory=dict)
    counts: dict[str, Any] = Field(default_factory=dict)
    errors: list[Any] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


def _base_metadata(report_type: str, generated_at: str | None) -> dict[str, Any]:
    return {
        "report_type": report_type,
        "schema_version": 1,
        "app_name": APP_NAME,
        "app_version": __version__,
        "generated_at": generated_at or utc_now_iso(),
    }


def _commit_dict(commit: Any) -> dict[str, Any]:
    if commit is None:
        return {}
    if hasattr(commit, "model_dump"):
        return commit.model_dump(mode="json")
    if isinstance(commit, dict):
        return dict(commit)
    return {"sha": getattr(commit, "sha", "")}


def build_review_report(
    record: PersistedReview,
    *,
    generated_at: str | None = None,
) -> ReportDocument:
    """Build a report from a persisted review record."""
    if isinstance(record, dict):
        record = PersistedReview.model_validate(record)
    if not isinstance(record, PersistedReview):
        raise TypeError("build_review_report expects a PersistedReview")
    findings = [finding.model_dump(mode="json") for finding in record.findings]
    rejected = [item.model_dump(mode="json") for item in record.rejected_details]
    decisions = [item.model_dump(mode="json") for item in record.quality_decisions]
    agent_runs = [item.model_dump(mode="json") for item in record.agent_runs]
    chunks = [item.model_dump(mode="json") for item in record.chunks]
    errors = [item.model_dump(mode="json") for item in record.errors]
    severity_counts = record.severity_counts
    confirmed = sum(1 for item in record.findings if item.certainty.value == "confirmed")
    potential = sum(1 for item in record.findings if item.certainty.value == "potential")
    status = record.status.value
    labels = {
        "complete": "COMPLETE",
        "partial": "PARTIAL",
        "failed": "FAILED",
        "empty": "EMPTY",
    }
    metadata = _base_metadata("review", generated_at)
    metadata.update(
        {
            "review_id": record.review_id,
            "created_at": record.created_at,
            "started_at": record.started_at,
            "completed_at": record.completed_at,
            "report_title": f"Review report {record.review_id}",
            "review_type": record.review_type,
            "review_type_label": record.review_type_label,
        }
    )
    config = dict(record.settings or {})
    metrics = {
        "finding_count": len(record.findings),
        "confirmed_findings": confirmed,
        "potential_findings": potential,
        "severity_counts": severity_counts,
        "category_counts": dict(record.category_counts or {}),
        "rejected_findings": record.rejected_findings,
        "quality_rejected_findings": record.quality_rejected_findings,
        "duplicates_removed": record.duplicates_removed,
        "trimmed_findings": record.trimmed_findings,
        "duration_seconds": record.duration_seconds,
        "quality_decision_count": len(record.quality_decisions),
    }
    return ReportDocument(
        report_type="review",
        metadata=metadata,
        status=status,
        status_label=labels.get(status, status.upper()),
        complete=bool(record.complete),
        summary=record.summary or "",
        repository={
            "name": record.repository_name or "",
            "source": record.repository_source or "",
            "location": record.repository_location or "",
        },
        commits={
            "base": _commit_dict(record.base_commit),
            "target": _commit_dict(record.target_commit),
        },
        model=record.model or "",
        config=config,
        findings=findings,
        rejected_findings=rejected,
        quality_decisions=decisions,
        agent_runs=agent_runs,
        chunks=chunks,
        understanding=record.understanding.model_dump(mode="json")
        if record.understanding is not None
        else None,
        metrics=metrics,
        false_positives=[],
        false_negatives=[],
        benchmark={},
        counts={
            "finding_count": len(record.findings),
            "severity_counts": severity_counts,
            "rejected_details": len(record.rejected_details),
            "quality_decisions": len(record.quality_decisions),
            "agent_runs": len(record.agent_runs),
            "chunks": len(record.chunks),
            "inspected_test_files": list(record.inspected_test_files),
            "test_inspection_complete": bool(record.test_inspection_complete),
            "failed_agents": list(record.failed_agents),
            "skipped_agents": list(record.skipped_agents),
        },
        errors=errors,
        limitations=list(record.limitations or []),
    )


def build_benchmark_report(
    run: BenchmarkRun,
    *,
    generated_at: str | None = None,
) -> ReportDocument:
    """Build a report from a benchmark run."""
    if isinstance(run, dict):
        run = BenchmarkRun.model_validate(run)
    if not isinstance(run, BenchmarkRun):
        raise TypeError("build_benchmark_report expects a BenchmarkRun")
    status = run.status.value
    label = "COMPLETE" if run.complete and run.status == BenchmarkRunStatus.COMPLETE else status.upper()
    metadata = _base_metadata("benchmark", generated_at)
    metadata.update(
        {
            "run_id": run.run_id,
            "dataset_id": run.dataset_id,
            "dataset_name": run.dataset_name,
            "started_at": run.started_at,
            "completed_at": run.completed_at,
            "report_title": f"Benchmark report {run.run_id}",
        }
    )
    findings: list[dict[str, Any]] = []
    false_positives: list[dict[str, Any]] = []
    false_negatives: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for case in run.cases:
        for raw in case.findings:
            if isinstance(raw, dict):
                entry = {"case_id": case.case_id, **raw}
                findings.append(entry)
        for item in case.rejected_details:
            rejected.append({"case_id": case.case_id, **item.model_dump(mode="json")})
        if case.matching is None:
            continue
        for decision in case.matching.unmatched_predictions:
            false_positives.append(
                {
                    "case_id": case.case_id,
                    "predicted_id": decision.predicted_id or "",
                    "location": f"{decision.predicted_file}:{decision.predicted_line}",
                    "category": decision.predicted_category,
                    "explanation": decision.reason,
                }
            )
        for decision in case.matching.unmatched_ground_truth:
            false_negatives.append(
                {
                    "case_id": case.case_id,
                    "ground_truth_location": (
                        f"{decision.ground_truth_file}:"
                        f"{decision.ground_truth_line_start}-{decision.ground_truth_line_end}"
                    ),
                    "category": decision.ground_truth_category,
                    "explanation": decision.reason,
                }
            )
    metrics = run.metrics.model_dump(mode="json")
    metrics.update(
        {
            "completed_cases": run.completed_cases,
            "total_cases": run.total_cases,
            "incomplete_cases": run.incomplete_cases,
            "failed_cases": run.failed_cases,
            "skipped_cases": run.skipped_cases,
            "false_positive_count": len(false_positives),
            "false_negative_count": len(false_negatives),
        }
    )
    summary = (
        f"Benchmark run {run.run_id} ({run.dataset_name or run.dataset_id}) finished with "
        f"status {status}: {run.completed_cases}/{run.total_cases} case(s) completed, "
        f"{run.incomplete_cases} incomplete, {run.failed_cases} failed, {run.skipped_cases} skipped."
    )
    benchmark = {
        "run_id": run.run_id,
        "dataset_id": run.dataset_id,
        "dataset_name": run.dataset_name,
        "dataset_fingerprint": run.dataset_fingerprint,
        "dataset_path": run.dataset_path,
        "status": status,
        "complete": bool(run.complete),
        "scored_case_ids": list(run.scored_case_ids),
        "cases": [case.model_dump(mode="json") for case in run.cases],
        "reproducibility": dict(run.reproducibility or {}),
        "config": dict(run.config or {}),
        "saved_path": run.saved_path,
        "database_saved": bool(run.database_saved),
        "persistence_error": run.persistence_error,
        "database_error": run.database_error,
    }
    return ReportDocument(
        report_type="benchmark",
        metadata=metadata,
        status=status,
        status_label=label,
        complete=bool(run.complete),
        summary=summary,
        repository={},
        commits={},
        model=run.model or "",
        config=dict(run.config or {}),
        findings=findings,
        rejected_findings=rejected,
        quality_decisions=[],
        agent_runs=[],
        chunks=[],
        understanding=None,
        metrics=metrics,
        false_positives=false_positives,
        false_negatives=false_negatives,
        benchmark=benchmark,
        counts={
            "total_cases": run.total_cases,
            "completed_cases": run.completed_cases,
            "incomplete_cases": run.incomplete_cases,
            "failed_cases": run.failed_cases,
            "skipped_cases": run.skipped_cases,
            "scored_cases": len(run.scored_case_ids),
        },
        errors=list(run.errors or []),
        limitations=list(run.limitations or []),
    )


def build_report(subject: Any, *, generated_at: str | None = None) -> ReportDocument:
    """Build a review or benchmark report document from persisted data.

    Accepts :class:`PersistedReview`, :class:`BenchmarkRun`, their dictionaries,
    or an existing :class:`ReportDocument`.
    """
    if isinstance(subject, ReportDocument):
        return subject
    if isinstance(subject, PersistedReview):
        return build_review_report(subject, generated_at=generated_at)
    if isinstance(subject, BenchmarkRun):
        return build_benchmark_report(subject, generated_at=generated_at)
    if isinstance(subject, dict):
        if subject.get("report_type") in ("review", "benchmark") and "metadata" in subject:
            return ReportDocument.model_validate(subject)
        if "review_id" in subject:
            return build_review_report(
                PersistedReview.model_validate(subject), generated_at=generated_at
            )
        if "run_id" in subject:
            return build_benchmark_report(
                BenchmarkRun.model_validate(subject), generated_at=generated_at
            )
    raise TypeError(
        "build_report expects a PersistedReview, BenchmarkRun, report document or compatible dict"
    )


def grouping_helper_severity_order() -> tuple[str, ...]:
    """Severity order used by report renderers."""
    return SEVERITY_ORDER


__all__ = [
    "ReportDocument",
    "build_benchmark_report",
    "build_report",
    "build_review_report",
    "grouping_helper_severity_order",
]
