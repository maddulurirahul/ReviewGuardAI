"""Pydantic models for persisted reviews, dashboard summaries and list views.

These models are the typed boundary between SQLite rows and the reporting/UI
layers. They intentionally contain only review/benchmark data and non-secret
configuration metadata - tokens and credentials never belong here.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from reviewguard.agents.schemas import (
    AgentError,
    AgentRun,
    ChangeUnderstanding,
    ChunkRun,
    FinalReview,
    QualityDecision,
    RejectedFinding,
    ReviewFinding,
    ReviewStatus,
)
from reviewguard.benchmarking.models import BenchmarkRun
from reviewguard.integrations.repository import CommitInfo

SEVERITY_ORDER: tuple[str, ...] = ("critical", "high", "medium", "low", "info")

PASTED_CODE_SOURCE = "pasted-code"
GITHUB_PR_SOURCE = "github-pr"


def review_type_for_source(source: str | None) -> tuple[str, str]:
    """Return ``(review_type, label)`` for a persisted repository source.

    Phase 8 stores pasted-code and GitHub pull-request reviews in the existing
    ``repository_source`` column (no schema change), so reports and UI can
    clearly distinguish all three review types.
    """
    normalized = (source or "").strip().lower()
    if normalized == PASTED_CODE_SOURCE:
        return "pasted_code", "Pasted code review"
    if normalized == GITHUB_PR_SOURCE:
        return "github_pr", "GitHub pull request review"
    return "repository", "Repository review"


def utc_now_iso() -> str:
    """Return the current UTC time as an ISO-8601 string (seconds precision)."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def empty_commit() -> CommitInfo:
    """A placeholder commit for records created from minimal inputs."""
    return CommitInfo(sha="", title="", author="", date="")


class PersistedReview(BaseModel):
    """A complete persisted review with all child rows reconstructed."""

    model_config = ConfigDict(extra="ignore")

    review_id: str
    idempotency_key: str = ""
    repository_name: str = ""
    repository_source: str = ""
    repository_location: str = ""
    base_commit: CommitInfo = Field(default_factory=empty_commit)
    target_commit: CommitInfo = Field(default_factory=empty_commit)
    model: str = ""
    status: ReviewStatus = ReviewStatus.COMPLETE
    complete: bool = True
    empty_diff: bool = False
    summary: str = ""
    key_risks: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    category_counts: dict[str, int] = Field(default_factory=dict)
    limitations: list[str] = Field(default_factory=list)
    failed_agents: list[str] = Field(default_factory=list)
    skipped_agents: list[str] = Field(default_factory=list)
    errors: list[AgentError] = Field(default_factory=list)
    understanding: ChangeUnderstanding | None = None
    inspected_test_files: list[str] = Field(default_factory=list)
    test_inspection_complete: bool = True
    duplicates_removed: int = 0
    rejected_findings: int = 0
    quality_rejected_findings: int = 0
    trimmed_findings: int = 0
    duration_seconds: float = 0.0
    settings: dict[str, Any] = Field(default_factory=dict)
    started_at: str = ""
    completed_at: str = ""
    created_at: str = ""
    findings: list[ReviewFinding] = Field(default_factory=list)
    rejected_details: list[RejectedFinding] = Field(default_factory=list)
    quality_decisions: list[QualityDecision] = Field(default_factory=list)
    agent_runs: list[AgentRun] = Field(default_factory=list)
    chunks: list[ChunkRun] = Field(default_factory=list)

    @property
    def review_type(self) -> str:
        """Derived review type: ``repository``, ``pasted_code`` or ``github_pr``."""
        return review_type_for_source(self.repository_source)[0]

    @property
    def review_type_label(self) -> str:
        """Human readable review type label for UI and reports."""
        return review_type_for_source(self.repository_source)[1]

    @property
    def finding_count(self) -> int:
        return len(self.findings)

    @property
    def severity_counts(self) -> dict[str, int]:
        counts = {severity: 0 for severity in SEVERITY_ORDER}
        for finding in self.findings:
            key = finding.severity.value
            counts[key] = counts.get(key, 0) + 1
        return counts

    def to_final_review(self) -> FinalReview:
        """Reconstruct the engine's ``FinalReview`` model from this record."""
        return FinalReview(
            summary=self.summary,
            findings=list(self.findings),
            understanding=self.understanding,
            category_counts=dict(self.category_counts),
            key_risks=list(self.key_risks),
            recommendations=list(self.recommendations),
            duplicates_removed=self.duplicates_removed,
            rejected_findings=self.rejected_findings,
            quality_rejected_findings=self.quality_rejected_findings,
            trimmed_findings=self.trimmed_findings,
            quality_decisions=list(self.quality_decisions),
            inspected_test_files=list(self.inspected_test_files),
            test_inspection_complete=self.test_inspection_complete,
            limitations=list(self.limitations),
            agent_runs=list(self.agent_runs),
            errors=list(self.errors),
            failed_agents=list(self.failed_agents),
            skipped_agents=list(self.skipped_agents),
            complete=self.complete,
            empty_diff=self.empty_diff,
            review_status=self.status,
            chunks=list(self.chunks),
            rejected_details=list(self.rejected_details),
            model=self.model,
            base_sha=self.base_commit.sha,
            target_sha=self.target_commit.sha,
            duration_seconds=self.duration_seconds,
        )


class ReviewListItem(BaseModel):
    """Lightweight review row used by history tables and dashboards."""

    model_config = ConfigDict(extra="ignore")

    review_id: str
    repository_name: str = ""
    repository_source: str = ""
    base_sha: str = ""
    target_sha: str = ""
    base_title: str = ""
    target_title: str = ""
    model: str = ""
    status: ReviewStatus = ReviewStatus.COMPLETE
    complete: bool = True
    empty_diff: bool = False
    summary: str = ""
    finding_count: int = 0
    severity_counts: dict[str, int] = Field(default_factory=dict)
    rejected_findings: int = 0
    duration_seconds: float = 0.0
    started_at: str = ""
    completed_at: str = ""

    @property
    def review_type(self) -> str:
        """Derived review type: ``repository``, ``pasted_code`` or ``github_pr``."""
        return review_type_for_source(self.repository_source)[0]

    @property
    def review_type_label(self) -> str:
        """Human readable review type label for UI and reports."""
        return review_type_for_source(self.repository_source)[1]


class DashboardStats(BaseModel):
    """All figures shown on the Dashboard, queried from SQLite (never invented)."""

    model_config = ConfigDict(extra="ignore")

    total_reviews: int = 0
    completed_reviews: int = 0
    partial_reviews: int = 0
    failed_reviews: int = 0
    empty_reviews: int = 0
    accepted_findings: int = 0
    rejected_findings: int = 0
    quality_decisions: int = 0
    severity_counts: dict[str, int] = Field(
        default_factory=lambda: {severity: 0 for severity in SEVERITY_ORDER}
    )
    total_benchmarks: int = 0
    completed_benchmarks: int = 0
    incomplete_benchmarks: int = 0
    failed_benchmarks: int = 0
    latest_benchmark: BenchmarkRun | None = None
    recent_reviews: list[ReviewListItem] = Field(default_factory=list)
    recent_benchmarks: list[BenchmarkRun] = Field(default_factory=list)

    @property
    def has_any_data(self) -> bool:
        return self.total_reviews > 0 or self.total_benchmarks > 0
