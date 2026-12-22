"""Pydantic models for the Phase 6 historical bug benchmark.

The benchmark deliberately separates what the review engine is allowed to see
(``BenchmarkReviewInput``) from the scoring data (``BenchmarkGroundTruth``).
The runner only builds a Git comparison from a ``BenchmarkReviewInput``; the
ground truth, including the fix commit SHA, is used only after the review has
finished.
"""

from __future__ import annotations

import re
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from reviewguard.agents.schemas import (
    AgentError,
    FinalReview,
    FindingCategory,
    RejectedFinding,
    ReviewStatus,
    Severity,
)

_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")

METRIC_FORMULAS: dict[str, str] = {
    "precision": "TP / (TP + FP)",
    "recall": "TP / (TP + FN)",
    "f1": "2 * Precision * Recall / (Precision + Recall)",
    "fpr": "FP / (FP + TN)",
}

METRIC_LIMITATIONS: tuple[str, ...] = (
    "This benchmark is evaluated on synthetic historical bug fixtures with deterministic diffs.",
    "FPR uses a line-level proxy: eligible changed lines outside ground-truth bug locations that "
    "are not flagged by accepted findings are counted as TN. It is not a universal code-review "
    "false-positive rate.",
    "Zero denominators are reported as 0.0 (no positive predictions => precision 0.0; no ground "
    "truth => recall 0.0; no precision+recall => F1 0.0; no negative cases => FPR 0.0).",
)


def _validate_sha(value: str, field_name: str) -> str:
    text = (value or "").strip().lower()
    if not _SHA_RE.match(text):
        raise ValueError(f"{field_name} must be a 40-character hexadecimal Git commit SHA")
    return text


class BenchmarkCaseStatus(str, Enum):
    """Outcome of evaluating one benchmark case."""

    COMPLETED = "completed"
    INCOMPLETE = "incomplete"
    FAILED = "failed"
    SKIPPED = "skipped"


class BenchmarkRunStatus(str, Enum):
    """Overall outcome of one benchmark run."""

    COMPLETE = "complete"
    INCOMPLETE = "incomplete"
    FAILED = "failed"


class MatchingConfig(BaseModel):
    """Configurable deterministic matching rules for one ground-truth finding."""

    model_config = ConfigDict(extra="forbid")

    line_tolerance: int = Field(default=1, ge=0, le=100)
    min_text_similarity: float = Field(default=0.1, ge=0.0, le=1.0)
    require_category_match: bool = True
    # Optional extra acceptable categories keyed by the ground-truth category value.
    category_compatibility: dict[str, list[str]] = Field(default_factory=dict)


class BenchmarkReviewInput(BaseModel):
    """Only data the review engine is allowed to receive for a benchmark case.

    It intentionally has no ground-truth fields, no explanation, and no fix
    commit. ``repository`` is a path relative to the dataset's parent directory
    when loading from JSON; ``dataset_loader`` exposes a resolved copy for the
    runner without mutating the dataset identity.
    """

    model_config = ConfigDict(extra="forbid")

    repository: str = Field(min_length=1, max_length=1000)
    base_commit: str
    target_commit: str

    @field_validator("base_commit")
    @classmethod
    def _validate_base(cls, value: str) -> str:
        return _validate_sha(value, "base_commit")

    @field_validator("target_commit")
    @classmethod
    def _validate_target(cls, value: str) -> str:
        return _validate_sha(value, "target_commit")


class BenchmarkGroundTruth(BaseModel):
    """Scoring metadata for one benchmark case (never sent to review agents)."""

    model_config = ConfigDict(extra="forbid")

    fix_commit: str
    file_path: str = Field(min_length=1, max_length=1000)
    category: FindingCategory
    severity: Severity
    line_start: int = Field(ge=1)
    line_end: int = Field(ge=1)
    explanation: str = Field(min_length=1, max_length=2000)
    matching: MatchingConfig | None = Field(
        default=None,
        description="Optional per-ground-truth matching rules; None uses the runner default.",
    )

    @field_validator("fix_commit")
    @classmethod
    def _validate_fix(cls, value: str) -> str:
        return _validate_sha(value, "fix_commit")

    @model_validator(mode="after")
    def _validate_ranges(self) -> "BenchmarkGroundTruth":
        if self.line_end < self.line_start:
            raise ValueError("line_end must be greater than or equal to line_start")
        return self


class BenchmarkCase(BaseModel):
    """One historical bug case: its review input and scoring ground truth."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=80, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    name: str = Field(min_length=1, max_length=200)
    description: str = Field(default="", max_length=2000)
    enabled: bool = True
    review_input: BenchmarkReviewInput
    ground_truth: BenchmarkGroundTruth

    @model_validator(mode="after")
    def _validate_commits(self) -> "BenchmarkCase":
        if self.review_input.base_commit == self.review_input.target_commit:
            raise ValueError("base_commit and target_commit must differ")
        if self.ground_truth.fix_commit in (
            self.review_input.base_commit,
            self.review_input.target_commit,
        ):
            raise ValueError("fix_commit must be distinct from the base and evaluated commits")
        return self


class BenchmarkDataset(BaseModel):
    """A versioned collection of benchmark cases."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = Field(default=1, ge=1)
    dataset_id: str = Field(min_length=1, max_length=100)
    name: str = Field(min_length=1, max_length=200)
    description: str = Field(default="", max_length=2000)
    cases: list[BenchmarkCase] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_unique_ids(self) -> "BenchmarkDataset":
        ids = [case.id for case in self.cases]
        if len(ids) != len(set(ids)):
            raise ValueError("benchmark case IDs must be unique")
        return self


class MatchDecision(BaseModel):
    """One deterministic matching decision with its explanation."""

    matched: bool
    ground_truth_index: int | None = None
    predicted_id: str | None = None
    predicted_file: str = ""
    predicted_line: int | None = None
    predicted_category: str = ""
    ground_truth_file: str = ""
    ground_truth_line_start: int | None = None
    ground_truth_line_end: int | None = None
    ground_truth_category: str = ""
    line_distance: int | None = None
    text_similarity: float = 0.0
    score: float = 0.0
    reason: str = ""


class MatchingResult(BaseModel):
    """All matched and unmatched decisions for one case."""

    matches: list[MatchDecision] = Field(default_factory=list)
    unmatched_predictions: list[MatchDecision] = Field(default_factory=list)
    unmatched_ground_truth: list[MatchDecision] = Field(default_factory=list)
    duplicate_predictions: int = 0


class BenchmarkMetrics(BaseModel):
    """Raw counts, calculated values, formulas and their limitations."""

    tp: int = Field(default=0, ge=0)
    fp: int = Field(default=0, ge=0)
    fn: int = Field(default=0, ge=0)
    tn: int = Field(default=0, ge=0)
    precision: float = Field(default=0.0, ge=0.0, le=1.0)
    recall: float = Field(default=0.0, ge=0.0, le=1.0)
    f1: float = Field(default=0.0, ge=0.0, le=1.0)
    fpr: float = Field(default=0.0, ge=0.0, le=1.0)
    formulas: dict[str, str] = Field(default_factory=lambda: dict(METRIC_FORMULAS))
    limitations: list[str] = Field(default_factory=lambda: list(METRIC_LIMITATIONS))


class BenchmarkCaseResult(BaseModel):
    """Result of one benchmark case (completed, incomplete or failed)."""

    case_id: str
    name: str
    description: str = ""
    status: BenchmarkCaseStatus
    complete: bool = False
    repository: str = ""
    base_commit: str = ""
    evaluated_commit: str = ""
    fix_commit: str = ""
    model: str = ""
    metrics: BenchmarkMetrics = Field(default_factory=BenchmarkMetrics)
    matching: MatchingResult | None = None
    findings: list[dict] = Field(default_factory=list)
    rejected_details: list[RejectedFinding] = Field(default_factory=list)
    review_status: str = ""
    review_summary: str = ""
    ground_truth_file: str = ""
    ground_truth_line_start: int | None = None
    ground_truth_line_end: int | None = None
    ground_truth_category: str = ""
    ground_truth_severity: str = ""
    ground_truth_explanation: str = ""
    changed_lines_total: int = 0
    eligible_non_ground_truth_lines: int = 0
    flagged_eligible_lines: int = 0
    error_type: str = ""
    error_message: str = ""
    limitations: list[str] = Field(default_factory=list)
    started_at: str = ""
    completed_at: str = ""
    duration_seconds: float = 0.0


class BenchmarkRun(BaseModel):
    """One reproducible benchmark run with aggregate metrics and case results."""

    run_id: str
    dataset_id: str
    dataset_name: str = ""
    dataset_fingerprint: str
    dataset_path: str = ""
    model: str
    status: BenchmarkRunStatus
    complete: bool = False
    metrics: BenchmarkMetrics = Field(default_factory=BenchmarkMetrics)
    scored_case_ids: list[str] = Field(
        default_factory=list,
        description="Case IDs whose metrics are included in the aggregate (completed cases only).",
    )
    cases: list[BenchmarkCaseResult] = Field(default_factory=list)
    config: dict = Field(default_factory=dict)
    reproducibility: dict = Field(default_factory=dict)
    errors: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=lambda: list(METRIC_LIMITATIONS))
    started_at: str
    completed_at: str
    duration_seconds: float = 0.0
    saved_path: str = ""
    persistence_error: str = ""
    database_saved: bool = False
    database_error: str = ""

    @property
    def total_cases(self) -> int:
        return len(self.cases)

    @property
    def completed_cases(self) -> int:
        return sum(1 for case in self.cases if case.status == BenchmarkCaseStatus.COMPLETED)

    @property
    def incomplete_cases(self) -> int:
        return sum(1 for case in self.cases if case.status == BenchmarkCaseStatus.INCOMPLETE)

    @property
    def failed_cases(self) -> int:
        return sum(1 for case in self.cases if case.status == BenchmarkCaseStatus.FAILED)

    @property
    def skipped_cases(self) -> int:
        return sum(1 for case in self.cases if case.status == BenchmarkCaseStatus.SKIPPED)


# Re-exported types used by benchmark result/report code without importing agents.
__all__ = [
    "AgentError",
    "BenchmarkCase",
    "BenchmarkCaseResult",
    "BenchmarkCaseStatus",
    "BenchmarkDataset",
    "BenchmarkGroundTruth",
    "BenchmarkMetrics",
    "BenchmarkReviewInput",
    "BenchmarkRun",
    "BenchmarkRunStatus",
    "FinalReview",
    "FindingCategory",
    "METRIC_FORMULAS",
    "METRIC_LIMITATIONS",
    "MatchDecision",
    "MatchingConfig",
    "MatchingResult",
    "RejectedFinding",
    "ReviewStatus",
    "Severity",
]
