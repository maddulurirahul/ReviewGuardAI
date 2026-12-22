"""Pydantic models shared by the Phase 3 review agents.

The models come in two flavours:

* ``*Draft`` models - what we ask the local Ollama model to return as JSON.
  They are deliberately small and forgiving (extra keys are ignored, enum
  values are normalised), but required fields and value ranges are strict.
* Final models - what the engine and the Streamlit page work with. Findings
  only become ``ReviewFinding`` objects after their file, line number and
  code evidence have been checked against the real diff.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------
class Severity(str, Enum):
    """How serious a finding is."""

    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


SEVERITY_RANK: dict[Severity, int] = {
    Severity.INFO: 0,
    Severity.LOW: 1,
    Severity.MEDIUM: 2,
    Severity.HIGH: 3,
    Severity.CRITICAL: 4,
}


class FindingCategory(str, Enum):
    """The five review categories shown in the final review."""

    BUGS = "Bugs"
    SECURITY = "Security"
    ERROR_HANDLING = "Error Handling"
    MISSING_TESTS = "Missing Tests"
    GENERAL_SUGGESTIONS = "General Suggestions"


CATEGORY_ORDER: tuple[FindingCategory, ...] = (
    FindingCategory.BUGS,
    FindingCategory.SECURITY,
    FindingCategory.ERROR_HANDLING,
    FindingCategory.MISSING_TESTS,
    FindingCategory.GENERAL_SUGGESTIONS,
)


class LineSide(str, Enum):
    """Which version of the file a line number belongs to."""

    BASE = "base"  # the old (base) commit
    TARGET = "target"  # the new (target) commit


class Certainty(str, Enum):
    """Separates proven defects from things that only might be a problem."""

    CONFIRMED = "confirmed"
    POTENTIAL = "potential"


class AgentStatus(str, Enum):
    """How one agent finished during a review run."""

    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


class ReviewStatus(str, Enum):
    """Overall outcome of a review (distinguishes partial and failed reviews)."""

    COMPLETE = "complete"
    PARTIAL = "partial"
    FAILED = "failed"
    EMPTY = "empty"


class ChunkStatus(str, Enum):
    """How one diff chunk was reviewed."""

    COMPLETED = "completed"
    PARTIAL = "partial"
    FAILED = "failed"
    SKIPPED = "skipped"


class QualityAction(str, Enum):
    """Deterministic outcome of a Phase 5 quality decision."""

    ACCEPTED = "accepted"
    ADJUSTED = "adjusted"
    PRESERVED = "preserved"
    REJECTED = "rejected"
    DUPLICATE = "duplicate"
    TRIMMED = "trimmed"


# ---------------------------------------------------------------------------
# Normalising helpers for values coming from small local models
# ---------------------------------------------------------------------------
_SEVERITY_ALIASES = {
    "info": "info",
    "informational": "info",
    "note": "info",
    "low": "low",
    "minor": "low",
    "medium": "medium",
    "moderate": "medium",
    "high": "high",
    "major": "high",
    "severe": "high",
    "critical": "critical",
    "blocker": "critical",
}

_CERTAINTY_ALIASES = {
    "confirmed": "confirmed",
    "definite": "confirmed",
    "certain": "confirmed",
    "proven": "confirmed",
    "potential": "potential",
    "possible": "potential",
    "likely": "potential",
    "suspected": "potential",
    "uncertain": "potential",
}

_SIDE_ALIASES = {
    "base": "base",
    "old": "base",
    "original": "base",
    "left": "base",
    "target": "target",
    "new": "target",
    "current": "target",
    "right": "target",
}

_CATEGORY_ALIASES = {
    "bugs": "Bugs",
    "bug": "Bugs",
    "security": "Security",
    "error handling": "Error Handling",
    "error-handling": "Error Handling",
    "errorhandling": "Error Handling",
    "missing tests": "Missing Tests",
    "missing test": "Missing Tests",
    "tests": "Missing Tests",
    "testing": "Missing Tests",
    "general suggestions": "General Suggestions",
    "general": "General Suggestions",
    "suggestion": "General Suggestions",
    "suggestions": "General Suggestions",
}


def _normalise_choice(value: Any, aliases: dict[str, str], field_name: str) -> Any:
    """Map a model's wording onto one of our enum values (case-insensitive)."""
    if isinstance(value, Enum):
        value = value.value
    if isinstance(value, str):
        key = " ".join(value.strip().lower().replace("_", " ").split())
        if key in aliases:
            return aliases[key]
        raise ValueError(f"{field_name} must be one of {sorted(set(aliases.values()))}, got {value!r}")
    return value


def _clean_text_list(values: Any) -> Any:
    """Strip strings, drop empty entries and cap very long ones in a string list."""
    if values is None:
        return []
    if isinstance(values, str):
        values = [values]
    if isinstance(values, list):
        cleaned: list[str] = []
        for item in values:
            if not isinstance(item, str):
                item = str(item)
            item = " ".join(item.split()).strip()
            if item:
                cleaned.append(item[:500])
        return cleaned
    return values


# ---------------------------------------------------------------------------
# Base model for LLM drafts
# ---------------------------------------------------------------------------
class _DraftModel(BaseModel):
    """Common settings for JSON returned by a local model."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)


class FindingDraft(_DraftModel):
    """One finding as reported by an LLM agent (before diff validation)."""

    title: str = Field(min_length=1, max_length=200)
    description: str = Field(min_length=1, max_length=2000)
    file_path: str = Field(min_length=1, max_length=500)
    side: LineSide = LineSide.TARGET
    line: int = Field(ge=1, description="Exact line number in the base or target file")
    category: FindingCategory = FindingCategory.GENERAL_SUGGESTIONS
    severity: Severity = Severity.MEDIUM
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    certainty: Certainty = Certainty.POTENTIAL
    code_evidence: str = Field(min_length=1, max_length=1000)
    recommended_fix: str = Field(min_length=1, max_length=2000)

    @field_validator("line", mode="before")
    @classmethod
    def _normalise_line(cls, value: Any) -> Any:
        """Accept numeric strings such as ``"14"`` that small models often emit."""
        if isinstance(value, str):
            text = value.strip()
            if text.isdigit():
                return int(text)
        return value

    @field_validator("side", mode="before")
    @classmethod
    def _normalise_side(cls, value: Any) -> Any:
        return _normalise_choice(value, _SIDE_ALIASES, "side")

    @field_validator("category", mode="before")
    @classmethod
    def _normalise_category(cls, value: Any) -> Any:
        return _normalise_choice(value, _CATEGORY_ALIASES, "category")

    @field_validator("severity", mode="before")
    @classmethod
    def _normalise_severity(cls, value: Any) -> Any:
        return _normalise_choice(value, _SEVERITY_ALIASES, "severity")

    @field_validator("certainty", mode="before")
    @classmethod
    def _normalise_certainty(cls, value: Any) -> Any:
        return _normalise_choice(value, _CERTAINTY_ALIASES, "certainty")


class FindingsDraft(_DraftModel):
    """What the security, error-handling and test-coverage agents return."""

    findings: list[FindingDraft] = Field(default_factory=list, max_length=30)
    notes: str = Field(default="", max_length=1000)


class FileSummaryDraft(_DraftModel):
    """One changed file summarised by the Change Understanding Agent."""

    file_path: str = Field(min_length=1, max_length=500)
    change_type: str = Field(default="", max_length=40)
    summary: str = Field(min_length=1, max_length=1000)


class ChangeUnderstandingDraft(_DraftModel):
    """What the Change Understanding Agent returns."""

    purpose: str = Field(min_length=1, max_length=2000)
    file_summaries: list[FileSummaryDraft] = Field(default_factory=list, max_length=50)
    important_changes: list[str] = Field(default_factory=list, max_length=20)
    risk_findings: list[FindingDraft] = Field(default_factory=list, max_length=10)

    @field_validator("important_changes", mode="before")
    @classmethod
    def _clean_important_changes(cls, value: Any) -> Any:
        cleaned = _clean_text_list(value)
        return cleaned[:20] if isinstance(cleaned, list) else cleaned


class FinalAssessment(_DraftModel):
    """The Final Review Agent's severity/confidence for one existing finding."""

    finding_id: str = Field(min_length=1, max_length=20)
    severity: Severity
    confidence: float = Field(ge=0.0, le=1.0)
    certainty: Certainty | None = None
    reason: str = Field(default="", max_length=500)

    @field_validator("severity", mode="before")
    @classmethod
    def _normalise_severity(cls, value: Any) -> Any:
        return _normalise_choice(value, _SEVERITY_ALIASES, "severity")

    @field_validator("certainty", mode="before")
    @classmethod
    def _normalise_certainty(cls, value: Any) -> Any:
        if value is None or value == "":
            return None
        return _normalise_choice(value, _CERTAINTY_ALIASES, "certainty")


class FinalReviewDraft(_DraftModel):
    """The narrative part written by the Final Review Agent."""

    summary: str = Field(min_length=1, max_length=3000)
    key_risks: list[str] = Field(default_factory=list, max_length=10)
    recommendations: list[str] = Field(default_factory=list, max_length=15)
    assessments: list[FinalAssessment] = Field(default_factory=list, max_length=40)

    @field_validator("key_risks", "recommendations", mode="before")
    @classmethod
    def _clean_text_fields(cls, value: Any) -> Any:
        return _clean_text_list(value)


# ---------------------------------------------------------------------------
# Final models used by the engine, the tests and the UI
# ---------------------------------------------------------------------------
class FindingCandidate(BaseModel):
    """A validated finding before the Final Review Agent assigns its ID."""

    model_config = ConfigDict(frozen=True)

    category: FindingCategory
    title: str
    description: str
    file_path: str
    line: int = Field(ge=1, description="Primary exact line number (target for target-side findings)")
    side: LineSide
    base_line: int | None = Field(default=None, ge=1)
    target_line: int | None = Field(default=None, ge=1)
    severity: Severity
    confidence: float = Field(ge=0.0, le=1.0)
    certainty: Certainty
    code_evidence: str
    recommended_fix: str
    source_agent: str


class ReviewFinding(FindingCandidate):
    """A finding in the final review. Every finding has a stable ID."""

    id: str = Field(min_length=1)
    source_chunk: int | None = Field(
        default=None,
        ge=1,
        description="1-based chunk number that produced this finding (None before chunk aggregation).",
    )

    @property
    def location(self) -> str:
        """Human readable ``path:line`` (with both lines for changed context)."""
        return f"{self.file_path}:{self.line}"

    @property
    def chunk_label(self) -> str:
        """Human readable chunk attribution for prompts and reports."""
        return f"chunk {self.source_chunk}" if self.source_chunk is not None else "chunk unknown"


class FileSummary(BaseModel):
    """A changed file summarised by the Change Understanding Agent."""

    model_config = ConfigDict(frozen=True)

    file_path: str
    change_type: str = ""
    summary: str


class RejectedFinding(BaseModel):
    """One finding that was rejected before it could enter the final review."""

    model_config = ConfigDict(frozen=True)

    title: str = ""
    file_path: str = ""
    line: int | None = None
    category: str = ""
    stage: str = "diff-validation"
    reason: str = ""
    source_agent: str = ""
    chunk_index: int | None = Field(default=None, ge=1)


class QualityDecision(BaseModel):
    """One deterministic Phase 5 quality decision with a full audit trail.

    ``original_value`` and ``adjusted_value`` snapshot the quality attributes
    (severity, confidence and certainty) before and after the decision, or
    describe the removed duplicate/trimmed finding. ``chunk_index`` preserves
    which diff chunk the finding came from.
    """

    model_config = ConfigDict(frozen=True)

    title: str = ""
    file_path: str = ""
    line: int | None = None
    category: str = ""
    source_agent: str = ""
    chunk_index: int | None = Field(default=None, ge=1)
    stage: str = ""
    action: QualityAction = QualityAction.ACCEPTED
    original_value: str = ""
    adjusted_value: str = ""
    explanation: str = ""
    field: str = ""
    kept_location: str = ""


class ChangeUnderstanding(BaseModel):
    """The Change Understanding Agent's validated output."""

    model_config = ConfigDict(frozen=True)

    purpose: str
    file_summaries: list[FileSummary] = Field(default_factory=list)
    important_changes: list[str] = Field(default_factory=list)
    risky_findings: list[FindingCandidate] = Field(default_factory=list)
    rejected_findings: int = 0
    rejected_details: list[RejectedFinding] = Field(default_factory=list)


class AgentError(BaseModel):
    """Why an agent failed during a review run."""

    model_config = ConfigDict(frozen=True)

    agent: str
    error_type: str
    message: str


class AgentRun(BaseModel):
    """One agent's execution record (used to show progress and failures)."""

    model_config = ConfigDict(frozen=True)

    agent: str
    status: AgentStatus
    duration_seconds: float = 0.0
    detail: str = ""


class ChunkLineRange(BaseModel):
    """Line span covered by one chunk for a changed file."""

    model_config = ConfigDict(frozen=True)

    file_path: str
    side: LineSide = LineSide.TARGET
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)


class ChunkRun(BaseModel):
    """Execution status, coverage and errors for one diff chunk."""

    model_config = ConfigDict(frozen=True)

    index: int = Field(ge=1, description="1-based chunk number")
    status: ChunkStatus
    attempts: int = Field(default=1, ge=0)
    files: list[str] = Field(default_factory=list)
    line_ranges: list[ChunkLineRange] = Field(default_factory=list)
    char_count: int = 0
    truncated: bool = False
    detail: str = ""
    agent_runs: list[AgentRun] = Field(default_factory=list)
    errors: list[AgentError] = Field(default_factory=list)
    retry_errors: list[AgentError] = Field(default_factory=list)
    finding_count: int = 0
    rejected_findings: int = 0
    quality_rejected_findings: int = 0
    duplicates_removed: int = 0
    trimmed_findings: int = 0
    duration_seconds: float = 0.0


class FinalReview(BaseModel):
    """The structured result of a complete (or explicitly incomplete) review."""

    summary: str
    findings: list[ReviewFinding] = Field(default_factory=list)
    understanding: ChangeUnderstanding | None = None
    category_counts: dict[str, int] = Field(default_factory=dict)
    key_risks: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    duplicates_removed: int = 0
    rejected_findings: int = 0
    quality_rejected_findings: int = 0
    trimmed_findings: int = 0
    quality_decisions: list[QualityDecision] = Field(default_factory=list)
    inspected_test_files: list[str] = Field(default_factory=list)
    test_inspection_complete: bool = True
    limitations: list[str] = Field(default_factory=list)
    agent_runs: list[AgentRun] = Field(default_factory=list)
    errors: list[AgentError] = Field(default_factory=list)
    failed_agents: list[str] = Field(default_factory=list)
    skipped_agents: list[str] = Field(default_factory=list)
    complete: bool = True
    empty_diff: bool = False
    review_status: ReviewStatus = ReviewStatus.COMPLETE
    chunks: list[ChunkRun] = Field(default_factory=list)
    rejected_details: list[RejectedFinding] = Field(default_factory=list)
    model: str = ""
    base_sha: str = ""
    target_sha: str = ""
    duration_seconds: float = 0.0
    persistence_id: str = ""
    persistence_error: str = ""

    @property
    def chunk_count(self) -> int:
        """Number of planned/reviewed diff chunks."""
        return len(self.chunks)

    @property
    def confirmed_findings(self) -> list[ReviewFinding]:
        return [finding for finding in self.findings if finding.certainty == Certainty.CONFIRMED]

    @property
    def potential_findings(self) -> list[ReviewFinding]:
        return [finding for finding in self.findings if finding.certainty == Certainty.POTENTIAL]

    def findings_in_category(self, category: FindingCategory) -> list[ReviewFinding]:
        """All findings of ``category`` in their final order."""
        return [finding for finding in self.findings if finding.category == category]

    @property
    def finding_count(self) -> int:
        """Total number of findings in the review."""
        return len(self.findings)
