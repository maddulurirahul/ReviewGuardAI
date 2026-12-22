"""Deterministic Phase 5 review-quality rules (no LLM involved).

This module sits after the five-agent pipeline and before the final result is
built. It never asks the model to judge itself; every rule is deterministic
and every outcome is an auditable ``QualityDecision``:

1. **Evidence validation** - the file and line must still exist in the
   context's diff and the quoted code must match the actual line content.
   Unsupported claims are rejected with an explanation.
2. **Changed-line vs unchanged-context evidence** - a real changed line
   (added/removed) supports a finding fully. A finding that only points at an
   unchanged context line is downgraded: certainty becomes potential,
   confidence is capped and severity is reduced by one level.
3. **Incomplete test inspection** - Missing Tests findings are never
   confirmed while test-file inspection is incomplete; their confidence is
   capped and the inspection limitation is recorded in the decision.
4. **Certainty/confidence calibration** - a non-Security finding marked
   confirmed needs confidence of at least 0.50; otherwise it is downgraded to
   potential. Certainty is never upgraded.
5. **Severity calibration** - critical severity requires confirmed certainty
   and confidence >= 0.80; high severity on a potential non-Security finding
   needs confidence >= 0.50. Severity is only ever reduced, never raised.
6. **Minimum-confidence threshold** - non-Security findings below the
   configured threshold are rejected with an explanation. Security findings
   are preserved: they are never suppressed or downgraded solely for low
   confidence.
7. **Duplicate/overlap detection and maximum finding count** are handled with
   their own helpers (``duplicate_decision`` and ``apply_max_findings``) so
   the graph can preserve chunk attribution across chunks.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from reviewguard.agents.context import ReviewContext
from reviewguard.agents.dedup import DuplicateRemoval, priority_sort_key
from reviewguard.agents.schemas import (
    Certainty,
    FindingCandidate,
    FindingCategory,
    LineSide,
    QualityAction,
    QualityDecision,
    RejectedFinding,
    ReviewFinding,
    Severity,
)
from reviewguard.agents.validation import _evidence_matches, _find_file_index
from reviewguard.analysis.diff_analyzer import LINE_CONTEXT

logger = logging.getLogger(__name__)

# Deterministic calibration thresholds (kept as constants so tests can rely on them).
UNCHANGED_CONTEXT_CONFIDENCE_CAP = 0.4
INCOMPLETE_TEST_INSPECTION_CONFIDENCE_CAP = 0.5
CONFIRMED_MIN_CONFIDENCE = 0.5
CRITICAL_MIN_CONFIDENCE = 0.8

_SEVERITY_ONE_STEP_DOWN: dict[Severity, Severity] = {
    Severity.CRITICAL: Severity.HIGH,
    Severity.HIGH: Severity.MEDIUM,
    Severity.MEDIUM: Severity.LOW,
    Severity.LOW: Severity.INFO,
    Severity.INFO: Severity.INFO,
}


@dataclass(frozen=True)
class FindingQualityResult:
    """Outcome of evaluating one finding against the deterministic rules."""

    finding: FindingCandidate | None
    decisions: tuple[QualityDecision, ...]
    rejection: RejectedFinding | None = None

    @property
    def accepted(self) -> bool:
        return self.finding is not None


def format_quality_snapshot(finding: FindingCandidate) -> str:
    """Readable snapshot of the attributes quality rules may calibrate."""
    return (
        f"severity={finding.severity.value}; "
        f"confidence={finding.confidence:.2f}; "
        f"certainty={finding.certainty.value}"
    )


def _as_candidate(finding: FindingCandidate | ReviewFinding) -> FindingCandidate:
    if isinstance(finding, ReviewFinding):
        return FindingCandidate.model_validate(finding.model_dump(exclude={"id", "source_chunk"}))
    return finding


def _decision(
    finding: FindingCandidate,
    *,
    chunk_index: int | None,
    stage: str,
    action: QualityAction,
    original: str,
    adjusted: str,
    explanation: str,
    field: str = "",
    kept_location: str = "",
) -> QualityDecision:
    return QualityDecision(
        title=finding.title,
        file_path=finding.file_path,
        line=finding.line,
        category=finding.category.value,
        source_agent=finding.source_agent,
        chunk_index=chunk_index,
        stage=stage,
        action=action,
        original_value=original,
        adjusted_value=adjusted,
        explanation=explanation,
        field=field,
        kept_location=kept_location,
    )


def _rejected(
    finding: FindingCandidate,
    *,
    chunk_index: int | None,
    stage: str,
    reason: str,
) -> RejectedFinding:
    return RejectedFinding(
        title=finding.title,
        file_path=finding.file_path,
        line=finding.line,
        category=finding.category.value,
        stage=stage,
        reason=reason,
        source_agent=finding.source_agent,
        chunk_index=chunk_index,
    )


def _reject(
    current: FindingCandidate,
    initial_snapshot: str,
    decisions: list[QualityDecision],
    *,
    chunk_index: int | None,
    stage: str,
    reason: str,
) -> FindingQualityResult:
    decisions.append(
        _decision(
            current,
            chunk_index=chunk_index,
            stage=stage,
            action=QualityAction.REJECTED,
            original=initial_snapshot,
            adjusted="rejected",
            explanation=reason,
            field="finding",
        )
    )
    return FindingQualityResult(
        finding=None,
        decisions=tuple(decisions),
        rejection=_rejected(current, chunk_index=chunk_index, stage=stage, reason=reason),
    )


def _shorten(text: str, limit: int = 80) -> str:
    cleaned = " ".join((text or "").split())
    return cleaned if len(cleaned) <= limit else cleaned[: limit - 3] + "..."


def evaluate_finding(
    finding: FindingCandidate | ReviewFinding,
    context: ReviewContext,
    *,
    chunk_index: int | None,
    min_confidence: float,
) -> FindingQualityResult:
    """Apply all deterministic evidence/calibration rules to one finding."""
    current = _as_candidate(finding)
    initial_snapshot = format_quality_snapshot(current)
    decisions: list[QualityDecision] = []

    # --- 1. Evidence and location must be supported by the actual diff -------
    index = _find_file_index(current.file_path, context)
    if index is None:
        reason = f"File '{current.file_path}' is not one of the changed files in this review."
        return _reject(
            current, initial_snapshot, decisions,
            chunk_index=chunk_index, stage="evidence-validation", reason=reason,
        )

    mapping = index.target_lines if current.side == LineSide.TARGET else index.base_lines
    record = mapping.get(current.line)
    if record is None:
        reason = (
            f"Line {current.line} on the {current.side.value} side of '{index.path}' "
            "is not part of the diff shown for this review."
        )
        return _reject(
            current, initial_snapshot, decisions,
            chunk_index=chunk_index, stage="evidence-validation", reason=reason,
        )

    if not _evidence_matches(current.code_evidence, record.content):
        reason = (
            f"Quoted code evidence '{_shorten(current.code_evidence)}' does not match "
            f"line {current.line} of '{index.path}' "
            f"('{_shorten(record.content)}'); the claim is unsupported by the diff."
        )
        return _reject(
            current, initial_snapshot, decisions,
            chunk_index=chunk_index, stage="evidence-validation", reason=reason,
        )

    # Keep the canonical path/evidence after validation (the model may have
    # used an alternate path spelling or included the diff marker).
    canonical_evidence = record.content.strip()
    if current.file_path != index.path or current.code_evidence != canonical_evidence:
        current = current.model_copy(
            update={"file_path": index.path, "code_evidence": canonical_evidence}
        )

    # --- 2. Changed line vs unchanged context line ---------------------------
    evidence_changed_line = record.kind != LINE_CONTEXT
    if not evidence_changed_line:
        before = current
        adjusted_confidence = round(
            min(current.confidence, UNCHANGED_CONTEXT_CONFIDENCE_CAP), 3
        )
        adjusted_severity = _SEVERITY_ONE_STEP_DOWN[current.severity]
        current = current.model_copy(
            update={
                "certainty": Certainty.POTENTIAL,
                "confidence": adjusted_confidence,
                "severity": adjusted_severity,
            }
        )
        decisions.append(
            _decision(
                before,
                chunk_index=chunk_index,
                stage="evidence-validation",
                action=QualityAction.ADJUSTED,
                original=format_quality_snapshot(before),
                adjusted=format_quality_snapshot(current),
                explanation=(
                    f"Finding references unchanged context line {current.line} of "
                    f"'{index.path}', which is not a changed line; certainty set to potential, "
                    f"confidence capped at {UNCHANGED_CONTEXT_CONFIDENCE_CAP:.2f} and severity "
                    f"reduced from {before.severity.value} to {current.severity.value}."
                ),
                field="evidence",
            )
        )

    # --- 3. Missing Tests findings and incomplete test inspection ------------
    if current.category == FindingCategory.MISSING_TESTS and not context.test_inspection.complete:
        before = current
        cap = round(min(current.confidence, INCOMPLETE_TEST_INSPECTION_CONFIDENCE_CAP), 3)
        current = current.model_copy(
            update={"certainty": Certainty.POTENTIAL, "confidence": cap}
        )
        changed = (
            before.certainty != current.certainty or before.confidence != current.confidence
        )
        detail = (
            context.test_inspection.limitations[0]
            if context.test_inspection.limitations
            else "test file inspection was incomplete"
        )
        decisions.append(
            _decision(
                before,
                chunk_index=chunk_index,
                stage="test-inspection",
                action=QualityAction.ADJUSTED if changed else QualityAction.ACCEPTED,
                original=format_quality_snapshot(before),
                adjusted=format_quality_snapshot(current),
                explanation=(
                    "Missing Tests finding cannot be confirmed while test file inspection is "
                    f"incomplete ({detail}); certainty is potential and confidence is capped at "
                    f"{INCOMPLETE_TEST_INSPECTION_CONFIDENCE_CAP:.2f}."
                ),
                field="certainty" if changed else "",
            )
        )

    # --- 4. Certainty calibration (never upgrade; Security exempt) -----------
    if (
        current.category != FindingCategory.SECURITY
        and current.certainty == Certainty.CONFIRMED
        and current.confidence < CONFIRMED_MIN_CONFIDENCE
    ):
        before = current
        current = current.model_copy(update={"certainty": Certainty.POTENTIAL})
        decisions.append(
            _decision(
                before,
                chunk_index=chunk_index,
                stage="confidence-calibration",
                action=QualityAction.ADJUSTED,
                original=format_quality_snapshot(before),
                adjusted=format_quality_snapshot(current),
                explanation=(
                    f"Certainty downgraded from confirmed to potential: confidence "
                    f"{current.confidence:.2f} is below {CONFIRMED_MIN_CONFIDENCE:.2f}, which is "
                    "needed to support a confirmed claim."
                ),
                field="certainty",
            )
        )

    # --- 5. Severity calibration (only ever reduces severity) ----------------
    if current.category != FindingCategory.SECURITY:
        before = current
        new_severity = current.severity
        reasons: list[str] = []
        if current.severity == Severity.CRITICAL and (
            current.certainty != Certainty.CONFIRMED
            or current.confidence < CRITICAL_MIN_CONFIDENCE
        ):
            new_severity = Severity.HIGH
            reasons.append(
                "critical severity requires confirmed certainty and confidence "
                f">= {CRITICAL_MIN_CONFIDENCE:.2f}"
            )
        elif (
            current.severity == Severity.HIGH
            and current.certainty == Certainty.POTENTIAL
            and current.confidence < CONFIRMED_MIN_CONFIDENCE
        ):
            new_severity = Severity.MEDIUM
            reasons.append(
                f"high severity on a potential finding requires confidence >= "
                f"{CONFIRMED_MIN_CONFIDENCE:.2f}"
            )
        if new_severity != current.severity:
            current = current.model_copy(update={"severity": new_severity})
            decisions.append(
                _decision(
                    before,
                    chunk_index=chunk_index,
                    stage="severity-calibration",
                    action=QualityAction.ADJUSTED,
                    original=format_quality_snapshot(before),
                    adjusted=format_quality_snapshot(current),
                    explanation=(
                        f"Severity calibrated from {before.severity.value} to "
                        f"{current.severity.value}: {'; '.join(reasons)}. Certainty is never "
                        "increased without evidence."
                    ),
                    field="severity",
                )
            )

    # --- 6. Configurable minimum-confidence threshold -------------------------
    if current.confidence < min_confidence:
        if current.category == FindingCategory.SECURITY:
            decisions.append(
                _decision(
                    current,
                    chunk_index=chunk_index,
                    stage="confidence-threshold",
                    action=QualityAction.PRESERVED,
                    original=initial_snapshot,
                    adjusted=format_quality_snapshot(current),
                    explanation=(
                        f"Security finding preserved: confidence {current.confidence:.2f} is below "
                        f"the configured minimum {min_confidence:.2f}, but Security findings are "
                        "never suppressed or downgraded solely for low confidence."
                    ),
                    field="finding",
                )
            )
            return FindingQualityResult(
                finding=current, decisions=tuple(decisions), rejection=None
            )
        reason = (
            f"Confidence {current.confidence:.2f} is below the configured minimum threshold "
            f"{min_confidence:.2f} for {current.category.value} findings."
        )
        return _reject(
            current, initial_snapshot, decisions,
            chunk_index=chunk_index, stage="confidence-threshold", reason=reason,
        )

    # --- Final accepted decision (summary of original -> final values) -------
    support = "changed line" if evidence_changed_line else "unchanged context line (downgraded)"
    decisions.append(
        _decision(
            current,
            chunk_index=chunk_index,
            stage="quality-review",
            action=QualityAction.ACCEPTED,
            original=initial_snapshot,
            adjusted=format_quality_snapshot(current),
            explanation=(
                f"Finding accepted after deterministic quality checks; evidence matches "
                f"{support} {current.line} of '{index.path}' and confidence "
                f"{current.confidence:.2f} meets the minimum {min_confidence:.2f}."
            ),
            field="finding",
        )
    )
    return FindingQualityResult(finding=current, decisions=tuple(decisions), rejection=None)


def duplicate_decision(
    removal: DuplicateRemoval,
    *,
    chunk_index: int | None = None,
) -> QualityDecision:
    """Build an auditable quality decision for one removed duplicate/overlap."""
    source = removal.source if removal.source is not None else chunk_index
    removed = removal.finding
    kept = removal.kept
    kept_location = f"{kept.file_path}:{kept.line}"
    chunk_note = ""
    if source is not None and removal.kept_source is not None:
        chunk_note = (
            f" Removed finding came from chunk {source}; kept finding came from "
            f"chunk {removal.kept_source}."
        )
    return QualityDecision(
        title=removed.title,
        file_path=removed.file_path,
        line=removed.line,
        category=removed.category.value,
        source_agent=removed.source_agent,
        chunk_index=source,
        stage="duplicate-detection",
        action=QualityAction.DUPLICATE,
        original_value=(
            f"{format_quality_snapshot(removed)} at {removed.file_path}:{removed.line} "
            f"('{removed.title}')"
        ),
        adjusted_value=(
            f"removed; kept {format_quality_snapshot(kept)} at {kept_location} "
            f"('{kept.title}')"
        ),
        explanation=(
            f"Removed duplicate/overlap: {removal.reason}. Kept the finding with the higher "
            f"severity/confidence score.{chunk_note}"
        ),
        field="finding",
        kept_location=kept_location,
    )


def apply_max_findings(
    entries: list[tuple[int | None, FindingCandidate]],
    max_findings: int,
) -> tuple[list[tuple[int | None, FindingCandidate]], list[QualityDecision]]:
    """Prioritize findings and enforce the configured maximum finding count.

    Returns ``(kept_entries, trimmed_decisions)``. Entries are sorted by the
    deterministic priority key (severity, then confidence, ...); entries beyond
    ``max_findings`` are dropped and each gets a ``trimmed`` quality decision
    that preserves its source chunk attribution.
    """
    ordered = sorted(entries, key=lambda item: priority_sort_key(item[1]))
    limit = max(0, int(max_findings))
    kept = ordered[:limit]
    trimmed_entries = ordered[limit:]
    decisions: list[QualityDecision] = []
    for source, finding in trimmed_entries:
        decisions.append(
            QualityDecision(
                title=finding.title,
                file_path=finding.file_path,
                line=finding.line,
                category=finding.category.value,
                source_agent=finding.source_agent,
                chunk_index=source,
                stage="max-findings",
                action=QualityAction.TRIMMED,
                original_value=(
                    f"{format_quality_snapshot(finding)} at {finding.file_path}:{finding.line}"
                ),
                adjusted_value="removed (maximum finding count reached)",
                explanation=(
                    f"Removed because the review reached the configured maximum of "
                    f"{limit} finding(s); higher severity/confidence findings were kept first."
                ),
                field="finding",
            )
        )
    return kept, decisions
