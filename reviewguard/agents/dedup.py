"""Duplicate/overlap removal and ordering for review findings.

Findings from different agents (and from overlapping diff chunks) can describe
the same problem more than once. Two findings are treated as duplicates when
they point at the same line in the same changed file and either

* belong to the same review category, or
* describe the issue with very similar wording (token overlap).

Phase 5 also detects overlapping findings: same file, side and category on
adjacent lines (or the same line) with very similar wording or identical code
evidence. Overlap detection only merges findings that clearly describe the
same defect, so distinct issues on different lines are kept.

The more severe (then more confident) finding is kept. Every removal carries a
reason and the source chunk of both findings so the review can record an
auditable quality decision. The Final Review Agent never has to remove
duplicates itself, which keeps that step deterministic and testable even when
the local model is small.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from reviewguard.agents.schemas import (
    CATEGORY_ORDER,
    SEVERITY_RANK,
    FindingCandidate,
    FindingCategory,
)

# How far apart two same-category findings may be and still be considered an
# overlap of the same issue when their wording/evidence clearly matches.
OVERLAP_MAX_LINE_DISTANCE = 1

_WORD_RE = re.compile(r"[a-z0-9_]+")
_STOP_WORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "is", "it",
        "of", "on", "or", "that", "the", "this", "to", "with", "should", "could", "would",
        "may", "might", "can", "not", "no", "if", "when", "which", "using", "used",
    }
)


@dataclass(frozen=True)
class DuplicateRemoval:
    """One finding removed as a duplicate/overlap, with full attribution."""

    source: int | None
    finding: FindingCandidate
    kept: FindingCandidate
    kept_source: int | None
    reason: str


def _tokens(text: str) -> set[str]:
    return {word for word in _WORD_RE.findall((text or "").lower()) if word not in _STOP_WORDS}


def _similarity(left: str, right: str) -> float:
    """Jaccard similarity of the meaningful words in two texts."""
    left_tokens = _tokens(left)
    right_tokens = _tokens(right)
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


def _same_location(first: FindingCandidate, second: FindingCandidate) -> bool:
    return first.file_path == second.file_path and first.side == second.side and first.line == second.line


def _normalised_evidence(finding: FindingCandidate) -> str:
    return " ".join((finding.code_evidence or "").split()).strip()


def duplicate_reason(first: FindingCandidate, second: FindingCandidate) -> str | None:
    """Return why ``second`` duplicates ``first`` (or ``None`` when distinct)."""
    if first.file_path != second.file_path:
        return None
    if _same_location(first, second):
        if first.category == second.category:
            return "same file, side and line in the same category"
        if _similarity(first.title, second.title) >= 0.6:
            return "same file, side and line with similar title wording"
        if _similarity(first.description, second.description) >= 0.55:
            return "same file, side and line with similar description wording"
        return None

    if (
        first.side == second.side
        and first.category == second.category
        and abs(first.line - second.line) <= OVERLAP_MAX_LINE_DISTANCE
    ):
        evidence = _normalised_evidence(first)
        same_evidence = bool(evidence) and evidence == _normalised_evidence(second)
        title_similarity = _similarity(first.title, second.title)
        description_similarity = _similarity(first.description, second.description)
        if title_similarity >= 0.6 or description_similarity >= 0.55 or same_evidence:
            detail = "matching code evidence" if same_evidence else "similar wording"
            return (
                f"overlapping adjacent lines {first.line} and {second.line} in the same category "
                f"with {detail}"
            )
    return None


def _is_duplicate(first: FindingCandidate, second: FindingCandidate) -> bool:
    """Backwards-compatible boolean check used by early Phases/tests."""
    return duplicate_reason(first, second) is not None


def _keep_score(finding: FindingCandidate) -> tuple[int, float]:
    return (SEVERITY_RANK.get(finding.severity, 0), finding.confidence)


def priority_sort_key(finding: FindingCandidate) -> tuple:
    """Deterministic order: severity, then confidence (both highest first)."""
    try:
        category_index = CATEGORY_ORDER.index(finding.category)
    except ValueError:  # pragma: no cover - defensive
        category_index = len(CATEGORY_ORDER)
    return (
        -SEVERITY_RANK.get(finding.severity, 0),
        -finding.confidence,
        category_index,
        finding.file_path.lower(),
        finding.line,
        finding.title.lower(),
    )


def deduplicate_entries_detailed(
    entries: list[tuple[int | None, FindingCandidate]],
) -> tuple[list[tuple[int | None, FindingCandidate]], list[DuplicateRemoval]]:
    """Deduplicate findings while preserving source chunk attribution and reasons.

    Returns ``(kept_entries, removals)``. Every removal records which finding
    was dropped, which one was kept, both source chunks and why.
    """
    kept: list[tuple[int | None, FindingCandidate]] = []
    removed: list[DuplicateRemoval] = []
    for source, finding in entries:
        duplicate_index: int | None = None
        reason: str | None = None
        for index, (_, existing) in enumerate(kept):
            candidate_reason = duplicate_reason(existing, finding)
            if candidate_reason is not None:
                duplicate_index = index
                reason = candidate_reason
                break
        if duplicate_index is None:
            kept.append((source, finding))
            continue
        existing_source, existing = kept[duplicate_index]
        if _keep_score(finding) > _keep_score(existing):
            removed.append(
                DuplicateRemoval(
                    source=existing_source,
                    finding=existing,
                    kept=finding,
                    kept_source=source,
                    reason=reason or "duplicate",
                )
            )
            kept[duplicate_index] = (source, finding)
        else:
            removed.append(
                DuplicateRemoval(
                    source=source,
                    finding=finding,
                    kept=existing,
                    kept_source=existing_source,
                    reason=reason or "duplicate",
                )
            )
    return kept, removed


def deduplicate_entries(
    entries: list[tuple[int | None, FindingCandidate]],
) -> tuple[list[tuple[int | None, FindingCandidate]], list[tuple[int | None, FindingCandidate]]]:
    """Deduplicate findings while preserving each finding's source chunk index.

    Returns ``(kept_entries, removed_entries)``. When a duplicate is kept over
    an earlier finding, the replaced finding is reported in ``removed_entries``
    so chunk-level statistics stay accurate.
    """
    kept, removals = deduplicate_entries_detailed(entries)
    return kept, [(removal.source, removal.finding) for removal in removals]


def deduplicate_findings(findings: list[FindingCandidate]) -> tuple[list[FindingCandidate], int]:
    """Remove obvious duplicates and return ``(kept, removed_count)``."""
    kept, removed = deduplicate_entries([(None, finding) for finding in findings])
    return [finding for _, finding in kept], len(removed)


def deduplicate_findings_detailed(
    findings: list[FindingCandidate],
) -> tuple[list[FindingCandidate], list[DuplicateRemoval]]:
    """Remove duplicates and return kept findings plus detailed removals."""
    kept, removals = deduplicate_entries_detailed([(None, finding) for finding in findings])
    return [finding for _, finding in kept], removals


def sort_findings(findings: list[FindingCandidate]) -> list[FindingCandidate]:
    """Return findings in their deterministic priority order."""
    return sorted(findings, key=priority_sort_key)


def category_counts(findings: list[FindingCandidate]) -> dict[str, int]:
    """Number of findings in each of the five review categories."""
    counts = {category.value: 0 for category in CATEGORY_ORDER}
    for finding in findings:
        counts[finding.category.value] = counts.get(finding.category.value, 0) + 1
    return counts
