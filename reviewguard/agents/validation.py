"""Verify AI findings against the real diff before they enter a review.

Local models sometimes name a file or line that is not part of the diff, or
quote code that is not on the line they mention. Every finding is therefore
checked against the parsed diff:

1. the file path must be one of the changed files,
2. the line number must exist on the requested side (base or target) of that
   file's diff hunks,
3. the quoted code evidence must match the actual line content. If the line
   number is wrong but the evidence uniquely identifies another diff line, the
   finding is moved to that real line (and logged). If nothing matches, the
   finding is rejected instead of being shown as a real issue.

Only after passing these checks does a draft become a ``FindingCandidate``
with the exact base and target line numbers taken from the diff.
"""

from __future__ import annotations

import logging

from reviewguard.agents.context import FileIndex, LineRecord, ReviewContext
from reviewguard.agents.schemas import (
    FindingCandidate,
    FindingCategory,
    FindingDraft,
    LineSide,
)

logger = logging.getLogger(__name__)


class FindingValidationError(ValueError):
    """A model finding could not be matched to real changed code."""


def _normalise_path(path: str) -> str:
    """Normalise a path reported by a model (slashes, quotes, ``a/``/``b/``)."""
    text = (path or "").strip().strip("`").strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ("'", '"'):
        text = text[1:-1]
    text = text.replace("\\", "/").strip()
    while text.startswith("./"):
        text = text[2:]
    return text.strip("/")


def _find_file_index(path: str, context: ReviewContext) -> FileIndex | None:
    """Match a reported file path to a changed file (exact, prefixed, basename)."""
    normalised = _normalise_path(path)
    if not normalised:
        return None

    candidates = [normalised]
    if normalised.startswith(("a/", "b/")):
        candidates.append(normalised[2:])

    indexes = list(context.file_indexes)
    for candidate in candidates:
        for index in indexes:
            actual_paths = (index.new_path, index.old_path)
            if any(actual and _normalise_path(actual) == candidate for actual in actual_paths):
                return index

    for candidate in candidates:
        lowered = candidate.lower()
        for index in indexes:
            actual_paths = (index.new_path, index.old_path)
            if any(actual and _normalise_path(actual).lower() == lowered for actual in actual_paths):
                return index

    # Last resort for small models that only mention the file name. Only accept
    # it when exactly one changed file has that name, otherwise it is ambiguous.
    basename = candidates[-1].rsplit("/", 1)[-1].lower()
    matches: list[FileIndex] = []
    seen: set[int] = set()
    for index in indexes:
        actual_paths = (index.new_path, index.old_path)
        if any(
            actual and _normalise_path(actual).rsplit("/", 1)[-1].lower() == basename
            for actual in actual_paths
        ):
            if id(index) not in seen:
                matches.append(index)
                seen.add(id(index))
    if len(matches) == 1:
        return matches[0]
    return None


def _normalise_code(text: str) -> str:
    """Collapse whitespace so indentation differences do not cause false rejects."""
    return " ".join((text or "").split()).strip()


def _evidence_variants(evidence: str) -> list[str]:
    """Reasonable ways a model might quote a diff line."""
    raw = (evidence or "").strip().strip("`").strip()
    variants = [raw]
    for prefix in ("+ ", "- ", "| ", "> "):
        if raw.startswith(prefix):
            variants.append(raw[len(prefix):].strip())
    if "| " in raw:
        variants.append(raw.split("| ", 1)[1].strip())
    return [variant for variant in variants if variant]


def _evidence_matches(evidence: str, actual_content: str) -> bool:
    """Loose but meaningful comparison of quoted code with a real diff line."""
    actual = _normalise_code(actual_content)
    if not actual:
        return False
    for variant in _evidence_variants(evidence):
        quoted = _normalise_code(variant)
        if not quoted:
            continue
        if quoted == actual:
            return True
        if len(quoted) >= 4 and quoted in actual:
            return True
        if len(actual) >= 4 and actual in quoted:
            return True
    return False


def _best_evidence_match(
    evidence: str,
    mapping: dict[int, LineRecord],
    preferred_line: int,
) -> tuple[int, LineRecord] | None:
    """Find the diff line whose code matches ``evidence``, closest to ``preferred_line``."""
    matches = [
        (line_number, record)
        for line_number, record in sorted(mapping.items())
        if _evidence_matches(evidence, record.content)
    ]
    if not matches:
        return None
    return min(matches, key=lambda item: (abs(item[0] - preferred_line), item[0]))


def validate_finding(
    draft: FindingDraft,
    context: ReviewContext,
    *,
    source_agent: str,
    category_override: FindingCategory | None = None,
) -> FindingCandidate:
    """Turn a model draft into a ``FindingCandidate`` or raise ``FindingValidationError``."""
    index = _find_file_index(draft.file_path, context)
    if index is None:
        raise FindingValidationError(
            f"File '{draft.file_path}' is not one of the changed files in this diff."
        )

    side = draft.side
    mapping = index.target_lines if side == LineSide.TARGET else index.base_lines
    other_side = LineSide.BASE if side == LineSide.TARGET else LineSide.TARGET
    other_mapping = index.base_lines if side == LineSide.TARGET else index.target_lines

    if not mapping and other_mapping:
        # For an added file there is only a target side, for a deleted file only
        # a base side. Use the side that actually exists.
        side, mapping = other_side, other_mapping
    if not mapping:
        raise FindingValidationError(f"File '{index.path}' has no line-level diff to verify the finding against.")

    requested_line = draft.line
    chosen_line: int | None = None
    record: LineRecord | None = None
    matched = mapping.get(requested_line)
    if matched is not None and _evidence_matches(draft.code_evidence, matched.content):
        chosen_line, record = requested_line, matched

    if record is None:
        found = _best_evidence_match(draft.code_evidence, mapping, requested_line)
        if found is None and other_mapping:
            found_other = _best_evidence_match(draft.code_evidence, other_mapping, requested_line)
            if found_other is not None:
                side, mapping = other_side, other_mapping
                found = found_other
        if found is None:
            if matched is not None:
                raise FindingValidationError(
                    f"Code evidence does not match line {requested_line} of '{index.path}'."
                )
            raise FindingValidationError(
                f"Line {requested_line} is not in the diff for '{index.path}' and the quoted code "
                "could not be found in that file's diff."
            )
        chosen_line, record = found

    assert chosen_line is not None and record is not None  # for type checkers
    if chosen_line != requested_line or side != draft.side:
        logger.info(
            "Adjusted finding location for '%s' from %s:%s (%s) to %s:%s (%s) based on the code evidence.",
            draft.title,
            draft.file_path,
            requested_line,
            draft.side.value,
            index.path,
            chosen_line,
            side.value,
        )

    if side == LineSide.TARGET:
        target_line = record.new_line
        base_line = record.old_line
        primary_line = target_line
    else:
        base_line = record.old_line
        target_line = record.new_line
        primary_line = base_line
    if primary_line is None:  # pragma: no cover - a line map key always has this line
        raise FindingValidationError(f"Could not determine the line number in '{index.path}'.")

    return FindingCandidate(
        category=category_override or draft.category,
        title=draft.title.strip(),
        description=draft.description.strip(),
        file_path=index.path,
        line=primary_line,
        side=side,
        base_line=base_line,
        target_line=target_line,
        severity=draft.severity,
        confidence=draft.confidence,
        certainty=draft.certainty,
        code_evidence=record.content.strip(),
        recommended_fix=draft.recommended_fix.strip(),
        source_agent=source_agent,
    )
