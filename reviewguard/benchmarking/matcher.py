"""Deterministic, explainable finding-to-ground-truth matching for Phase 6."""

from __future__ import annotations

import re
from collections import Counter
from typing import Sequence

from reviewguard.agents.schemas import ReviewFinding
from reviewguard.benchmarking.models import (
    BenchmarkGroundTruth,
    MatchDecision,
    MatchingConfig,
    MatchingResult,
)

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def _normalise_path(path: str) -> str:
    text = (path or "").replace("\\", "/").strip()
    while text.startswith("./"):
        text = text[2:]
    return text.lower()


def text_similarity(predicted_text: str, ground_truth_text: str) -> float:
    """Deterministic token Jaccard similarity between two text snippets."""
    left = set(_TOKEN_RE.findall((predicted_text or "").lower()))
    right = set(_TOKEN_RE.findall((ground_truth_text or "").lower()))
    if not left and not right:
        return 0.0
    union = left | right
    if not union:
        return 0.0
    return round(len(left & right) / len(union), 4)


def _line_distance(line: int, start: int, end: int) -> int:
    if start <= line <= end:
        return 0
    return min(abs(line - start), abs(line - end))


def _category_compatible(
    predicted_value: str,
    truth: BenchmarkGroundTruth,
    config: MatchingConfig,
) -> bool:
    if not config.require_category_match:
        return True
    expected = truth.category.value
    if predicted_value == expected:
        return True
    allowed = {
        str(item)
        for item in config.category_compatibility.get(expected, [])
    }
    return predicted_value in allowed


def _candidate_reason(
    finding: ReviewFinding,
    truth: BenchmarkGroundTruth,
    *,
    config: MatchingConfig,
    similarity: float,
    line_distance: int,
) -> str | None:
    """Return None when the pair qualifies, otherwise a concise reason."""
    if _normalise_path(finding.file_path) != _normalise_path(truth.file_path):
        return (
            f"file mismatch: predicted {finding.file_path!r}, "
            f"expected {truth.file_path!r}"
        )
    if line_distance > config.line_tolerance:
        return (
            f"line {finding.line} is {line_distance} line(s) from expected range "
            f"{truth.line_start}-{truth.line_end} (tolerance {config.line_tolerance})"
        )
    if not _category_compatible(finding.category.value, truth, config):
        return (
            f"category mismatch: predicted {finding.category.value!r}, "
            f"expected {truth.category.value!r}"
        )
    if similarity < config.min_text_similarity:
        return (
            f"text similarity {similarity:.2f} is below configured minimum "
            f"{config.min_text_similarity:.2f}"
        )
    return None


def match_findings(
    predictions: Sequence[ReviewFinding],
    ground_truths: Sequence[BenchmarkGroundTruth],
    *,
    default_config: MatchingConfig | None = None,
) -> MatchingResult:
    """Match predictions to ground truths one-to-one, deterministically.

    Each ground truth uses its own ``matching`` configuration (falling back to
    ``default_config``). Candidate pairs are ranked by line proximity, text
    similarity and stable indices, then selected greedily so neither a
    prediction nor a ground truth can be used more than once. Extra duplicate
    predictions remain unmatched and count as false positives.
    """
    fallback = default_config or MatchingConfig()
    candidates: list[tuple[float, int, int, float, int, int, MatchDecision]] = []

    for gt_index, truth in enumerate(ground_truths):
        config = truth.matching or fallback
        config_label = "per-ground-truth" if truth.matching is not None else "default"
        for pred_index, finding in enumerate(predictions):
            distance = _line_distance(finding.line, truth.line_start, truth.line_end)
            similarity = text_similarity(
                f"{finding.title} {finding.description}",
                truth.explanation,
            )
            reason = _candidate_reason(
                finding,
                truth,
                config=config,
                similarity=similarity,
                line_distance=distance,
            )
            if reason is not None:
                continue
            score = round(similarity + (1.0 / (1 + distance)), 4)
            decision = MatchDecision(
                matched=True,
                ground_truth_index=gt_index,
                predicted_id=finding.id,
                predicted_file=finding.file_path,
                predicted_line=finding.line,
                predicted_category=finding.category.value,
                ground_truth_file=truth.file_path,
                ground_truth_line_start=truth.line_start,
                ground_truth_line_end=truth.line_end,
                ground_truth_category=truth.category.value,
                line_distance=distance,
                text_similarity=similarity,
                score=score,
                reason=(
                    f"matched {finding.file_path}:{finding.line} to ground truth "
                    f"{gt_index} ({truth.file_path}:{truth.line_start}-{truth.line_end}); "
                    f"line distance {distance}, text similarity {similarity:.2f} "
                    f"({config_label} matching rules)"
                ),
            )
            candidates.append((score, -distance, -similarity, similarity, pred_index, gt_index, decision))

    # Sort best score first, then closest line, then highest similarity, then
    # stable prediction/ground-truth order.
    candidates.sort(key=lambda item: (-item[0], -item[1], -item[2], item[3], item[4], item[5]))

    used_predictions: set[int] = set()
    used_ground_truths: set[int] = set()
    selected: list[tuple[int, int, MatchDecision]] = []
    for item in candidates:
        pred_index = item[4]
        gt_index = item[5]
        if pred_index in used_predictions or gt_index in used_ground_truths:
            continue
        used_predictions.add(pred_index)
        used_ground_truths.add(gt_index)
        selected.append((pred_index, gt_index, item[6]))

    # Keep matched decisions in prediction order for readable reports.
    selected.sort(key=lambda item: (item[0], item[1]))
    matched = [decision for _, _, decision in selected]

    # A prediction is a duplicate when an earlier prediction already has the
    # same file/line/side/category key. Only the extra copy is counted; the
    # first copy is either matched or an ordinary false positive.
    seen_keys: Counter[tuple[str, int, str, str]] = Counter()
    unmatched_predictions: list[MatchDecision] = []
    duplicate_predictions = 0
    for pred_index, finding in enumerate(predictions):
        key = (
            _normalise_path(finding.file_path),
            finding.line,
            finding.side.value,
            finding.category.value,
        )
        seen_keys[key] += 1
        if pred_index in used_predictions:
            continue
        is_duplicate = seen_keys[key] > 1
        if is_duplicate:
            duplicate_predictions += 1
        reasons: list[str] = []
        if is_duplicate:
            reasons.append("duplicate prediction at the same file/line/side/category")
        config_for_gt: list[tuple[int, BenchmarkGroundTruth, str]] = []
        for gt_index, truth in enumerate(ground_truths):
            config = truth.matching or fallback
            distance = _line_distance(finding.line, truth.line_start, truth.line_end)
            similarity = text_similarity(
                f"{finding.title} {finding.description}",
                truth.explanation,
            )
            why = _candidate_reason(
                finding,
                truth,
                config=config,
                similarity=similarity,
                line_distance=distance,
            )
            if why is None:
                if gt_index in used_ground_truths:
                    why = f"ground truth {gt_index} was already matched by a better prediction"
                else:
                    why = "pair was not selected"
            config_for_gt.append((gt_index, truth, why))
        if config_for_gt:
            reasons.extend(
                f"ground truth {idx}: {why}" for idx, _, why in config_for_gt[:4]
            )
        if not reasons:
            reasons.append("no ground truth was defined for this case")
        unmatched_predictions.append(
            MatchDecision(
                matched=False,
                predicted_id=finding.id,
                predicted_file=finding.file_path,
                predicted_line=finding.line,
                predicted_category=finding.category.value,
                reason="; ".join(reasons),
            )
        )

    unmatched_ground_truth: list[MatchDecision] = []
    for gt_index, truth in enumerate(ground_truths):
        if gt_index in used_ground_truths:
            continue
        config = truth.matching or fallback
        near = []
        for pred_index, finding in enumerate(predictions):
            distance = _line_distance(finding.line, truth.line_start, truth.line_end)
            similarity = text_similarity(
                f"{finding.title} {finding.description}",
                truth.explanation,
            )
            why = _candidate_reason(
                finding,
                truth,
                config=config,
                similarity=similarity,
                line_distance=distance,
            )
            if why is not None:
                near.append(f"{finding.id}: {why}")
        reason = (
            "no prediction satisfied the matching rules for ground truth "
            f"{truth.file_path}:{truth.line_start}-{truth.line_end}"
        )
        if near:
            reason += " (" + "; ".join(near[:4]) + ")"
        unmatched_ground_truth.append(
            MatchDecision(
                matched=False,
                ground_truth_index=gt_index,
                ground_truth_file=truth.file_path,
                ground_truth_line_start=truth.line_start,
                ground_truth_line_end=truth.line_end,
                ground_truth_category=truth.category.value,
                reason=reason,
            )
        )

    return MatchingResult(
        matches=matched,
        unmatched_predictions=unmatched_predictions,
        unmatched_ground_truth=unmatched_ground_truth,
        duplicate_predictions=duplicate_predictions,
    )
