"""Benchmark metrics: TP/FP/FN/TN, precision, recall, F1 and proxy FPR.

Zero-denominator conventions are documented and reflected in
``BenchmarkMetrics.limitations``. The FPR uses a transparent line-level proxy
and must not be interpreted as a universal code-review false-positive rate.
"""

from __future__ import annotations

from reviewguard.agents.schemas import LineSide, ReviewFinding
from reviewguard.analysis.diff_analyzer import (
    LINE_ADDED,
    LINE_REMOVED,
    DiffAnalysis,
)
from reviewguard.benchmarking.models import (
    METRIC_FORMULAS,
    METRIC_LIMITATIONS,
    BenchmarkGroundTruth,
    BenchmarkMetrics,
    MatchingResult,
)


def compute_metrics(tp: int, fp: int, fn: int, tn: int) -> BenchmarkMetrics:
    """Calculate metrics from raw counts using documented zero rules."""
    if min(tp, fp, fn, tn) < 0:
        raise ValueError("TP, FP, FN and TN must be non-negative")

    def safe_ratio(numerator: float, denominator: float) -> float:
        return numerator / denominator if denominator else 0.0

    precision = safe_ratio(tp, tp + fp)
    recall = safe_ratio(tp, tp + fn)
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0.0
    )
    fpr = safe_ratio(fp, fp + tn)
    return BenchmarkMetrics(
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        precision=round(precision, 6),
        recall=round(recall, 6),
        f1=round(f1, 6),
        fpr=round(fpr, 6),
        formulas=dict(METRIC_FORMULAS),
        limitations=list(METRIC_LIMITATIONS),
    )


def eligible_changed_line_keys(analysis: DiffAnalysis) -> set[tuple[str, LineSide, int]]:
    """Changed (added/removed) lines eligible for the line-level TN proxy."""
    keys: set[tuple[str, LineSide, int]] = set()
    for file_diff in analysis.files:
        path = file_diff.new_path or file_diff.old_path or ""
        for hunk in file_diff.hunks:
            for line in hunk.lines:
                if line.kind == LINE_ADDED and line.new_line is not None:
                    keys.add((path, LineSide.TARGET, line.new_line))
                elif line.kind == LINE_REMOVED and line.old_line is not None:
                    keys.add((path, LineSide.BASE, line.old_line))
    return keys


def _finding_side(finding: ReviewFinding) -> LineSide:
    return finding.side


def _finding_changed_key(finding: ReviewFinding) -> tuple[str, LineSide, int] | None:
    line = finding.target_line if finding.side == LineSide.TARGET else finding.base_line
    if line is None:
        line = finding.line
    return (finding.file_path, _finding_side(finding), line)


def _line_key_from_ground_truth(
    truth: BenchmarkGroundTruth,
) -> set[tuple[str, LineSide, int]]:
    # Ground truth line references in the dataset are target-side lines for the
    # evaluated bug commit. Also exclude the same numeric lines on the base
    # side for a modified line, because the diff may represent the bug line as
    # a removed/added pair.
    return {
        (truth.file_path, LineSide.TARGET, line)
        for line in range(truth.line_start, truth.line_end + 1)
    } | {
        (truth.file_path, LineSide.BASE, line)
        for line in range(truth.line_start, truth.line_end + 1)
    }


def calculate_case_metrics(
    *,
    matching: MatchingResult,
    findings: list[ReviewFinding],
    ground_truths: list[BenchmarkGroundTruth],
    analysis: DiffAnalysis,
) -> tuple[BenchmarkMetrics, int, int, int]:
    """Calculate case counts and the transparent line-level TN proxy.

    Returns ``(metrics, changed_lines_total, eligible_non_gt_lines,
    flagged_eligible_lines)``.
    """
    tp = len(matching.matches)
    fp = len(matching.unmatched_predictions)
    fn = len(matching.unmatched_ground_truth)

    eligible = eligible_changed_line_keys(analysis)
    total = len(eligible)
    gt_keys: set[tuple[str, LineSide, int]] = set()
    for truth in ground_truths:
        gt_keys |= _line_key_from_ground_truth(truth)
    eligible_non_gt = eligible - gt_keys

    flagged = {
        key
        for finding in findings
        if (key := _finding_changed_key(finding)) is not None and key in eligible_non_gt
    }
    tn = len(eligible_non_gt - flagged)
    metrics = compute_metrics(tp=tp, fp=fp, fn=fn, tn=tn)
    return metrics, total, len(eligible_non_gt), len(flagged)


def aggregate_metrics(case_metrics: list[BenchmarkMetrics]) -> BenchmarkMetrics:
    """Sum raw counts from cases and recalculate aggregate metrics."""
    tp = sum(item.tp for item in case_metrics)
    fp = sum(item.fp for item in case_metrics)
    fn = sum(item.fn for item in case_metrics)
    tn = sum(item.tn for item in case_metrics)
    return compute_metrics(tp=tp, fp=fp, fn=fn, tn=tn)
