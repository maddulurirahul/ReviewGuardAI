"""Markdown rendering for review and benchmark reports."""

from __future__ import annotations

import html
from typing import Any

from reviewguard.reporting.report_builder import (
    ReportDocument,
    build_report,
    grouping_helper_severity_order,
)

_SEVERITY_LABELS = {
    "critical": "Critical",
    "high": "High",
    "medium": "Medium",
    "low": "Low",
    "info": "Info",
}


def _coerce(report: ReportDocument | dict[str, Any] | Any) -> ReportDocument:
    if isinstance(report, ReportDocument):
        return report
    if isinstance(report, dict):
        return ReportDocument.model_validate(report)
    return build_report(report)


def _text(value: Any, *, default: str = "") -> str:
    """Escape untrusted text for inline Markdown while keeping it readable."""
    if value is None:
        return default
    text = str(value)
    if not text:
        return default
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = " ".join(part.strip() for part in text.split("\n") if part.strip())
    # Escape raw HTML so Markdown renderers cannot execute/inject markup.
    text = html.escape(text, quote=False)
    text = text.replace("|", "\\|")
    return text or default


def _cell(value: Any) -> str:
    return _text(value, default="-").replace("`", "\\`")


def _code(value: Any) -> str:
    return f"`{_cell(value)}`"


def _location(item: dict[str, Any]) -> str:
    path = item.get("file_path") or ""
    line = item.get("line")
    if path and line not in (None, ""):
        return f"{path}:{line}"
    return str(path or "-")


def _status_badge(document: ReportDocument) -> str:
    if document.status == "complete":
        return "COMPLETE"
    if document.status == "empty":
        return "EMPTY (no changes)"
    if document.status == "partial":
        return "PARTIAL - not all agents/chunks completed"
    if document.status == "failed":
        return "FAILED"
    return (document.status_label or document.status or "UNKNOWN").upper()


def _render_finding(index: int, finding: dict[str, Any]) -> list[str]:
    title = _text(finding.get("title") or finding.get("id") or "Untitled finding")
    lines = [f"#### {index}. {title}"]
    meta = [
        f"**Severity:** {_text(finding.get('severity') or 'unknown')}",
        f"**Category:** {_text(finding.get('category') or 'uncategorized')}",
        f"**Location:** {_code(_location(finding))}",
    ]
    if finding.get("certainty"):
        meta.append(f"**Certainty:** {_text(finding.get('certainty'))}")
    if finding.get("confidence") not in (None, ""):
        meta.append(f"**Confidence:** {_text(finding.get('confidence'))}")
    if finding.get("source_agent"):
        meta.append(f"**Source agent:** {_text(finding.get('source_agent'))}")
    if finding.get("source_chunk") not in (None, ""):
        meta.append(f"**Source chunk:** {_text(finding.get('source_chunk'))}")
    lines.append("")
    lines.append("  \n".join(meta))
    description = finding.get("description")
    if description:
        lines.extend(["", f"**Description:** {_text(description)}"])
    evidence = finding.get("code_evidence")
    if evidence:
        evidence_text = str(evidence)
        # Use a fence longer than any backtick run in the evidence so untrusted
        # code cannot terminate the block and inject Markdown/HTML.
        longest = 0
        run = 0
        for char in evidence_text:
            run = run + 1 if char == "`" else 0
            longest = max(longest, run)
        fence = "`" * max(3, longest + 1)
        lines.extend(["", "**Code evidence:**", "", f"{fence}text", evidence_text, fence])
    fix = finding.get("recommended_fix")
    if fix:
        lines.extend(["", f"**Recommended fix:** {_text(fix)}"])
    return lines


def _render_review_sections(document: ReportDocument) -> list[str]:
    lines: list[str] = []

    # -- summary ------------------------------------------------------------
    lines.extend(["## Executive summary", ""])
    summary = _text(document.summary) if document.summary else "No summary was recorded."
    lines.extend([summary, ""])
    counts = document.counts or {}
    metrics = document.metrics or {}
    metadata = document.metadata or {}
    review_type_label = metadata.get("review_type_label") or "Repository review"
    lines.extend(
        [
            "| Field | Value |",
            "| --- | --- |",
            f"| Status | **{_text(_status_badge(document))}** |",
            f"| Complete | {'yes' if document.complete else 'no'} |",
            f"| Review type | {_cell(review_type_label)} |",
            f"| Findings | {_cell(counts.get('finding_count', len(document.findings)))} |",
            f"| Rejected findings | {_cell(metrics.get('rejected_findings', counts.get('rejected_details', 0)))} |",
            f"| Quality decisions | {_cell(counts.get('quality_decisions', len(document.quality_decisions)))} |",
            f"| Duration | {_cell(_format_duration(metrics.get('duration_seconds')))} |",
            "",
        ]
    )

    # -- repository + commits ----------------------------------------------
    lines.extend(["## Repository and commits", ""])
    repository = document.repository or {}
    commits = document.commits or {}
    lines.extend(
        [
            "| Field | Value |",
            "| --- | --- |",
            f"| Repository | {_cell(repository.get('name'))} |",
            f"| Source | {_cell(repository.get('source'))} |",
            f"| Location | {_cell(repository.get('location'))} |",
            f"| Model | {_cell(document.model)} |",
        ]
    )
    for label, key in (("Base commit", "base"), ("Target commit", "target")):
        commit = commits.get(key) or {}
        sha = _text(commit.get("sha") or "-")
        title = _text(commit.get("title") or "")
        detail = f"{sha} - {title}" if title else sha
        lines.append(f"| {label} | {_cell(detail)} |")
    lines.append("")

    # -- findings -----------------------------------------------------------
    lines.extend(["## Findings by severity", ""])
    if not document.findings:
        lines.extend(["No accepted findings were recorded for this review.", ""])
    else:
        grouped: dict[str, list[dict[str, Any]]] = {}
        for finding in document.findings:
            grouped.setdefault(str(finding.get("severity") or "info").lower(), []).append(finding)
        for severity in grouping_helper_severity_order():
            items = grouped.get(severity, [])
            if not items:
                continue
            lines.extend([f"### {_SEVERITY_LABELS.get(severity, severity.title())} ({len(items)})", ""])
            for index, finding in enumerate(items, start=1):
                lines.extend(_render_finding(index, finding))
                lines.append("")
        extra = sorted(key for key in grouped if key not in grouping_helper_severity_order())
        for severity in extra:
            items = grouped[severity]
            lines.extend([f"### {_text(severity.title())} ({len(items)})", ""])
            for index, finding in enumerate(items, start=1):
                lines.extend(_render_finding(index, finding))
                lines.append("")

    # -- rejected findings --------------------------------------------------
    lines.extend(["## Rejected findings", ""])
    if not document.rejected_findings:
        lines.extend(["No rejected findings were recorded.", ""])
    else:
        lines.extend(
            [
                "| # | Title | Location | Stage | Reason |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for index, item in enumerate(document.rejected_findings, start=1):
            lines.append(
                f"| {index} | {_cell(item.get('title'))} | {_cell(_location(item))} | "
                f"{_cell(item.get('stage'))} | {_cell(item.get('reason'))} |"
            )
        lines.append("")

    # -- quality decisions --------------------------------------------------
    lines.extend(["## Quality decisions", ""])
    if not document.quality_decisions:
        lines.extend(["No quality decisions were recorded.", ""])
    else:
        lines.extend(
            [
                "| # | Title | Stage | Action | Original | Adjusted | Explanation |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for index, item in enumerate(document.quality_decisions, start=1):
            lines.append(
                f"| {index} | {_cell(item.get('title'))} | {_cell(item.get('stage'))} | "
                f"{_cell(item.get('action'))} | {_cell(item.get('original_value'))} | "
                f"{_cell(item.get('adjusted_value'))} | {_cell(item.get('explanation'))} |"
            )
        lines.append("")

    # -- agent + chunk status ----------------------------------------------
    lines.extend(["## Agent and chunk status", ""])
    lines.extend(["### Agent runs", ""])
    if not document.agent_runs:
        lines.extend(["No agent run details were recorded.", ""])
    else:
        lines.extend(["| Agent | Status | Duration (s) | Detail |", "| --- | --- | --- | --- |"])
        for run in document.agent_runs:
            lines.append(
                f"| {_cell(run.get('agent'))} | {_cell(run.get('status'))} | "
                f"{_cell(run.get('duration_seconds'))} | {_cell(run.get('detail'))} |"
            )
        lines.append("")
    failed_agents = counts.get("failed_agents") or []
    skipped_agents = counts.get("skipped_agents") or []
    if failed_agents:
        lines.append(f"**Failed agents:** {_text(', '.join(str(item) for item in failed_agents))}")
        lines.append("")
    if skipped_agents:
        lines.append(f"**Skipped agents:** {_text(', '.join(str(item) for item in skipped_agents))}")
        lines.append("")

    lines.extend(["### Review chunks", ""])
    if not document.chunks:
        lines.extend(["No chunk details were recorded.", ""])
    else:
        lines.extend(
            [
                "| Chunk | Status | Attempts | Files | Findings | Truncated | Detail |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for chunk in document.chunks:
            files = chunk.get("files") or []
            files_text = ", ".join(str(item) for item in files) if files else "-"
            lines.append(
                f"| {_cell(chunk.get('index'))} | {_cell(chunk.get('status'))} | "
                f"{_cell(chunk.get('attempts'))} | {_cell(files_text)} | "
                f"{_cell(chunk.get('finding_count'))} | "
                f"{'yes' if chunk.get('truncated') else 'no'} | {_cell(chunk.get('detail'))} |"
            )
        lines.append("")

    # -- configuration ------------------------------------------------------
    lines.extend(["## Configuration", ""])
    if document.config:
        lines.extend(["| Setting | Value |", "| --- | --- |"])
        for key in sorted(document.config):
            lines.append(f"| {_cell(key)} | {_cell(document.config[key])} |")
        lines.append("")
    else:
        lines.extend(["No configuration metadata was recorded.", ""])

    return lines


def _format_duration(value: Any) -> str:
    if value in (None, ""):
        return "-"
    try:
        return f"{float(value):.2f} s"
    except (TypeError, ValueError):
        return str(value)


def _render_benchmark_sections(document: ReportDocument) -> list[str]:
    lines: list[str] = []
    metrics = document.metrics or {}
    counts = document.counts or {}
    benchmark = document.benchmark or {}

    lines.extend(["## Executive summary", ""])
    lines.extend([_text(document.summary) if document.summary else "No summary recorded.", ""])
    lines.extend(
        [
            "| Field | Value |",
            "| --- | --- |",
            f"| Status | **{_text(_status_badge(document))}** |",
            f"| Complete | {'yes' if document.complete else 'no'} |",
            f"| Dataset | {_cell(benchmark.get('dataset_name') or benchmark.get('dataset_id'))} |",
            f"| Model | {_cell(document.model)} |",
            f"| Completed / total cases | {_cell(counts.get('completed_cases', 0))} / {_cell(counts.get('total_cases', 0))} |",
            f"| Duration | {_cell(_format_duration(metrics.get('duration_seconds', benchmark.get('duration_seconds'))))} |",
            "",
        ]
    )

    lines.extend(["## Dataset and configuration", ""])
    if document.config:
        lines.extend(["| Setting | Value |", "| --- | --- |"])
        for key in sorted(document.config):
            lines.append(f"| {_cell(key)} | {_cell(document.config[key])} |")
        lines.append("")
    else:
        lines.extend(["No configuration metadata was recorded.", ""])
    reproducibility = benchmark.get("reproducibility") or {}
    if reproducibility:
        lines.extend(["### Reproducibility", ""])
        for key in sorted(reproducibility):
            lines.append(f"- **{_text(key)}:** {_text(reproducibility[key])}")
        lines.append("")

    lines.extend(["## Benchmark metrics", ""])
    metric_keys = (
        ("tp", "True positives"),
        ("fp", "False positives"),
        ("fn", "False negatives"),
        ("tn", "True negatives"),
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1", "F1"),
        ("fpr", "False positive rate"),
    )
    lines.extend(["| Metric | Value |", "| --- | --- |"])
    for key, label in metric_keys:
        value = metrics.get(key)
        if isinstance(value, float):
            value = f"{value:.4f}"
        lines.append(f"| {label} | {_cell(value)} |")
    lines.append("")

    lines.extend(["## False positives and false negatives", ""])
    lines.extend(["### False positives", ""])
    if not document.false_positives:
        lines.extend(["No false positives were recorded.", ""])
    else:
        lines.extend(["| Case | Location | Category | Explanation |", "| --- | --- | --- | --- |"])
        for item in document.false_positives:
            lines.append(
                f"| {_cell(item.get('case_id'))} | {_cell(item.get('location'))} | "
                f"{_cell(item.get('category'))} | {_cell(item.get('explanation'))} |"
            )
        lines.append("")
    lines.extend(["### False negatives", ""])
    if not document.false_negatives:
        lines.extend(["No false negatives were recorded.", ""])
    else:
        lines.extend(["| Case | Ground truth | Category | Explanation |", "| --- | --- | --- | --- |"])
        for item in document.false_negatives:
            lines.append(
                f"| {_cell(item.get('case_id'))} | {_cell(item.get('ground_truth_location'))} | "
                f"{_cell(item.get('category'))} | {_cell(item.get('explanation'))} |"
            )
        lines.append("")

    lines.extend(["## Cases", ""])
    cases = benchmark.get("cases") or []
    if not cases:
        lines.extend(["No benchmark case details were recorded.", ""])
    else:
        lines.extend(
            [
                "| Case | Status | Complete | TP | FP | FN | TN | Findings | Error |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for case in cases:
            cm = case.get("metrics") or {}
            error = case.get("error_message") or ""
            lines.append(
                f"| {_cell(case.get('name') or case.get('case_id'))} | "
                f"{_cell(case.get('status'))} | "
                f"{'yes' if case.get('complete') else 'no'} | "
                f"{_cell(cm.get('tp'))} | {_cell(cm.get('fp'))} | "
                f"{_cell(cm.get('fn'))} | {_cell(cm.get('tn'))} | "
                f"{_cell(len(case.get('findings') or []))} | {_cell(error)} |"
            )
        lines.append("")

    lines.extend(["## Errors", ""])
    if not document.errors:
        lines.extend(["No errors were recorded.", ""])
    else:
        for error in document.errors:
            lines.append(f"- {_text(error)}")
        lines.append("")

    lines.extend(["## Limitations", ""])
    if not document.limitations:
        lines.extend(["No limitations were recorded.", ""])
    else:
        for limitation in document.limitations:
            lines.append(f"- {_text(limitation)}")
        lines.append("")

    return lines


def render_markdown(report: ReportDocument | dict[str, Any] | Any) -> str:
    """Render a report document as readable Markdown."""
    document = _coerce(report)
    title = (
        "Benchmark Report"
        if document.report_type == "benchmark"
        else "Review Report"
    )
    metadata = document.metadata or {}
    identifier = metadata.get("review_id") or metadata.get("run_id") or ""
    lines: list[str] = [f"# {title}" + (f" - {_text(identifier)}" if identifier else ""), ""]
    lines.append(
        f"_Generated {_text(metadata.get('generated_at') or '-')} by "
        f"{_text(metadata.get('app_name') or 'ReviewGuard AI')} "
        f"v{_text(metadata.get('app_version') or '-')}_"
    )
    lines.append("")
    if document.report_type == "benchmark":
        lines.extend(_render_benchmark_sections(document))
    else:
        lines.extend(_render_review_sections(document))
        lines.extend(["## Errors", ""])
        if not document.errors:
            lines.extend(["No errors were recorded.", ""])
        else:
            for error in document.errors:
                if isinstance(error, dict):
                    text = ": ".join(
                        str(error[key])
                        for key in ("type", "message")
                        if error.get(key) not in (None, "")
                    ) or str(error)
                else:
                    text = str(error)
                lines.append(f"- {_text(text)}")
            lines.append("")
        lines.extend(["## Limitations", ""])
        if not document.limitations:
            lines.extend(["No limitations were recorded.", ""])
        else:
            for limitation in document.limitations:
                lines.append(f"- {_text(limitation)}")
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def build_markdown_report(subject: Any, *, generated_at: str | None = None) -> str:
    """Build and render a Markdown report directly from a review/benchmark."""
    return render_markdown(build_report(subject, generated_at=generated_at))


export_markdown = render_markdown


__all__ = [
    "build_markdown_report",
    "export_markdown",
    "render_markdown",
]
