"""Self-contained, XSS-safe HTML rendering for review and benchmark reports.

The generated document embeds its own CSS (including print styles) and never
loads scripts, fonts, stylesheets or images from external hosts. Every value
that originates from reviewed code or model output is escaped with
``html.escape`` before it reaches the page.
"""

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

_STYLE = """
:root { color-scheme: light; }
* { box-sizing: border-box; }
body { margin: 0; padding: 24px; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; line-height: 1.5; color: #1f2933; background: #f7f9fb; }
main { max-width: 1080px; margin: 0 auto; background: #ffffff; border: 1px solid #d9e2ec; border-radius: 10px; padding: 28px 32px; }
h1 { margin-top: 0; font-size: 1.8rem; }
h2 { margin-top: 2rem; padding-bottom: 0.3rem; border-bottom: 2px solid #e4e7eb; font-size: 1.35rem; }
h3 { margin-top: 1.3rem; font-size: 1.1rem; }
h4 { margin-bottom: 0.3rem; font-size: 1rem; }
.meta { color: #52606d; font-size: 0.9rem; margin-bottom: 1.5rem; }
.badge { display: inline-block; padding: 0.15rem 0.6rem; border-radius: 999px; font-weight: 700; font-size: 0.85rem; }
.badge-complete { background: #d1fae5; color: #065f46; }
.badge-partial { background: #fef3c7; color: #92400e; }
.badge-failed { background: #fee2e2; color: #991b1b; }
.badge-incomplete { background: #fef3c7; color: #92400e; }
.badge-empty { background: #e0e7ff; color: #3730a3; }
.badge-unknown { background: #e5e7eb; color: #374151; }
table { width: 100%; border-collapse: collapse; margin: 0.75rem 0 1rem; font-size: 0.92rem; }
th, td { border: 1px solid #d9e2ec; padding: 0.45rem 0.6rem; text-align: left; vertical-align: top; word-break: break-word; }
th { background: #f0f4f8; }
.card { border: 1px solid #d9e2ec; border-left-width: 5px; border-radius: 6px; padding: 0.8rem 1rem; margin: 0.75rem 0; }
.sev-critical { border-left-color: #b91c1c; }
.sev-high { border-left-color: #dc2626; }
.sev-medium { border-left-color: #d97706; }
.sev-low { border-left-color: #2563eb; }
.sev-info { border-left-color: #6b7280; }
pre { background: #f0f4f8; border: 1px solid #d9e2ec; border-radius: 6px; padding: 0.75rem; overflow-x: auto; white-space: pre-wrap; word-break: break-word; font-size: 0.85rem; }
code { font-family: Consolas, "Courier New", monospace; background: #f0f4f8; padding: 0.05rem 0.25rem; border-radius: 3px; }
.finding-meta { color: #52606d; font-size: 0.9rem; margin: 0.25rem 0 0.5rem; }
.muted { color: #616e7c; }
.notice { padding: 0.75rem 1rem; border-radius: 6px; margin: 1rem 0; }
.notice-warn { background: #fef3c7; border: 1px solid #f59e0b; color: #78350f; }
.notice-error { background: #fee2e2; border: 1px solid #ef4444; color: #7f1d1d; }
@media print { body { background: #ffffff; padding: 0; } main { border: 0; padding: 0; max-width: none; } h2 { page-break-after: avoid; } .card, tr { page-break-inside: avoid; } }
"""


def _coerce(report: ReportDocument | dict[str, Any] | Any) -> ReportDocument:
    if isinstance(report, ReportDocument):
        return report
    if isinstance(report, dict):
        return ReportDocument.model_validate(report)
    return build_report(report)


def _e(value: Any, default: str = "") -> str:
    """Escape any untrusted value for safe HTML text/attribute output."""
    if value is None:
        return html.escape(default, quote=True)
    text = str(value)
    if not text:
        return html.escape(default, quote=True)
    return html.escape(text, quote=True)


def _status_class(status: str) -> str:
    if status in ("complete", "partial", "failed", "empty", "incomplete"):
        return f"badge-{status}"
    return "badge-unknown"


def _status_label(document: ReportDocument) -> str:
    if document.status == "empty":
        return "EMPTY - no changes"
    if document.status == "partial":
        return "PARTIAL"
    return (document.status_label or document.status or "UNKNOWN").upper()


def _format_value(value: Any) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.4f}".rstrip("0").rstrip(".") if value not in (0.0,) else "0"
    if isinstance(value, (dict, list)):
        import json

        return _e(json.dumps(value, ensure_ascii=False, sort_keys=True))
    return _e(value)


def _kv_table(rows: list[tuple[str, Any]]) -> str:
    # All cell values are plain text and escaped; untrusted values are never
    # treated as markup even when they begin with "<".
    body = "".join(
        f"<tr><th scope=\"row\">{_e(label)}</th><td>{_e(value)}</td></tr>"
        for label, value in rows
    )
    return f"<table><tbody>{body}</tbody></table>"


def _location(item: dict[str, Any]) -> str:
    path = str(item.get("file_path") or "")
    line = item.get("line")
    if path and line not in (None, ""):
        return f"{path}:{line}"
    return path or "-"


def _render_finding(index: int, finding: dict[str, Any]) -> str:
    severity = str(finding.get("severity") or "info").lower()
    sev_class = severity if severity in _SEVERITY_LABELS else "info"
    title = _e(finding.get("title") or finding.get("id") or "Untitled finding")
    parts: list[str] = [
        f'<div class="card sev-{_e(sev_class)}">',
        f"<h4>{index}. {title}</h4>",
        '<div class="finding-meta">',
        f"<strong>Severity:</strong> {_e(finding.get('severity') or 'unknown')} &middot; "
        f"<strong>Category:</strong> {_e(finding.get('category') or 'uncategorized')} &middot; "
        f"<strong>Location:</strong> <code>{_e(_location(finding))}</code>",
    ]
    extra = []
    if finding.get("certainty"):
        extra.append(f"<strong>Certainty:</strong> {_e(finding.get('certainty'))}")
    if finding.get("confidence") not in (None, ""):
        extra.append(f"<strong>Confidence:</strong> {_e(finding.get('confidence'))}")
    if finding.get("source_agent"):
        extra.append(f"<strong>Source agent:</strong> {_e(finding.get('source_agent'))}")
    if finding.get("source_chunk") not in (None, ""):
        extra.append(f"<strong>Source chunk:</strong> {_e(finding.get('source_chunk'))}")
    if extra:
        parts.append("<br>" + " &middot; ".join(extra))
    parts.append("</div>")
    if finding.get("description"):
        parts.append(f"<p><strong>Description:</strong> {_e(finding.get('description'))}</p>")
    if finding.get("code_evidence"):
        parts.append(
            "<p><strong>Code evidence:</strong></p>"
            f"<pre><code>{_e(finding.get('code_evidence'))}</code></pre>"
        )
    if finding.get("recommended_fix"):
        parts.append(f"<p><strong>Recommended fix:</strong> {_e(finding.get('recommended_fix'))}</p>")
    parts.append("</div>")
    return "".join(parts)


def _render_review(document: ReportDocument) -> str:
    out: list[str] = []
    counts = document.counts or {}
    metrics = document.metrics or {}
    out.append("<h2 id=\"summary\">Executive summary</h2>")
    if document.summary:
        out.append(f"<p>{_e(document.summary)}</p>")
    else:
        out.append('<p class="muted">No summary was recorded.</p>')
    if document.status in ("partial", "failed"):
        notice_class = "notice-error" if document.status == "failed" else "notice-warn"
        out.append(
            f'<div class="notice {notice_class}"><strong>Status: {_e(_status_label(document))}.</strong> '
            "This result is not a complete review; see errors and limitations below.</div>"
        )
    duration = metrics.get("duration_seconds")
    duration_text = "-"
    if duration not in (None, ""):
        try:
            duration_text = f"{float(duration):.2f} s"
        except (TypeError, ValueError):
            duration_text = str(duration)
    metadata = document.metadata or {}
    review_type_label = metadata.get("review_type_label") or "Repository review"
    rows: list[tuple[str, Any]] = [
        ("Status", _status_label(document)),
        ("Complete", "yes" if document.complete else "no"),
        ("Review type", review_type_label),
        ("Findings", counts.get("finding_count", len(document.findings))),
        ("Rejected findings", metrics.get("rejected_findings", counts.get("rejected_details", 0))),
        ("Quality decisions", counts.get("quality_decisions", len(document.quality_decisions))),
        ("Duration", duration_text),
    ]
    out.append(_kv_table(rows))

    out.append("<h2 id=\"repository\">Repository and commits</h2>")
    repo = document.repository or {}
    commits = document.commits or {}
    rows = [
        ("Repository", repo.get("name") or "-"),
        ("Source", repo.get("source") or "-"),
        ("Location", repo.get("location") or "-"),
        ("Model", document.model or "-"),
    ]
    for label, key in (("Base commit", "base"), ("Target commit", "target")):
        commit = commits.get(key) or {}
        sha = str(commit.get("sha") or "-")
        title = str(commit.get("title") or "")
        rows.append((label, f"{sha} - {title}" if title else sha))
    out.append(_kv_table(rows))

    out.append("<h2 id=\"findings\">Findings by severity</h2>")
    if not document.findings:
        out.append('<p class="muted">No accepted findings were recorded for this review.</p>')
    else:
        grouped: dict[str, list[dict[str, Any]]] = {}
        for finding in document.findings:
            grouped.setdefault(str(finding.get("severity") or "info").lower(), []).append(finding)
        order = list(grouping_helper_severity_order())
        order.extend(sorted(key for key in grouped if key not in order))
        for severity in order:
            items = grouped.get(severity)
            if not items:
                continue
            out.append(
                f"<h3 id=\"severity-{_e(severity)}\">{_e(_SEVERITY_LABELS.get(severity, severity.title()))} "
                f"({len(items)})</h3>"
            )
            for index, finding in enumerate(items, start=1):
                out.append(_render_finding(index, finding))

    out.append("<h2 id=\"rejected\">Rejected findings</h2>")
    if not document.rejected_findings:
        out.append('<p class="muted">No rejected findings were recorded.</p>')
    else:
        rows_html = "".join(
            "<tr>"
            f"<td>{index}</td><td>{_e(item.get('title'))}</td><td>{_e(_location(item))}</td>"
            f"<td>{_e(item.get('stage'))}</td><td>{_e(item.get('reason'))}</td>"
            "</tr>"
            for index, item in enumerate(document.rejected_findings, start=1)
        )
        out.append(
            "<table><thead><tr><th>#</th><th>Title</th><th>Location</th><th>Stage</th><th>Reason</th>"
            f"</tr></thead><tbody>{rows_html}</tbody></table>"
        )

    out.append("<h2 id=\"quality\">Quality decisions</h2>")
    if not document.quality_decisions:
        out.append('<p class="muted">No quality decisions were recorded.</p>')
    else:
        rows_html = "".join(
            "<tr>"
            f"<td>{index}</td><td>{_e(item.get('title'))}</td><td>{_e(item.get('stage'))}</td>"
            f"<td>{_e(item.get('action'))}</td><td>{_e(item.get('original_value'))}</td>"
            f"<td>{_e(item.get('adjusted_value'))}</td><td>{_e(item.get('explanation'))}</td>"
            "</tr>"
            for index, item in enumerate(document.quality_decisions, start=1)
        )
        out.append(
            "<table><thead><tr><th>#</th><th>Title</th><th>Stage</th><th>Action</th>"
            "<th>Original</th><th>Adjusted</th><th>Explanation</th></tr></thead>"
            f"<tbody>{rows_html}</tbody></table>"
        )

    out.append("<h2 id=\"agents\">Agent and chunk status</h2>")
    out.append("<h3>Agent runs</h3>")
    if not document.agent_runs:
        out.append('<p class="muted">No agent run details were recorded.</p>')
    else:
        rows_html = "".join(
            "<tr>"
            f"<td>{_e(run.get('agent'))}</td><td>{_e(run.get('status'))}</td>"
            f"<td>{_e(run.get('duration_seconds'))}</td><td>{_e(run.get('detail'))}</td>"
            "</tr>"
            for run in document.agent_runs
        )
        out.append(
            "<table><thead><tr><th>Agent</th><th>Status</th><th>Duration (s)</th><th>Detail</th>"
            f"</tr></thead><tbody>{rows_html}</tbody></table>"
        )
    failed_agents = counts.get("failed_agents") or []
    skipped_agents = counts.get("skipped_agents") or []
    if failed_agents:
        out.append(f"<p><strong>Failed agents:</strong> {_e(', '.join(str(x) for x in failed_agents))}</p>")
    if skipped_agents:
        out.append(f"<p><strong>Skipped agents:</strong> {_e(', '.join(str(x) for x in skipped_agents))}</p>")

    out.append("<h3>Review chunks</h3>")
    if not document.chunks:
        out.append('<p class="muted">No chunk details were recorded.</p>')
    else:
        rows_html = []
        for chunk in document.chunks:
            files = chunk.get("files") or []
            files_text = ", ".join(str(item) for item in files) if files else "-"
            rows_html.append(
                "<tr>"
                f"<td>{_e(chunk.get('index'))}</td><td>{_e(chunk.get('status'))}</td>"
                f"<td>{_e(chunk.get('attempts'))}</td><td>{_e(files_text)}</td>"
                f"<td>{_e(chunk.get('finding_count'))}</td>"
                f"<td>{'yes' if chunk.get('truncated') else 'no'}</td>"
                f"<td>{_e(chunk.get('detail'))}</td>"
                "</tr>"
            )
        out.append(
            "<table><thead><tr><th>Chunk</th><th>Status</th><th>Attempts</th><th>Files</th>"
            "<th>Findings</th><th>Truncated</th><th>Detail</th></tr></thead>"
            f"<tbody>{''.join(rows_html)}</tbody></table>"
        )

    out.append("<h2 id=\"configuration\">Configuration</h2>")
    if document.config:
        rows = [(key, _format_value(document.config[key])) for key in sorted(document.config)]
        body = "".join(
            f'<tr><th scope="row">{_e(label)}</th><td>{value}</td></tr>' for label, value in rows
        )
        out.append(f"<table><tbody>{body}</tbody></table>")
    else:
        out.append('<p class="muted">No configuration metadata was recorded.</p>')

    out.append("<h2 id=\"errors\">Errors</h2>")
    if not document.errors:
        out.append('<p class="muted">No errors were recorded.</p>')
    else:
        items = []
        for error in document.errors:
            if isinstance(error, dict):
                text = ": ".join(
                    str(error[key])
                    for key in ("type", "message")
                    if error.get(key) not in (None, "")
                ) or str(error)
            else:
                text = str(error)
            items.append(f"<li>{_e(text)}</li>")
        out.append(f"<ul>{''.join(items)}</ul>")

    out.append("<h2 id=\"limitations\">Limitations</h2>")
    if not document.limitations:
        out.append('<p class="muted">No limitations were recorded.</p>')
    else:
        items = "".join(f"<li>{_e(item)}</li>" for item in document.limitations)
        out.append(f"<ul>{items}</ul>")
    return "".join(out)


def _render_benchmark(document: ReportDocument) -> str:
    out: list[str] = []
    metrics = document.metrics or {}
    counts = document.counts or {}
    benchmark = document.benchmark or {}
    out.append("<h2 id=\"summary\">Executive summary</h2>")
    if document.summary:
        out.append(f"<p>{_e(document.summary)}</p>")
    else:
        out.append('<p class="muted">No summary was recorded.</p>')
    if document.status in ("incomplete", "failed"):
        notice_class = "notice-error" if document.status == "failed" else "notice-warn"
        out.append(
            f'<div class="notice {notice_class}"><strong>Status: {_e(_status_label(document))}.</strong> '
            "This benchmark run is not complete; aggregate metrics cover completed cases only.</div>"
        )
    duration = metrics.get("duration_seconds", benchmark.get("duration_seconds"))
    duration_text = "-"
    if duration not in (None, ""):
        try:
            duration_text = f"{float(duration):.2f} s"
        except (TypeError, ValueError):
            duration_text = str(duration)
    out.append(
        _kv_table(
            [
                ("Status", _status_label(document)),
                ("Complete", "yes" if document.complete else "no"),
                ("Dataset", benchmark.get("dataset_name") or benchmark.get("dataset_id") or "-"),
                ("Model", document.model or "-"),
                (
                    "Completed / total cases",
                    f"{counts.get('completed_cases', 0)} / {counts.get('total_cases', 0)}",
                ),
                ("Duration", duration_text),
            ]
        )
    )

    out.append("<h2 id=\"dataset\">Dataset and configuration</h2>")
    if document.config:
        body = "".join(
            f'<tr><th scope="row">{_e(key)}</th><td>{_e(_format_jsonish(document.config[key]))}</td></tr>'
            for key in sorted(document.config)
        )
        out.append(f"<table><tbody>{body}</tbody></table>")
    else:
        out.append('<p class="muted">No configuration metadata was recorded.</p>')
    reproducibility = benchmark.get("reproducibility") or {}
    if reproducibility:
        out.append("<h3>Reproducibility</h3>")
        body = "".join(
            f'<tr><th scope="row">{_e(key)}</th><td>{_e(_format_jsonish(reproducibility[key]))}</td></tr>'
            for key in sorted(reproducibility)
        )
        out.append(f"<table><tbody>{body}</tbody></table>")

    out.append("<h2 id=\"metrics\">Benchmark metrics</h2>")
    metric_rows = (
        ("tp", "True positives"),
        ("fp", "False positives"),
        ("fn", "False negatives"),
        ("tn", "True negatives"),
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1", "F1"),
        ("fpr", "False positive rate"),
    )
    body = []
    for key, label in metric_rows:
        value = metrics.get(key)
        if isinstance(value, float):
            text = f"{value:.4f}"
        else:
            text = _e(value if value is not None else "-")
        body.append(f'<tr><th scope="row">{_e(label)}</th><td>{text}</td></tr>')
    out.append(f"<table><tbody>{''.join(body)}</tbody></table>")

    out.append("<h2 id=\"false-positives\">False positives and false negatives</h2>")
    out.append("<h3>False positives</h3>")
    if not document.false_positives:
        out.append('<p class="muted">No false positives were recorded.</p>')
    else:
        rows = "".join(
            "<tr>"
            f"<td>{_e(item.get('case_id'))}</td><td>{_e(item.get('location'))}</td>"
            f"<td>{_e(item.get('category'))}</td><td>{_e(item.get('explanation'))}</td>"
            "</tr>"
            for item in document.false_positives
        )
        out.append(
            "<table><thead><tr><th>Case</th><th>Location</th><th>Category</th><th>Explanation</th>"
            f"</tr></thead><tbody>{rows}</tbody></table>"
        )
    out.append("<h3>False negatives</h3>")
    if not document.false_negatives:
        out.append('<p class="muted">No false negatives were recorded.</p>')
    else:
        rows = "".join(
            "<tr>"
            f"<td>{_e(item.get('case_id'))}</td><td>{_e(item.get('ground_truth_location'))}</td>"
            f"<td>{_e(item.get('category'))}</td><td>{_e(item.get('explanation'))}</td>"
            "</tr>"
            for item in document.false_negatives
        )
        out.append(
            "<table><thead><tr><th>Case</th><th>Ground truth</th><th>Category</th><th>Explanation</th>"
            f"</tr></thead><tbody>{rows}</tbody></table>"
        )

    out.append("<h2 id=\"cases\">Cases</h2>")
    cases = benchmark.get("cases") or []
    if not cases:
        out.append('<p class="muted">No benchmark case details were recorded.</p>')
    else:
        rows = []
        for case in cases:
            cm = case.get("metrics") or {}
            rows.append(
                "<tr>"
                f"<td>{_e(case.get('name') or case.get('case_id'))}</td>"
                f"<td>{_e(case.get('status'))}</td>"
                f"<td>{'yes' if case.get('complete') else 'no'}</td>"
                f"<td>{_e(cm.get('tp'))}</td><td>{_e(cm.get('fp'))}</td>"
                f"<td>{_e(cm.get('fn'))}</td><td>{_e(cm.get('tn'))}</td>"
                f"<td>{_e(len(case.get('findings') or []))}</td>"
                f"<td>{_e(case.get('error_message') or '')}</td>"
                "</tr>"
            )
        out.append(
            "<table><thead><tr><th>Case</th><th>Status</th><th>Complete</th><th>TP</th><th>FP</th>"
            "<th>FN</th><th>TN</th><th>Findings</th><th>Error</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table>"
        )

    out.append("<h2 id=\"errors\">Errors</h2>")
    if not document.errors:
        out.append('<p class="muted">No errors were recorded.</p>')
    else:
        items = "".join(f"<li>{_e(item)}</li>" for item in document.errors)
        out.append(f"<ul>{items}</ul>")

    out.append("<h2 id=\"limitations\">Limitations</h2>")
    if not document.limitations:
        out.append('<p class="muted">No limitations were recorded.</p>')
    else:
        items = "".join(f"<li>{_e(item)}</li>" for item in document.limitations)
        out.append(f"<ul>{items}</ul>")
    return "".join(out)


def _format_jsonish(value: Any) -> str:
    if isinstance(value, (dict, list)):
        import json

        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


def render_html(report: ReportDocument | dict[str, Any] | Any) -> str:
    """Render a report as a complete, self-contained HTML document."""
    document = _coerce(report)
    metadata = document.metadata or {}
    title = "Benchmark Report" if document.report_type == "benchmark" else "Review Report"
    identifier = metadata.get("review_id") or metadata.get("run_id") or ""
    full_title = f"{title} - {identifier}" if identifier else title
    status = document.status or "unknown"
    badge = (
        f'<span class="badge {_status_class(status)}">{_e(_status_label(document))}</span>'
    )
    body = _render_benchmark(document) if document.report_type == "benchmark" else _render_review(document)
    generated = metadata.get("generated_at") or "-"
    app_name = metadata.get("app_name") or "ReviewGuard AI"
    app_version = metadata.get("app_version") or "-"
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{_e(full_title)}</title>\n"
        f"<style>{_STYLE}</style>\n"
        "</head>\n<body>\n<main>\n"
        f"<h1>{_e(title)}{(' - ' + _e(identifier)) if identifier else ''}</h1>\n"
        f'<p class="meta">Status: {badge} &middot; Generated {_e(generated)} by '
        f"{_e(app_name)} v{_e(app_version)}</p>\n"
        f"{body}\n"
        "</main>\n</body>\n</html>\n"
    )


def build_html_report(subject: Any, *, generated_at: str | None = None) -> str:
    """Build and render an HTML report directly from a review/benchmark."""
    return render_html(build_report(subject, generated_at=generated_at))


export_html = render_html


__all__ = [
    "build_html_report",
    "export_html",
    "render_html",
]
