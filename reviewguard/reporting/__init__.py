"""Report generation for persisted review and benchmark records.

Public API:

* :func:`build_report` / :class:`ReportDocument` - structured report model.
* :func:`render_json` / :func:`parse_json_report` - JSON format + round-trip.
* :func:`render_markdown` - readable Markdown format.
* :func:`render_html` - self-contained, print-friendly, XSS-safe HTML format.
* :func:`report_formats` - download payloads keyed by format name.
"""

from __future__ import annotations

from typing import Any

from reviewguard.reporting.html_report import (
    build_html_report,
    export_html,
    render_html,
)
from reviewguard.reporting.json_report import (
    ReportParseError,
    build_json_report,
    export_json,
    parse_json_report,
    render_json,
    report_to_dict,
)
from reviewguard.reporting.markdown_report import (
    build_markdown_report,
    export_markdown,
    render_markdown,
)
from reviewguard.reporting.report_builder import (
    ReportDocument,
    build_benchmark_report,
    build_report,
    build_review_report,
)


def report_formats(subject: Any, *, generated_at: str | None = None) -> dict[str, str]:
    """Return ``{'json': ..., 'markdown': ..., 'html': ...}`` for a subject."""
    document = build_report(subject, generated_at=generated_at)
    return {
        "json": render_json(document),
        "markdown": render_markdown(document),
        "html": render_html(document),
    }


FILE_EXTENSIONS = {"json": ".json", "markdown": ".md", "html": ".html"}
MIME_TYPES = {
    "json": "application/json",
    "markdown": "text/markdown",
    "html": "text/html",
}


__all__ = [
    "FILE_EXTENSIONS",
    "MIME_TYPES",
    "ReportDocument",
    "ReportParseError",
    "build_benchmark_report",
    "build_html_report",
    "build_json_report",
    "build_markdown_report",
    "build_report",
    "build_review_report",
    "export_html",
    "export_json",
    "export_markdown",
    "parse_json_report",
    "render_html",
    "render_json",
    "render_markdown",
    "report_formats",
    "report_to_dict",
]
