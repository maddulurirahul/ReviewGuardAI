"""JSON report rendering and parsing."""

from __future__ import annotations

import json
from typing import Any

from reviewguard.reporting.report_builder import ReportDocument, build_report


class ReportParseError(ValueError):
    """A JSON report could not be parsed or validated."""


def _coerce(report: ReportDocument | dict[str, Any] | Any) -> ReportDocument:
    if isinstance(report, ReportDocument):
        return report
    if isinstance(report, dict):
        return ReportDocument.model_validate(report)
    return build_report(report)


def report_to_dict(report: ReportDocument | dict[str, Any] | Any) -> dict[str, Any]:
    """Return a plain JSON-compatible dictionary for ``report``."""
    return _coerce(report).model_dump(mode="json")


def render_json(report: ReportDocument | dict[str, Any] | Any) -> str:
    """Render a report as deterministic, pretty-printed JSON text."""
    payload = report_to_dict(report)
    return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def parse_json_report(text: str) -> ReportDocument:
    """Parse and validate JSON report text back into a ``ReportDocument``."""
    if not isinstance(text, str):
        raise ReportParseError("JSON report input must be text.")
    try:
        payload = json.loads(text)
    except ValueError as exc:
        raise ReportParseError(f"Invalid JSON report: {exc}") from exc
    if not isinstance(payload, dict):
        raise ReportParseError("JSON report must be a JSON object.")
    try:
        return ReportDocument.model_validate(payload)
    except Exception as exc:
        raise ReportParseError(f"JSON report failed validation: {exc}") from exc


def build_json_report(subject: Any, *, generated_at: str | None = None) -> str:
    """Build and render a JSON report directly from a review/benchmark subject."""
    return render_json(build_report(subject, generated_at=generated_at))


export_json = render_json


__all__ = [
    "ReportParseError",
    "build_json_report",
    "export_json",
    "parse_json_report",
    "render_json",
    "report_to_dict",
]
