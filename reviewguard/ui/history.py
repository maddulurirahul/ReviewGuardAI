"""Review History page: browse, filter, inspect and export persisted reviews.

Every table and detail view is built from SQLite records. Filters, sorting and
pagination are performed by parameterised repository queries, not in memory.
Report downloads use the shared reporting modules so JSON, Markdown and HTML
exports always match the report package.
"""

from __future__ import annotations

import logging
from datetime import date
from typing import Any

import streamlit as st

from reviewguard.config import Settings
from reviewguard.reporting import FILE_EXTENSIONS, MIME_TYPES, report_formats
from reviewguard.storage import (
    PersistedReview,
    ReviewRepository,
    StorageError,
)
from reviewguard.ui.common import open_database
from reviewguard.ui.review import _code, _md

logger = logging.getLogger(__name__)

_STATUS_OPTIONS = ("all", "complete", "partial", "failed", "empty")
_STATUS_LABELS = {
    "all": "All statuses",
    "complete": "Complete",
    "partial": "Partial",
    "failed": "Failed",
    "empty": "Empty diff",
}
_SORT_OPTIONS = (
    "started_at",
    "completed_at",
    "duration_seconds",
    "finding_count",
    "repository_name",
    "model",
)
_SORT_LABELS = {
    "started_at": "Started time",
    "completed_at": "Completed time",
    "duration_seconds": "Duration",
    "finding_count": "Finding count",
    "repository_name": "Repository",
    "model": "Model",
}
_SEVERITY_ORDER = ("critical", "high", "medium", "low", "info")


def _text(value: Any, default: str = "") -> str:
    if value is None:
        return default
    return str(value)


def _parse_date_bound(raw: str, *, end_of_day: bool) -> tuple[str | None, str | None]:
    """Return an ISO UTC timestamp bound for a YYYY-MM-DD input, or an error."""
    cleaned = (raw or "").strip()
    if not cleaned:
        return None, None
    try:
        parsed = date.fromisoformat(cleaned)
    except ValueError:
        return None, f"Invalid date {cleaned!r}. Use YYYY-MM-DD, for example 2026-01-31."
    suffix = "T23:59:59+00:00" if end_of_day else "T00:00:00+00:00"
    return parsed.isoformat() + suffix, None


def _status_label(status: str) -> str:
    return {
        "complete": "COMPLETE",
        "partial": "PARTIAL",
        "failed": "FAILED",
        "empty": "EMPTY",
    }.get(status, status.upper())


def _render_controls(repositories: list[str]) -> dict[str, Any]:
    """Render search/filter/sort/pagination controls and return their values."""
    with st.container(border=True):
        col1, col2, col3 = st.columns([2, 1, 1])
        search = col1.text_input(
            "Search reviews",
            key="history_search",
            placeholder="Repository, commit SHA, model, summary or finding text",
        )
        repo_options = ["All repositories", *repositories]
        if st.session_state.get("history_repository") not in repo_options:
            st.session_state["history_repository"] = "All repositories"
        repository = col2.selectbox(
            "Repository",
            options=repo_options,
            key="history_repository",
        )
        status = col3.selectbox(
            "Status",
            options=list(_STATUS_OPTIONS),
            key="history_status",
            format_func=lambda value: _STATUS_LABELS.get(value, value),
        )

        col4, col5, col6, col7, col8 = st.columns([1, 1, 1, 1, 1])
        date_from_text = col4.text_input(
            "From date (UTC)",
            key="history_date_from",
            placeholder="YYYY-MM-DD",
        )
        date_to_text = col5.text_input(
            "To date (UTC)",
            key="history_date_to",
            placeholder="YYYY-MM-DD",
        )
        sort_by = col6.selectbox(
            "Sort by",
            options=list(_SORT_OPTIONS),
            key="history_sort",
            format_func=lambda value: _SORT_LABELS.get(value, value),
        )
        if "history_descending" not in st.session_state:
            st.session_state["history_descending"] = True
        descending = col7.checkbox("Newest / largest first", key="history_descending")
        if "history_page_size" not in st.session_state:
            st.session_state["history_page_size"] = 10
        page_size = col8.selectbox(
            "Rows per page",
            options=[5, 10, 25, 50],
            key="history_page_size",
        )
    return {
        "search": search,
        "repository": repository,
        "status": status,
        "date_from": date_from_text,
        "date_to": date_to_text,
        "sort_by": sort_by,
        "descending": descending,
        "page_size": int(page_size),
    }


def _render_finding_card(finding: Any) -> None:
    with st.container(border=True):
        st.markdown(f"**{_md(finding.id)} - {_md(finding.title)}**")
        st.caption(
            f"Severity: {finding.severity.value} | Category: {finding.category.value} | "
            f"Confidence: {finding.confidence:.0%} | Certainty: {finding.certainty.value} | "
            f"Source: {_md(finding.source_agent or 'unknown')}"
        )
        st.markdown(
            f"Location: {_code(f'{finding.file_path}:{finding.line}')} "
            f"({finding.side.value} side; base line {finding.base_line}, target line {finding.target_line})"
        )
        st.markdown(_md(finding.description))
        if finding.code_evidence:
            st.code(finding.code_evidence, language=None)
        if finding.recommended_fix:
            st.markdown(f"**Recommended fix:** {_md(finding.recommended_fix)}")


def _render_review_detail(record: PersistedReview) -> None:
    status = record.status.value
    if status == "complete" and record.complete:
        st.success(
            f"Review {record.review_id} is COMPLETE: all agents and chunks finished. "
            f"Model: {record.model or 'unknown'}."
        )
    elif status == "empty":
        st.info(f"Review {record.review_id} recorded an EMPTY diff (nothing to review).")
    elif status == "partial":
        st.warning(
            f"INCOMPLETE REVIEW (PARTIAL): review {record.review_id} did not finish every "
            "agent/chunk. Do not treat this result as a complete review."
        )
    elif status == "failed":
        st.error(
            f"FAILED REVIEW: review {record.review_id} failed and is not a complete review. "
            "See errors and limitations below."
        )
    else:
        st.warning(f"Review {record.review_id} has status {status.upper()}.")

    base = record.base_commit
    target = record.target_commit
    st.caption(
        f"Review type: {_md(record.review_type_label)} | "
        f"Repository: {_code(record.repository_name or 'unknown')} ({_md(record.repository_source or 'unknown')}) "
        f"| Location: {_code(record.repository_location or 'unknown')} | Model: {_code(record.model or 'unknown')}"
    )
    st.caption(
        f"Base: {_code(base.sha or 'unknown')} {_md(base.title or '')} | "
        f"Target: {_code(target.sha or 'unknown')} {_md(target.title or '')} | "
        f"Started: {_md(record.started_at or 'unknown')} | Completed: {_md(record.completed_at or 'unknown')} | "
        f"Duration: {record.duration_seconds:.2f} s"
    )
    st.caption(
        f"Findings: {len(record.findings)} | Rejected: {record.rejected_findings} | "
        f"Quality decisions: {len(record.quality_decisions)} | Duplicates removed: {record.duplicates_removed} | "
        f"Trimmed findings: {record.trimmed_findings}"
    )

    st.markdown("#### Summary")
    st.markdown(_md(record.summary or "No summary was recorded."))
    if record.key_risks:
        st.markdown("**Key risks**")
        for risk in record.key_risks:
            st.markdown(f"- {_md(risk)}")
    if record.recommendations:
        st.markdown("**Recommendations**")
        for recommendation in record.recommendations:
            st.markdown(f"- {_md(recommendation)}")

    if record.errors:
        st.markdown("#### Errors")
        for error in record.errors:
            st.markdown(
                f"- **{_md(error.agent)}** ({_md(error.error_type)}): {_md(error.message)}"
            )

    st.markdown("#### Findings")
    if not record.findings:
        st.info("No accepted findings were recorded for this review.")
    else:
        grouped: dict[str, list[Any]] = {}
        for finding in record.findings:
            grouped.setdefault(finding.severity.value, []).append(finding)
        for severity in _SEVERITY_ORDER:
            items = grouped.get(severity, [])
            if not items:
                continue
            st.markdown(f"##### {severity.title()} ({len(items)})")
            for finding in items:
                _render_finding_card(finding)

    if record.rejected_details:
        with st.expander(f"Rejected findings ({len(record.rejected_details)})"):
            for rejected in record.rejected_details:
                location = rejected.file_path or "unknown"
                if rejected.line is not None:
                    location = f"{location}:{rejected.line}"
                st.markdown(
                    f"- **{_md(rejected.title or '(untitled)')}** at {_code(location)} "
                    f"(stage {_md(rejected.stage or 'unknown')}, category {_md(rejected.category or 'unknown')}): "
                    f"{_md(rejected.reason or 'no reason recorded')}"
                )

    if record.quality_decisions:
        with st.expander(f"Quality decisions ({len(record.quality_decisions)})"):
            for decision in record.quality_decisions:
                st.markdown(
                    f"- **{_md(decision.action.value)}** ({_md(decision.stage)}, {_md(decision.title)}): "
                    f"{_md(decision.explanation)}"
                )

    st.markdown("#### Agent and chunk status")
    if record.agent_runs:
        for run in record.agent_runs:
            detail = f" - {_md(run.detail)}" if run.detail else ""
            st.markdown(
                f"- **{_md(run.agent)}**: {run.status.value} ({run.duration_seconds:.1f} s){detail}"
            )
    else:
        st.caption("No agent runs were recorded.")
    if record.failed_agents or record.skipped_agents:
        st.caption(
            f"Failed agents: {', '.join(record.failed_agents) or 'none'} | "
            f"Skipped agents: {', '.join(record.skipped_agents) or 'none'}"
        )
    if record.chunks:
        with st.expander(f"Review chunks ({len(record.chunks)})"):
            for chunk in record.chunks:
                files = ", ".join(chunk.files) if chunk.files else "none"
                st.markdown(
                    f"- Chunk {chunk.index}: {chunk.status.value}, attempts {chunk.attempts}, "
                    f"findings {chunk.finding_count}, truncated={'yes' if chunk.truncated else 'no'}, "
                    f"files: {_code(files)} {('- ' + _md(chunk.detail)) if chunk.detail else ''}"
                )

    if record.understanding is not None:
        with st.expander("Change understanding"):
            st.markdown(_md(record.understanding.purpose or "No purpose recorded."))
            if record.understanding.important_changes:
                st.markdown("**Important changes**")
                for item in record.understanding.important_changes:
                    st.markdown(f"- {_md(item)}")

    if record.limitations:
        st.warning("Limitations:\n" + "\n".join(f"- {_md(item)}" for item in record.limitations))

    st.markdown("#### Reports")
    try:
        formats = report_formats(record)
    except Exception as exc:  # a malformed row must not crash the history page
        logger.exception("Could not build report formats for review %s", record.review_id)
        st.error(f"Reports could not be generated for this review: {exc}")
        return
    st.caption("Reports contain review/benchmark data only and never include API tokens or credentials.")
    columns = st.columns(3)
    columns[0].download_button(
        "Download JSON report",
        data=formats["json"],
        file_name=f"reviewguard-review-{record.review_id}{FILE_EXTENSIONS['json']}",
        mime=MIME_TYPES["json"],
        key="history_download_json",
    )
    columns[1].download_button(
        "Download Markdown report",
        data=formats["markdown"],
        file_name=f"reviewguard-review-{record.review_id}{FILE_EXTENSIONS['markdown']}",
        mime=MIME_TYPES["markdown"],
        key="history_download_markdown",
    )
    columns[2].download_button(
        "Download HTML report",
        data=formats["html"],
        file_name=f"reviewguard-review-{record.review_id}{FILE_EXTENSIONS['html']}",
        mime=MIME_TYPES["html"],
        key="history_download_html",
    )


def render_history_page(settings: Settings) -> None:
    """Render the Review History page from persisted SQLite records."""
    st.markdown("## 📚 Review History")
    st.caption(
        "Every completed, partial, failed and empty review is persisted automatically. "
        "Search, filter, sort and page through stored reviews, inspect details and download reports."
    )
    database = open_database(settings)
    st.caption(f"Database: {_code(str(database.path))}")
    repository = ReviewRepository(database)

    try:
        repositories = repository.distinct_repositories()
    except StorageError as exc:
        st.error(f"Review history could not be loaded from SQLite: {exc}")
        return
    except Exception as exc:
        logger.exception("Unexpected error while reading review history repositories")
        st.error(f"Review history could not be loaded: {exc.__class__.__name__}: {exc}")
        return

    controls = _render_controls(repositories)
    date_from, from_error = _parse_date_bound(controls["date_from"], end_of_day=False)
    date_to, to_error = _parse_date_bound(controls["date_to"], end_of_day=True)
    if from_error or to_error:
        st.error(from_error or to_error)
        return

    query_kwargs = {
        "search": controls["search"],
        "repository": controls["repository"],
        "status": controls["status"],
        "date_from": date_from,
        "date_to": date_to,
        "sort_by": controls["sort_by"],
        "descending": bool(controls["descending"]),
    }
    page_size: int = controls["page_size"]
    try:
        _, total = repository.list_reviews(limit=0, offset=0, **query_kwargs)
    except StorageError as exc:
        st.error(f"Review history could not be queried: {exc}")
        return
    except Exception as exc:
        logger.exception("Unexpected error while counting review history")
        st.error(f"Review history could not be queried: {exc.__class__.__name__}: {exc}")
        return

    if total == 0:
        st.info(
            "No reviews match the current filters. Run an AI review from the Repository page "
            "to create a persisted review, or clear the search/filter fields."
        )
        return

    total_pages = max(1, (total + page_size - 1) // page_size)
    if "history_page" not in st.session_state:
        st.session_state["history_page"] = 1
    current_page = int(st.session_state.get("history_page", 1) or 1)
    if current_page > total_pages:
        current_page = total_pages
        st.session_state["history_page"] = current_page
    if current_page < 1:
        current_page = 1
        st.session_state["history_page"] = 1

    page_col, _ = st.columns([1, 4])
    page = int(
        page_col.number_input(
            "Page",
            min_value=1,
            max_value=total_pages,
            step=1,
            key="history_page",
        )
    )

    offset = (page - 1) * page_size
    try:
        items, total = repository.list_reviews(
            limit=page_size, offset=offset, **query_kwargs
        )
    except StorageError as exc:
        st.error(f"Review history could not be queried: {exc}")
        return
    except Exception as exc:
        logger.exception("Unexpected error while listing review history")
        st.error(f"Review history could not be queried: {exc.__class__.__name__}: {exc}")
        return

    st.caption(f"Showing {len(items)} of {total} matching review(s) - page {page} of {total_pages}.")
    rows = []
    for item in items:
        rows.append(
            {
                "Review ID": item.review_id,
                "Repository": item.repository_name or "unknown",
                "Status": _status_label(item.status.value),
                "Complete": "yes" if item.complete else "no",
                "Started (UTC)": item.started_at,
                "Completed (UTC)": item.completed_at,
                "Model": item.model,
                "Findings": item.finding_count,
                "Critical": item.severity_counts.get("critical", 0),
                "High": item.severity_counts.get("high", 0),
                "Medium": item.severity_counts.get("medium", 0),
                "Low": item.severity_counts.get("low", 0),
                "Info": item.severity_counts.get("info", 0),
                "Rejected": item.rejected_findings,
                "Duration (s)": round(item.duration_seconds, 2),
            }
        )
    st.dataframe(rows, hide_index=True)

    if not items:
        return
    option_ids = [item.review_id for item in items]
    if st.session_state.get("history_selected_review") not in option_ids:
        st.session_state["history_selected_review"] = option_ids[0]
    selected_id = st.selectbox(
        "Inspect review",
        options=option_ids,
        key="history_selected_review",
    )
    st.markdown("### Review detail")
    try:
        record = repository.get(selected_id)
    except StorageError as exc:
        st.error(f"The selected review could not be loaded: {exc}")
        return
    except Exception as exc:
        logger.exception("Unexpected error while loading review %s", selected_id)
        st.error(f"The selected review could not be loaded: {exc.__class__.__name__}: {exc}")
        return
    if record is None:
        st.warning(f"Review {selected_id} no longer exists in the database.")
        return
    _render_review_detail(record)
