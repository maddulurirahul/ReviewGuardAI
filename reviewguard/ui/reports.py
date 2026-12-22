"""Reports page: preview and download reports for persisted records."""

from __future__ import annotations

import logging

import streamlit as st

from reviewguard.config import Settings
from reviewguard.reporting import (
    FILE_EXTENSIONS,
    MIME_TYPES,
    ReportDocument,
    build_report,
    report_formats,
)
from reviewguard.storage import (
    BenchmarkRepository,
    ReviewRepository,
    StorageError,
)
from reviewguard.ui.common import open_database
from reviewguard.ui.review import _code, _md

logger = logging.getLogger(__name__)

_TYPE_LABELS = {"review": "Review report", "benchmark": "Benchmark report"}
_PREVIEW_LABELS = {
    "markdown": "Markdown preview",
    "json": "JSON preview",
    "html": "HTML preview (self-contained)",
}


def _render_status(document: ReportDocument) -> None:
    label = document.status_label or document.status.upper()
    if document.report_type == "review" and document.status == "complete":
        st.success(
            f"Status: {label} - this report describes a complete review."
        )
    elif document.report_type == "benchmark" and document.complete and document.status == "complete":
        st.success(
            f"Status: {label} - this report describes a complete benchmark run."
        )
    elif document.status == "empty":
        st.info(f"Status: {label} - the reviewed diff was empty; there is nothing to review.")
    elif document.status == "partial":
        st.warning(
            f"Status: {label} - this review is incomplete. Do not treat it as a complete review."
        )
    elif document.status == "failed":
        st.error(f"Status: {label} - this {document.report_type} failed and is not complete.")
    else:
        st.warning(
            f"Status: {label} - this benchmark run is incomplete; metrics cover completed cases only."
        )


def _render_preview(
    document: ReportDocument,
    formats: dict[str, str],
    *,
    key_prefix: str,
) -> None:
    st.markdown("### Report preview")
    preview_format = st.selectbox(
        "Preview format",
        options=["markdown", "json", "html"],
        key=f"{key_prefix}_preview_format",
        format_func=lambda value: _PREVIEW_LABELS.get(value, value),
    )
    if preview_format == "markdown":
        st.markdown(formats["markdown"])
    elif preview_format == "json":
        st.code(formats["json"], language="json")
    else:
        st.caption(
            "The HTML report is a single self-contained, printable file with inline CSS and no "
            "external scripts, styles, fonts or images. All review content is HTML-escaped."
        )
        st.code(formats["html"], language="html")

    st.markdown("### Download report")
    st.caption(
        "Reports contain persisted review/benchmark data and non-secret metadata only; "
        "API tokens, credentials and raw secrets are never included."
    )
    columns = st.columns(3)
    columns[0].download_button(
        "Download JSON report",
        data=formats["json"],
        file_name=f"{key_prefix}-report-{document.metadata.get('review_id') or document.metadata.get('run_id', 'report')}{FILE_EXTENSIONS['json']}",
        mime=MIME_TYPES["json"],
        key=f"{key_prefix}_download_json",
    )
    columns[1].download_button(
        "Download Markdown report",
        data=formats["markdown"],
        file_name=f"{key_prefix}-report-{document.metadata.get('review_id') or document.metadata.get('run_id', 'report')}{FILE_EXTENSIONS['markdown']}",
        mime=MIME_TYPES["markdown"],
        key=f"{key_prefix}_download_markdown",
    )
    columns[2].download_button(
        "Download HTML report",
        data=formats["html"],
        file_name=f"{key_prefix}-report-{document.metadata.get('review_id') or document.metadata.get('run_id', 'report')}{FILE_EXTENSIONS['html']}",
        mime=MIME_TYPES["html"],
        key=f"{key_prefix}_download_html",
    )


def _render_report_summary(document: ReportDocument) -> None:
    metadata = document.metadata or {}
    st.markdown("### Selected record")
    st.caption(
        f"Report type: {_TYPE_LABELS.get(document.report_type, document.report_type)} | "
        f"Identifier: {_code(metadata.get('review_id') or metadata.get('run_id') or 'unknown')} | "
        f"Generated: {_md(metadata.get('generated_at') or 'unknown')} | "
        f"Model: {_code(document.model or 'unknown')}"
    )
    st.caption(
        f"Application: {_md(metadata.get('app_name') or 'ReviewGuard AI')} "
        f"v{_md(metadata.get('app_version') or 'unknown')} | "
        f"Schema: v{metadata.get('schema_version', 1)} | "
        f"Findings: {len(document.findings)} | Limitations: {len(document.limitations)}"
    )
    if document.summary:
        st.markdown(f"**Summary:** {_md(document.summary)}")
    _render_status(document)


def render_reports_page(settings: Settings) -> None:
    """Render the Reports page using persisted SQLite records only."""
    st.markdown("## 📄 Reports")
    st.caption(
        "Build readable JSON, Markdown and self-contained printable HTML reports from persisted "
        "review and benchmark records stored in SQLite."
    )
    database = open_database(settings)
    st.caption(f"Database: {_code(str(database.path))}")

    with st.container(border=True):
        report_type = st.selectbox(
            "Report type",
            options=["review", "benchmark"],
            key="report_type",
            format_func=lambda value: _TYPE_LABELS.get(value, value),
            help="Choose whether to report on a persisted AI review or a persisted benchmark run.",
        )

    if report_type == "review":
        repository = ReviewRepository(database)
        try:
            items, total = repository.list_reviews(limit=200, offset=0)
        except StorageError as exc:
            st.error(f"Persisted reviews could not be loaded for reports: {exc}")
            return
        except Exception as exc:
            logger.exception("Unexpected error loading reviews for reports")
            st.error(f"Persisted reviews could not be loaded for reports: {exc.__class__.__name__}: {exc}")
            return
        if not items:
            st.info(
                "No persisted reviews are available for reporting. Run an AI review from the "
                "Repository page first."
            )
            return
        options = [item.review_id for item in items]
        if st.session_state.get("report_review_id") not in options:
            st.session_state["report_review_id"] = options[0]
        selected_id = st.selectbox(
            "Persisted review",
            options=options,
            key="report_review_id",
            format_func=lambda review_id: next(
                (
                    f"{item.review_id} | {item.review_type_label} | {item.repository_name or 'unknown'} | "
                    f"{item.status.value.upper()} | {item.started_at}"
                    for item in items
                    if item.review_id == review_id
                ),
                review_id,
            ),
        )
        st.caption(f"Showing the newest {len(items)} of {total} persisted review(s).")
        try:
            record = repository.get(selected_id)
        except StorageError as exc:
            st.error(f"The selected review could not be loaded for reporting: {exc}")
            return
        except Exception as exc:
            logger.exception("Unexpected error loading review %s for reports", selected_id)
            st.error(f"The selected review could not be loaded for reporting: {exc.__class__.__name__}: {exc}")
            return
        if record is None:
            st.warning(f"Review {selected_id} no longer exists in the database.")
            return
        try:
            document = build_report(record)
            formats = report_formats(record)
        except Exception as exc:
            logger.exception("Could not build report formats for review %s", selected_id)
            st.error(f"The report could not be generated for review {selected_id}: {exc}")
            return
        _render_report_summary(document)
        _render_preview(document, formats, key_prefix="report_review")
        return

    benchmarks = BenchmarkRepository(database)
    try:
        runs = benchmarks.list_runs(limit=200)
    except StorageError as exc:
        st.error(f"Persisted benchmark runs could not be loaded for reports: {exc}")
        return
    except Exception as exc:
        logger.exception("Unexpected error loading benchmark runs for reports")
        st.error(f"Persisted benchmark runs could not be loaded for reports: {exc.__class__.__name__}: {exc}")
        return
    if not runs:
        st.info(
            "No persisted benchmark runs are available for reporting. Run a benchmark from the "
            "Benchmark page first."
        )
        return
    options = [run.run_id for run in runs]
    if st.session_state.get("report_benchmark_id") not in options:
        st.session_state["report_benchmark_id"] = options[0]
    selected_id = st.selectbox(
        "Persisted benchmark run",
        options=options,
        key="report_benchmark_id",
        format_func=lambda run_id: next(
            (
                f"{run.run_id} | {run.status.value.upper()} | "
                f"{run.completed_cases}/{run.total_cases} completed | {run.model}"
                for run in runs
                if run.run_id == run_id
            ),
            run_id,
        ),
    )
    st.caption(f"Showing the newest {len(runs)} persisted benchmark run(s).")
    try:
        run = benchmarks.get(selected_id)
    except StorageError as exc:
        st.error(f"The selected benchmark run could not be loaded for reporting: {exc}")
        return
    except Exception as exc:
        logger.exception("Unexpected error loading benchmark run %s for reports", selected_id)
        st.error(f"The selected benchmark run could not be loaded for reporting: {exc.__class__.__name__}: {exc}")
        return
    if run is None:
        st.warning(f"Benchmark run {selected_id} no longer exists in the database.")
        return
    try:
        document = build_report(run)
        formats = report_formats(run)
    except Exception as exc:
        logger.exception("Could not build report formats for benchmark %s", selected_id)
        st.error(f"The report could not be generated for benchmark run {selected_id}: {exc}")
        return
    _render_report_summary(document)
    _render_preview(document, formats, key_prefix="report_benchmark")
