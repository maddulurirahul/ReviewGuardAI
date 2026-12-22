"""Dashboard page showing live totals queried from the SQLite database.

No figures are fabricated: every number comes from :func:`get_dashboard_stats`
and an empty database shows an explicit empty state instead of placeholder
metrics. If SQLite is unavailable the page shows a friendly error.
"""

from __future__ import annotations

import logging

import streamlit as st

from reviewguard.config import Settings
from reviewguard.storage import (
    DatabaseUnavailableError,
    StorageError,
    get_dashboard_stats,
)
from reviewguard.ui.common import open_database
from reviewguard.ui.review import _code

logger = logging.getLogger(__name__)

_STATUS_LABELS = {
    "complete": "COMPLETE",
    "partial": "PARTIAL",
    "failed": "FAILED",
    "empty": "EMPTY (no changes)",
}


def _status_text(status: str) -> str:
    return _STATUS_LABELS.get(str(status), str(status).upper())


def _pct(value: object) -> str:
    try:
        return f"{float(value):.3f}"
    except (TypeError, ValueError):
        return "-"


def _render_recent_reviews(stats: object) -> None:
    st.markdown("### Recent reviews")
    reviews = stats.recent_reviews
    if not reviews:
        st.caption("No reviews have been persisted yet.")
        return
    rows = [
        {
            "Review ID": item.review_id,
            "Repository": item.repository_name or "unknown",
            "Status": _status_text(item.status.value),
            "Complete": "yes" if item.complete else "no",
            "Started (UTC)": item.started_at,
            "Model": item.model,
            "Findings": item.finding_count,
            "Rejected": item.rejected_findings,
            "Duration (s)": round(item.duration_seconds, 2),
        }
        for item in reviews
    ]
    st.dataframe(rows, hide_index=True)


def _render_recent_benchmarks(stats: object) -> None:
    st.markdown("### Recent benchmarks")
    benchmarks = stats.recent_benchmarks
    if not benchmarks:
        st.caption("No benchmark runs have been persisted yet.")
        return
    rows = []
    for run in benchmarks:
        metrics = run.metrics
        rows.append(
            {
                "Persisted run": run.run_id,
                "Dataset": run.dataset_name or run.dataset_id,
                "Model": run.model,
                "Status": _status_text(run.status.value),
                "Complete": "yes" if run.complete else "no",
                "Completed": f"{run.completed_cases}/{run.total_cases}",
                "Precision": f"{metrics.precision:.3f}",
                "Recall": f"{metrics.recall:.3f}",
                "F1": f"{metrics.f1:.3f}",
                "FPR": f"{metrics.fpr:.3f}",
                "Started (UTC)": run.started_at,
            }
        )
    st.dataframe(rows, hide_index=True)


def _render_latest_benchmark(stats: object) -> None:
    latest = stats.latest_benchmark
    if latest is None:
        return
    st.markdown("### Latest benchmark run")
    if latest.complete:
        st.success(
            f"Latest benchmark run {_code(latest.run_id)} is COMPLETE "
            f"({latest.completed_cases}/{latest.total_cases} cases)."
        )
    else:
        st.warning(
            f"Latest benchmark run {_code(latest.run_id)} is {latest.status.value.upper()} and NOT complete: "
            f"{latest.completed_cases}/{latest.total_cases} cases completed, "
            f"{latest.incomplete_cases} incomplete, {latest.failed_cases} failed, "
            f"{latest.skipped_cases} skipped. Its metrics cover completed cases only."
        )
    metrics = latest.metrics
    row = st.columns(4)
    row[0].metric("Precision", _pct(metrics.precision))
    row[1].metric("Recall", _pct(metrics.recall))
    row[2].metric("F1", _pct(metrics.f1))
    row[3].metric("FPR", _pct(metrics.fpr))
    row2 = st.columns(4)
    row2[0].metric("TP", str(metrics.tp))
    row2[1].metric("FP", str(metrics.fp))
    row2[2].metric("FN", str(metrics.fn))
    row2[3].metric("TN", str(metrics.tn))


def render_dashboard_page(settings: Settings) -> None:
    """Render the Dashboard using only data currently stored in SQLite."""
    st.markdown("## 📊 Dashboard")
    st.caption(
        "Live totals queried from the local SQLite database. Empty values mean no data has "
        "been persisted yet; nothing on this page is estimated or invented."
    )
    database = open_database(settings)
    st.caption(f"Database: {_code(str(database.path))}")

    try:
        stats = get_dashboard_stats(database)
    except DatabaseUnavailableError as exc:
        st.error(f"The dashboard database is unavailable: {exc}")
        return
    except StorageError as exc:
        st.error(f"The dashboard data could not be read from SQLite: {exc}")
        return
    except Exception as exc:  # defensive: database errors must not crash the page
        logger.exception("Unexpected error while loading dashboard statistics")
        st.error(f"The dashboard data could not be loaded: {exc.__class__.__name__}: {exc}")
        return

    if not stats.has_any_data:
        st.info(
            "No reviews or benchmark runs have been persisted yet. Run an AI review from the "
            "Repository page or a benchmark from the Benchmark page; results are saved to SQLite "
            "automatically and will appear here."
        )
        return

    st.markdown("### Reviews")
    row = st.columns(4)
    row[0].metric("Total reviews", str(stats.total_reviews))
    row[1].metric("Complete", str(stats.completed_reviews))
    row[2].metric("Partial", str(stats.partial_reviews))
    row[3].metric("Failed", str(stats.failed_reviews))
    if stats.empty_reviews:
        st.caption(
            f"Includes {stats.empty_reviews} empty-diff review(s) recorded separately from findings."
        )

    st.markdown("### Findings and quality")
    row2 = st.columns(4)
    row2[0].metric("Accepted findings", str(stats.accepted_findings))
    row2[1].metric("Rejected findings", str(stats.rejected_findings))
    row2[2].metric("Quality decisions", str(stats.quality_decisions))
    row2[3].metric("Severity groups", str(len(stats.severity_counts)))
    severity = stats.severity_counts
    sev_cols = st.columns(5)
    for column, label, key in zip(
        sev_cols,
        ("Critical", "High", "Medium", "Low", "Info"),
        ("critical", "high", "medium", "low", "info"),
    ):
        column.metric(label, str(int(severity.get(key, 0))))

    st.markdown("### Benchmarks")
    row3 = st.columns(4)
    row3[0].metric("Total benchmark runs", str(stats.total_benchmarks))
    row3[1].metric("Complete benchmark runs", str(stats.completed_benchmarks))
    row3[2].metric("Incomplete benchmark runs", str(stats.incomplete_benchmarks))
    row3[3].metric("Failed benchmark runs", str(stats.failed_benchmarks))
    if stats.latest_benchmark is not None:
        latest = stats.latest_benchmark
        row4 = st.columns(4)
        row4[0].metric("Latest precision", _pct(latest.metrics.precision))
        row4[1].metric("Latest recall", _pct(latest.metrics.recall))
        row4[2].metric("Latest F1", _pct(latest.metrics.f1))
        row4[3].metric("Latest FPR", _pct(latest.metrics.fpr))

    _render_latest_benchmark(stats)
    _render_recent_reviews(stats)
    _render_recent_benchmarks(stats)
