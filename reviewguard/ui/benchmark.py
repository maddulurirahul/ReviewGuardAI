"""Streamlit page for the Phase 6 historical bug benchmark.

The page shows the validated benchmark dataset, lets the user choose cases and
a model, runs the benchmark through the existing five-agent review pipeline,
and displays transparent matching decisions and aggregate metrics. Complete,
incomplete, failed and skipped outcomes are always shown distinctly. Saved
benchmark runs are loaded from JSON for history inspection and export.

Review logic, matching, metrics and persistence live in
``reviewguard.benchmarking``; this module only handles Streamlit state and
presentation.
"""

from __future__ import annotations

import html
import json
import logging
from pathlib import Path

import streamlit as st

from reviewguard.benchmarking.dataset_loader import (
    BenchmarkDatasetError,
    LoadedBenchmarkDataset,
    load_dataset,
)
from reviewguard.benchmarking.models import (
    BenchmarkCaseResult,
    BenchmarkCaseStatus,
    BenchmarkMetrics,
    BenchmarkRun,
    BenchmarkRunStatus,
)
from reviewguard.benchmarking.result_store import BenchmarkResultStoreError, JsonBenchmarkResultStore
from reviewguard.benchmarking.runner import run_benchmark
from reviewguard.config import Settings
from reviewguard.storage import BenchmarkRepository, StorageError
from reviewguard.ui.common import open_database
from reviewguard.ui.review import _code, _md

logger = logging.getLogger(__name__)

_DATASET_PATH_KEY = "benchmark_dataset_path"
_SELECTED_CASES_KEY = "benchmark_selected_cases"
_MODEL_KEY = "benchmark_model"
_LATEST_RUN_KEY = "benchmark_latest_run"
_SELECTED_RUN_KEY = "benchmark_inspect_run_id"

_CSS = """
<style>
.rg-bench-chart {
    border: 1px solid rgba(148, 163, 184, 0.35);
    border-radius: 12px;
    padding: 0.9rem 1rem 0.6rem 1rem;
    margin: 0.35rem 0 0.5rem 0;
}
.rg-bench-bar-row {
    display: flex;
    align-items: center;
    gap: 0.7rem;
    margin: 0.38rem 0;
}
.rg-bench-bar-label {
    width: 7.5rem;
    flex: 0 0 7.5rem;
    font-size: 0.86rem;
    font-weight: 600;
}
.rg-bench-bar-track {
    flex: 1 1 auto;
    height: 0.72rem;
    background: rgba(148, 163, 184, 0.25);
    border-radius: 999px;
    overflow: hidden;
}
.rg-bench-bar-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #1d4ed8, #0e7490);
}
.rg-bench-bar-value {
    width: 3.6rem;
    flex: 0 0 3.6rem;
    text-align: right;
    font-variant-numeric: tabular-nums;
    font-size: 0.86rem;
}
</style>
"""


def _format_line_range(start: int | None, end: int | None) -> str:
    if start is None and end is None:
        return "unknown"
    if start is not None and end is not None and start != end:
        return f"{start}-{end}"
    return str(start if start is not None else end)


def _render_dataset_overview(loaded: LoadedBenchmarkDataset) -> None:
    """Show dataset identity, fingerprint and the case table."""
    dataset = loaded.dataset
    st.markdown("### Dataset overview")
    st.markdown(
        f"**{_md(dataset.name)}** ({_code(dataset.dataset_id)}, schema v{dataset.schema_version})"
    )
    if dataset.description:
        st.caption(_md(dataset.description))

    enabled_count = sum(1 for case in dataset.cases if case.enabled)
    col_cases, col_enabled, col_fingerprint, col_path = st.columns([1, 1, 2, 3])
    col_cases.metric("Cases", len(dataset.cases))
    col_enabled.metric("Enabled", enabled_count)
    with col_fingerprint:
        st.metric("Fingerprint (short)", loaded.fingerprint[:12])
    with col_path:
        st.metric("Dataset path", str(loaded.path.name))
    st.caption(f"Dataset fingerprint (SHA-256 of canonical JSON): {_code(loaded.fingerprint)}")
    st.caption(f"Dataset file: {_code(str(loaded.path))}")

    rows = []
    for case in dataset.cases:
        target_short = case.review_input.target_commit[:7]
        rows.append(
            {
                "Case ID": case.id,
                "Name": case.name,
                "Enabled": "yes" if case.enabled else "no",
                "File": case.ground_truth.file_path,
                "Lines": _format_line_range(
                    case.ground_truth.line_start, case.ground_truth.line_end
                ),
                "Category": case.ground_truth.category.value,
                "Severity": case.ground_truth.severity.value,
                "Evaluated commit": target_short,
            }
        )
    st.dataframe(rows, hide_index=True)
    st.caption(
        "Ground truth is used only for scoring after a review finishes. Fixing-commit metadata, "
        "ground-truth explanations and expected findings are never included in review prompts or "
        "review context."
    )


def _render_run_controls(
    loaded: LoadedBenchmarkDataset,
    settings: Settings,
) -> None:
    """Show case selection, model input and the run button."""
    st.markdown("### Run benchmark")
    dataset = loaded.dataset
    all_ids = [case.id for case in dataset.cases]
    enabled_ids = [case.id for case in dataset.cases if case.enabled]
    names = {case.id: case.name for case in dataset.cases}
    enabled = {case.id: case.enabled for case in dataset.cases}

    if _SELECTED_CASES_KEY not in st.session_state or any(
        item not in all_ids for item in st.session_state.get(_SELECTED_CASES_KEY, [])
    ):
        st.session_state[_SELECTED_CASES_KEY] = list(enabled_ids)

    def case_label(case_id: str) -> str:
        suffix = "" if enabled.get(case_id, False) else " (disabled -> skipped)"
        return f"{case_id} - {names.get(case_id, '')}{suffix}"

    with st.container(border=True):
        selected = st.multiselect(
            "Cases to run",
            options=all_ids,
            key=_SELECTED_CASES_KEY,
            format_func=case_label,
            help="Select one case for a single-case run, several for a selected run, or all enabled cases.",
        )
        model_input = st.text_input(
            "Ollama model for benchmark cases",
            value=settings.ollama_model,
            key=_MODEL_KEY,
            help="Any model installed in Ollama, for example llama3.2:1b.",
        )
        st.caption(
            f"Each selected case runs the existing five-agent review with model "
            f"{_code((model_input or '').strip() or settings.ollama_model)} at "
            f"{_code(settings.ollama_host)}. Cases run sequentially; local models can "
            "take several minutes per case. Results are saved as JSON under "
            f"{_code(str(settings.benchmark_results_dir))}."
        )
        run_clicked = st.button(
            "Run selected benchmark cases",
            key="benchmark_run_button",
            type="primary",
        )

    if not run_clicked:
        return
    chosen_model = (model_input or "").strip()
    if not selected:
        st.error("Select at least one benchmark case to run.")
        return
    if not chosen_model:
        st.error("Please enter an Ollama model name, for example llama3.2:1b.")
        return

    try:
        with st.spinner(
            f"Running {len(selected)} benchmark case(s) with '{chosen_model}'. "
            "Local models can take several minutes per case..."
        ):
            run = run_benchmark(
                loaded,
                case_ids=list(selected),
                settings=settings,
                model=chosen_model,
            )
    except Exception as exc:  # invalid selections or unexpected runner setup errors
        logger.exception("Unexpected error while running the benchmark")
        st.error(f"The benchmark could not run: {exc}")
        return

    st.session_state[_LATEST_RUN_KEY] = run
    st.session_state[_SELECTED_RUN_KEY] = run.run_id
    logger.info("Benchmark UI finished run %s (complete=%s)", run.run_id, run.complete)


def _metric_chart_html(metrics: BenchmarkMetrics) -> str:
    """Self-contained HTML bar chart for the 0..1 metrics."""
    values = (
        ("Precision", metrics.precision),
        ("Recall", metrics.recall),
        ("F1", metrics.f1),
        ("FPR (proxy)", metrics.fpr),
    )
    rows: list[str] = []
    for label, value in values:
        bounded = max(0.0, min(1.0, float(value)))
        pct = bounded * 100.0
        rows.append(
            '<div class="rg-bench-bar-row">'
            f'<span class="rg-bench-bar-label">{html.escape(label)}</span>'
            '<div class="rg-bench-bar-track">'
            f'<div class="rg-bench-bar-fill" style="width:{pct:.1f}%"></div>'
            "</div>"
            f'<span class="rg-bench-bar-value">{bounded:.3f}</span>'
            "</div>"
        )
    return '<div class="rg-bench-chart">' + "".join(rows) + "</div>"


def _render_case_detail(case: BenchmarkCaseResult) -> None:
    """Render status, ground truth, matching, findings and limitations for one case."""
    if case.status == BenchmarkCaseStatus.FAILED:
        st.error(
            f"Case failed: {case.error_type or 'Error'}: {_md(case.error_message or 'unknown error')}"
        )
    elif case.status == BenchmarkCaseStatus.INCOMPLETE:
        st.warning(
            "This case returned an incomplete review and is excluded from aggregate metrics. "
            "Its scores below are partial and are not a completed benchmark case."
        )
    elif case.status == BenchmarkCaseStatus.SKIPPED:
        st.info(f"Case skipped: {_md(case.error_message or 'skipped')}")
    else:
        st.success("Case completed: the five-agent review finished and was scored.")

    st.caption(
        f"Repository: {_code(case.repository or 'unknown')} | base {_code((case.base_commit or '')[:7])} "
        f"-> evaluated {_code((case.evaluated_commit or '')[:7])} | model {_code(case.model or 'unknown')} "
        f"| started {_md(case.started_at or 'n/a')} | duration {case.duration_seconds:.2f} s"
    )

    st.markdown(
        "**Ground truth (scoring metadata only):** "
        f"{_code(case.ground_truth_file or 'unknown')}"
        f":{_code(_format_line_range(case.ground_truth_line_start, case.ground_truth_line_end))} "
        f"| category {_md(case.ground_truth_category or 'unknown')} "
        f"| severity {_md(case.ground_truth_severity or 'unknown')}"
    )
    if case.ground_truth_explanation:
        st.caption(f"Ground-truth explanation: {_md(case.ground_truth_explanation)}")
    st.caption(
        f"Fixing commit (never sent to review): {_code(case.fix_commit or 'unknown')}"
    )

    m = case.metrics
    st.caption(
        f"TP={m.tp} | FP={m.fp} | FN={m.fn} | TN={m.tn} | Precision={m.precision:.3f} | "
        f"Recall={m.recall:.3f} | F1={m.f1:.3f} | FPR={m.fpr:.3f}"
    )
    if case.status != BenchmarkCaseStatus.FAILED and case.status != BenchmarkCaseStatus.SKIPPED:
        st.caption(
            f"Review status: {_code(case.review_status or 'unknown')} | complete={case.complete} "
            f"| changed lines={case.changed_lines_total} | eligible non-ground-truth lines="
            f"{case.eligible_non_ground_truth_lines} | flagged eligible lines={case.flagged_eligible_lines}"
        )
        if case.review_summary:
            st.markdown(f"**Review summary:** {_md(case.review_summary)}")

    matching = case.matching
    if matching is None:
        st.caption("No matching decisions were produced because this case did not complete a review.")
    else:
        st.markdown(
            f"**Matching:** {len(matching.matches)} true positive(s), "
            f"{len(matching.unmatched_predictions)} false positive(s), "
            f"{len(matching.unmatched_ground_truth)} false negative(s), "
            f"{matching.duplicate_predictions} duplicate prediction(s)."
        )
        if matching.matches:
            st.markdown("**True positives**")
            for decision in matching.matches:
                st.markdown(
                    f"- {_code(decision.predicted_id or '?')} at "
                    f"{_code(f'{decision.predicted_file}:{decision.predicted_line}')} "
                    f"({_md(decision.predicted_category)}) matched ground truth "
                    f"{_code(f'{decision.ground_truth_file}:{decision.ground_truth_line_start}-{decision.ground_truth_line_end}')} "
                    f"({_md(decision.ground_truth_category)}): {_md(decision.reason)}"
                )
        if matching.unmatched_predictions:
            st.markdown("**False positives (unmatched predictions)**")
            for decision in matching.unmatched_predictions:
                st.markdown(
                    f"- {_code(decision.predicted_id or '?')} at "
                    f"{_code(f'{decision.predicted_file}:{decision.predicted_line}')} "
                    f"({_md(decision.predicted_category)}): {_md(decision.reason)}"
                )
        if matching.unmatched_ground_truth:
            st.markdown("**False negatives (unmatched ground truth)**")
            for decision in matching.unmatched_ground_truth:
                st.markdown(
                    f"- Ground truth at "
                    f"{_code(f'{decision.ground_truth_file}:{decision.ground_truth_line_start}-{decision.ground_truth_line_end}')} "
                    f"({_md(decision.ground_truth_category)}): {_md(decision.reason)}"
                )

    if case.findings:
        st.markdown(f"**Accepted findings ({len(case.findings)})**")
        for raw in case.findings:
            if not isinstance(raw, dict):
                continue
            try:
                confidence = float(raw.get("confidence", 0.0))
            except (TypeError, ValueError):
                confidence = 0.0
            location = f"{raw.get('file_path', '?')}:{raw.get('line', '?')}"
            st.markdown(
                f"- **{_md(raw.get('id', '?'))} - {_md(raw.get('title', ''))}** "
                f"({_md(raw.get('category', ''))}, severity {_md(raw.get('severity', ''))}, "
                f"confidence {confidence:.0%}, {_md(raw.get('certainty', ''))}) at {_code(location)} "
                f"({_md(raw.get('side', ''))} side; source {_md(raw.get('source_agent', ''))})"
            )
            st.markdown(f"  {_md(raw.get('description', ''))}")
            evidence = str(raw.get("code_evidence", "") or "")
            if evidence:
                st.code(evidence, language=None)
            st.markdown(f"  **Recommended fix:** {_md(raw.get('recommended_fix', ''))}")
    elif case.status in (BenchmarkCaseStatus.COMPLETED, BenchmarkCaseStatus.INCOMPLETE):
        st.info("No findings were accepted by the review for this case.")

    if case.rejected_details:
        with st.expander(f"Rejected findings ({len(case.rejected_details)})"):
            for rejected in case.rejected_details:
                location = rejected.file_path or "unknown"
                if rejected.line is not None:
                    location = f"{location}:{rejected.line}"
                st.markdown(
                    f"- **{_md(rejected.title or '(untitled)')}** at {_code(location)} "
                    f"stage {_md(rejected.stage or 'unknown')}, category {_md(rejected.category or 'unknown')}: "
                    f"{_md(rejected.reason or 'no reason recorded')}"
                )

    if case.limitations:
        st.markdown("**Limitations**")
        for item in case.limitations:
            st.markdown(f"- {_md(item)}")


def _render_run(run: BenchmarkRun, store: JsonBenchmarkResultStore) -> None:
    """Render one benchmark run with metrics, charts, FP/FN summaries and export."""
    st.markdown("### Selected benchmark run")
    st.markdown(f"**Run ID:** {_code(run.run_id)}")

    if run.complete and run.status == BenchmarkRunStatus.COMPLETE:
        st.success(
            f"Benchmark run complete: {run.completed_cases}/{run.total_cases} case(s) completed."
        )
    else:
        st.error(
            f"{run.status.value.upper()} BENCHMARK RUN: {run.completed_cases}/{run.total_cases} "
            f"case(s) completed, {run.incomplete_cases} incomplete, {run.failed_cases} failed, "
            f"{run.skipped_cases} skipped. Do not treat these metrics as a complete benchmark result."
        )

    st.caption(
        f"Dataset: {_md(run.dataset_name or run.dataset_id)} ({_code(run.dataset_id)}) | "
        f"model: {_code(run.model)} | started: {_md(run.started_at)} | completed: {_md(run.completed_at)} "
        f"| duration: {run.duration_seconds:.2f} s"
    )
    st.caption(f"Dataset fingerprint: {_code(run.dataset_fingerprint)}")
    if run.saved_path:
        st.caption(f"Saved JSON: {_code(run.saved_path)}")
    if run.persistence_error:
        st.warning(f"The benchmark result could not be saved automatically: {_md(run.persistence_error)}")

    metrics = run.metrics
    row1 = st.columns(4)
    row1[0].metric("TP", str(metrics.tp))
    row1[1].metric("FP", str(metrics.fp))
    row1[2].metric("FN", str(metrics.fn))
    row1[3].metric("TN", str(metrics.tn))
    row2 = st.columns(4)
    row2[0].metric("Precision", f"{metrics.precision:.3f}")
    row2[1].metric("Recall", f"{metrics.recall:.3f}")
    row2[2].metric("F1", f"{metrics.f1:.3f}")
    row2[3].metric("FPR", f"{metrics.fpr:.3f}")

    st.markdown("#### Metric chart")
    st.markdown(_metric_chart_html(metrics), unsafe_allow_html=True)
    st.caption(
        "Precision, Recall, F1 and FPR are shown on a 0-1 scale. FPR is a line-level proxy: "
        "eligible changed lines outside ground-truth bug locations that are not flagged by accepted "
        "findings count as TN. It is not a universal code-review false-positive rate. Zero "
        "denominators are reported as 0.0."
    )

    with st.expander("Metric definitions, zero-denominator rules and limitations"):
        for name, formula in metrics.formulas.items():
            st.markdown(f"- **{_md(name)}**: {_code(formula)}")
        for item in run.limitations:
            st.markdown(f"- {_md(item)}")

    with st.expander("Reproducibility metadata"):
        st.markdown(f"- Dataset fingerprint: {_code(run.dataset_fingerprint)}")
        st.markdown(f"- Dataset path: {_code(run.dataset_path or 'unknown')}")
        st.markdown(f"- Aggregate metrics cover cases: {_code(', '.join(run.scored_case_ids) or 'none')}")
        st.code(
            json.dumps(
                {"config": run.config, "reproducibility": run.reproducibility},
                indent=2,
                sort_keys=True,
                default=str,
            ),
            language="json",
        )

    if run.errors:
        with st.expander(f"Run errors ({len(run.errors)})", expanded=not run.complete):
            for error in run.errors:
                st.markdown(f"- {_md(error)}")

    st.markdown("#### Case results")
    case_rows = []
    for case in run.cases:
        cm = case.metrics
        case_rows.append(
            {
                "Case ID": case.case_id,
                "Name": case.name,
                "Status": case.status.value,
                "Complete": "yes" if case.complete else "no",
                "TP": cm.tp,
                "FP": cm.fp,
                "FN": cm.fn,
                "TN": cm.tn,
                "Precision": round(cm.precision, 3),
                "Recall": round(cm.recall, 3),
                "F1": round(cm.f1, 3),
                "FPR": round(cm.fpr, 3),
                "Error": f"{case.error_type}: {case.error_message}" if case.error_message else "",
            }
        )
    st.dataframe(case_rows, hide_index=True)

    for case in run.cases:
        with st.expander(
            f"{case.case_id} - {case.name} [{case.status.value}]",
            expanded=len(run.cases) <= 3,
        ):
            _render_case_detail(case)

    st.markdown("#### False-positive and false-negative summary")
    fp_rows = []
    fn_rows = []
    has_matching = False
    for case in run.cases:
        if case.matching is None:
            continue
        has_matching = True
        for decision in case.matching.unmatched_predictions:
            fp_rows.append(
                {
                    "Case": case.case_id,
                    "Predicted ID": decision.predicted_id or "",
                    "Location": f"{decision.predicted_file}:{decision.predicted_line}",
                    "Category": decision.predicted_category,
                    "Explanation": decision.reason,
                }
            )
        for decision in case.matching.unmatched_ground_truth:
            fn_rows.append(
                {
                    "Case": case.case_id,
                    "Ground truth location": (
                        f"{decision.ground_truth_file}:{decision.ground_truth_line_start}-"
                        f"{decision.ground_truth_line_end}"
                    ),
                    "Category": decision.ground_truth_category,
                    "Explanation": decision.reason,
                }
            )
    if fp_rows:
        st.markdown(f"**False positives ({len(fp_rows)})**")
        st.dataframe(fp_rows, hide_index=True)
    elif has_matching:
        st.success("No false-positive predictions in scored cases.")
    else:
        st.caption("No matching decisions are available for this run.")
    if fn_rows:
        st.markdown(f"**False negatives ({len(fn_rows)})**")
        st.dataframe(fn_rows, hide_index=True)
    elif has_matching:
        st.success("No false-negative ground truths in scored cases.")
    else:
        st.caption("No ground-truth matching decisions are available for this run.")

    st.download_button(
        "Download benchmark run (JSON)",
        data=store.export_text(run),
        file_name=f"reviewguard-benchmark-{run.run_id}.json",
        mime="application/json",
        key="benchmark_download_json",
    )


def _history_label(run: BenchmarkRun) -> str:
    return (
        f"{run.run_id} | {run.status.value} | {run.completed_cases}/{run.total_cases} completed "
        f"| {run.model}"
    )


def _render_history(store: JsonBenchmarkResultStore) -> None:
    """Show saved runs, select one and display its detailed results."""
    st.markdown("### Benchmark history")
    try:
        saved_runs = store.list_runs()
    except BenchmarkResultStoreError as exc:
        st.warning(f"Benchmark history could not be loaded: {exc}")
        saved_runs = []
    except Exception as exc:  # storage must never crash the page
        logger.exception("Unexpected error while loading benchmark history")
        st.warning(f"Benchmark history could not be loaded: {exc}")
        saved_runs = []

    latest_obj = st.session_state.get(_LATEST_RUN_KEY)
    if not isinstance(latest_obj, BenchmarkRun):
        latest_obj = None

    by_id: dict[str, BenchmarkRun] = {run.run_id: run for run in saved_runs}
    options: list[str] = [run.run_id for run in saved_runs]
    if latest_obj is not None and latest_obj.run_id not in by_id:
        options.insert(0, latest_obj.run_id)
        by_id[latest_obj.run_id] = latest_obj

    if not options:
        st.info(
            "No benchmark runs have been saved yet. Select cases above and run the benchmark; "
            f"JSON results are saved under {_code(str(store.results_dir))}."
        )
        return

    st.caption(
        f"Saved JSON results in {_code(str(store.results_dir))}. Newest first. "
        "Incomplete runs remain visibly incomplete in history."
    )
    history_rows = []
    for run_id in options:
        item = by_id[run_id]
        m = item.metrics
        history_rows.append(
            {
                "Run ID": item.run_id,
                "Started (UTC)": item.started_at,
                "Dataset": item.dataset_id,
                "Model": item.model,
                "Status": item.status.value,
                "Complete": "yes" if item.complete else "no",
                "Completed": f"{item.completed_cases}/{item.total_cases}",
                "Incomplete": item.incomplete_cases,
                "Failed": item.failed_cases,
                "Skipped": item.skipped_cases,
                "TP": m.tp,
                "FP": m.fp,
                "FN": m.fn,
                "TN": m.tn,
                "Precision": round(m.precision, 3),
                "Recall": round(m.recall, 3),
                "F1": round(m.f1, 3),
                "FPR": round(m.fpr, 3),
            }
        )
    st.dataframe(history_rows, hide_index=True)

    if _SELECTED_RUN_KEY not in st.session_state or st.session_state[_SELECTED_RUN_KEY] not in options:
        st.session_state[_SELECTED_RUN_KEY] = options[0]

    selected_id = st.selectbox(
        "Inspect benchmark run",
        options=options,
        key=_SELECTED_RUN_KEY,
        format_func=lambda run_id: _history_label(by_id[run_id]),
    )
    run = by_id.get(selected_id)
    if run is None:
        try:
            run = store.load(selected_id)
        except BenchmarkResultStoreError as exc:
            st.error(f"The selected benchmark run could not be loaded: {exc}")
            return
    _render_run(run, store)


def render_benchmark_page(settings: Settings) -> None:
    """Render the complete Phase 6 Historical Bug Benchmark page."""
    st.html(_CSS)
    st.markdown("## 🧪 Historical Bug Benchmark")
    st.caption(
        "Phase 6 benchmarks run the existing five-agent review on deterministic synthetic historical "
        "bug cases. A bug-fixing commit and ground-truth finding stay strictly outside the review "
        "input and are used only for transparent matching and metrics."
    )

    if _DATASET_PATH_KEY not in st.session_state:
        st.session_state[_DATASET_PATH_KEY] = str(settings.benchmark_dataset_path)

    with st.container(border=True):
        dataset_path_text = st.text_input(
            "Benchmark dataset JSON",
            key=_DATASET_PATH_KEY,
            help="Path to a benchmark dataset JSON file. Defaults to BENCHMARK_DATASET_PATH.",
        )

    loaded: LoadedBenchmarkDataset | None = None
    load_error: str | None = None
    raw_path = (dataset_path_text or "").strip()
    if not raw_path:
        load_error = "Please enter the path to a benchmark dataset JSON file."
    else:
        try:
            loaded = load_dataset(Path(raw_path).expanduser())
        except BenchmarkDatasetError as exc:
            load_error = str(exc)
        except Exception as exc:  # defensive: page must not crash on a bad path
            logger.exception("Unexpected error while loading benchmark dataset")
            load_error = str(exc)

    if load_error is not None:
        st.error(f"Benchmark dataset could not be loaded: {load_error}")
    else:
        assert loaded is not None
        _render_dataset_overview(loaded)
        _render_run_controls(loaded, settings)

    store = JsonBenchmarkResultStore(settings.benchmark_results_dir)
    _render_history(store)
    _render_persisted_history(settings)


def _metric_delta(current: float, previous: float) -> str:
    delta = float(current) - float(previous)
    return f"{delta:+.3f}"


def _render_persisted_history(settings: Settings) -> None:
    """Show benchmark runs persisted in SQLite with comparisons and metric history."""
    st.markdown("### Persisted benchmark history (SQLite)")
    database = open_database(settings)
    repository = BenchmarkRepository(database)
    try:
        runs = repository.list_runs(limit=50)
    except StorageError as exc:
        st.warning(f"Persisted benchmark history could not be loaded from SQLite: {exc}")
        return
    except Exception as exc:  # storage problems must never crash the page
        logger.exception("Unexpected error while loading persisted benchmark history")
        st.warning(
            f"Persisted benchmark history could not be loaded from SQLite: "
            f"{exc.__class__.__name__}: {exc}"
        )
        return

    st.caption(f"Database: {_code(str(database.path))}")
    if not runs:
        st.info(
            "No benchmark runs have been persisted to SQLite yet. Completed benchmark runs "
            "are saved automatically to the local SQLite database."
        )
        return

    history_rows = []
    metric_rows = []
    for item in runs:
        m = item.metrics
        history_rows.append(
            {
                "Persisted run": item.run_id,
                "Started (UTC)": item.started_at,
                "Dataset": item.dataset_name or item.dataset_id,
                "Model": item.model,
                "Status": item.status.value,
                "Complete": "yes" if item.complete else "no",
                "Completed / total": f"{item.completed_cases}/{item.total_cases}",
                "TP": m.tp,
                "FP": m.fp,
                "FN": m.fn,
                "TN": m.tn,
                "Precision": round(m.precision, 3),
                "Recall": round(m.recall, 3),
                "F1": round(m.f1, 3),
                "FPR": round(m.fpr, 3),
            }
        )
        metric_rows.append(
            {
                "Persisted run": item.run_id,
                "Dataset": item.dataset_id,
                "Model": item.model,
                "Status": item.status.value,
                "Precision": round(m.precision, 3),
                "Recall": round(m.recall, 3),
                "F1": round(m.f1, 3),
                "FPR": round(m.fpr, 3),
            }
        )
    st.caption(
        "Newest persisted run first. Incomplete and failed runs remain visibly marked and their "
        "metrics cover completed cases only."
    )
    st.dataframe(history_rows, hide_index=True)

    st.markdown("#### Metric history")
    st.dataframe(metric_rows, hide_index=True)

    options = [item.run_id for item in runs]
    by_id = {item.run_id: item for item in runs}
    if st.session_state.get("benchmark_persisted_run_select") not in options:
        st.session_state["benchmark_persisted_run_select"] = options[0]
    selected_id = st.selectbox(
        "Inspect persisted benchmark run",
        options=options,
        key="benchmark_persisted_run_select",
        format_func=lambda run_id: (
            f"{run_id} | {by_id[run_id].status.value} | "
            f"{by_id[run_id].completed_cases}/{by_id[run_id].total_cases} completed | "
            f"{by_id[run_id].model}"
        ),
    )
    selected = by_id.get(selected_id)
    if selected is None:
        return

    if selected.complete and selected.status == BenchmarkRunStatus.COMPLETE:
        st.success(
            f"Persisted run COMPLETE: {selected.completed_cases}/{selected.total_cases} "
            "case(s) completed."
        )
    else:
        st.warning(
            f"Persisted benchmark run {selected.status.value.upper()}: "
            f"{selected.completed_cases}/{selected.total_cases} case(s) completed, "
            f"{selected.incomplete_cases} incomplete, {selected.failed_cases} failed, "
            f"{selected.skipped_cases} skipped. Do not treat these metrics as a complete benchmark result."
        )

    try:
        previous = repository.previous_run(selected)
    except Exception as exc:
        logger.exception("Could not load previous benchmark run for comparison")
        st.warning(f"Previous-run comparison could not be loaded: {exc}")
        previous = None
    st.markdown("#### Previous-run comparison")
    if previous is None:
        st.caption(
            "No previous persisted run exists for the same dataset and model, so there is "
            "nothing to compare yet."
        )
    else:
        st.caption(
            f"Comparing {_code(selected.run_id)} against the previous persisted run "
            f"{_code(previous.run_id)} (dataset {_code(selected.dataset_id)}, model {_code(selected.model)}). "
            f"Previous status: {previous.status.value.upper()} "
            f"({'complete' if previous.complete else 'not complete'})."
        )
        comparison_rows = []
        for label, attr in (
            ("TP", "tp"),
            ("FP", "fp"),
            ("FN", "fn"),
            ("TN", "tn"),
            ("Precision", "precision"),
            ("Recall", "recall"),
            ("F1", "f1"),
            ("FPR", "fpr"),
        ):
            current_value = getattr(selected.metrics, attr)
            previous_value = getattr(previous.metrics, attr)
            if isinstance(current_value, int) and attr in ("tp", "fp", "fn", "tn"):
                delta = f"{current_value - previous_value:+d}"
                cur_text, prev_text = str(current_value), str(previous_value)
            else:
                delta = _metric_delta(current_value, previous_value)
                cur_text = f"{current_value:.3f}"
                prev_text = f"{previous_value:.3f}"
            comparison_rows.append(
                {
                    "Metric": label,
                    "Selected run": cur_text,
                    "Previous run": prev_text,
                    "Change": delta,
                }
            )
        st.dataframe(comparison_rows, hide_index=True)

    st.markdown("#### Persisted case details")
    for case in selected.cases:
        with st.expander(
            f"Persisted {case.case_id} - {case.name} [{case.status.value}]",
            expanded=len(selected.cases) <= 3,
        ):
            _render_case_detail(case)

    store = JsonBenchmarkResultStore(settings.benchmark_results_dir)
    with st.expander("Export persisted benchmark run (JSON)"):
        st.caption(
            "The selected SQLite-persisted benchmark run can be exported as JSON. Enable the "
            "checkbox to reveal the download button."
        )
        if st.checkbox(
            "Show persisted JSON download button",
            key="benchmark_show_persisted_export",
        ):
            st.download_button(
                "Download persisted benchmark run (JSON)",
                data=store.export_text(selected),
                file_name=f"reviewguard-persisted-benchmark-{selected.run_id}.json",
                mime="application/json",
                key="benchmark_persisted_download_json",
            )
