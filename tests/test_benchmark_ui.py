"""UI tests for the Phase 6 Historical Bug Benchmark page using Streamlit AppTest.

No live Ollama model is called: the real runner is wrapped with a scripted
structured LLM, or saved JSON results are loaded from a temporary directory.
UI tests open a local Streamlit test server, so on low-RAM machines run them
one test per process.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from reviewguard import __version__
from reviewguard.benchmarking import (
    BenchmarkCaseResult,
    BenchmarkCaseStatus,
    BenchmarkRun,
    BenchmarkRunStatus,
    JsonBenchmarkResultStore,
    MatchDecision,
    MatchingResult,
    compute_metrics,
)
from reviewguard.config import PROJECT_ROOT

DATASET_PATH = PROJECT_ROOT / "benchmarks" / "datasets" / "local_bug_benchmark.json"


def _runtime_script(results_dir: Path, dataset_path: Path, *, force_raise: bool = False) -> str:
    """Build a standalone page script that never touches a real Ollama model."""
    template = r'''
from pathlib import Path

import streamlit as st

import reviewguard.ui.benchmark as benchmark_ui
from reviewguard.benchmarking import run_benchmark as real_run_benchmark
from reviewguard.config import Settings
from tests.test_benchmarking import perfect_benchmark_llm

RESULTS_DIR = Path(__RESULTS_DIR__)
DATASET_PATH = Path(__DATASET_PATH__)
FORCE_RAISE = __FORCE_RAISE__

settings = Settings(
    app_env="testing",
    log_level="INFO",
    log_dir=RESULTS_DIR / "logs",
    ollama_host="http://localhost:11434",
    ollama_model="test-model",
    ollama_timeout=5.0,
    ollama_review_timeout=30.0,
    benchmark_dataset_path=DATASET_PATH,
    benchmark_results_dir=RESULTS_DIR,
)


def ui_run_benchmark(loaded, *, case_ids, settings, model):
    calls = st.session_state.setdefault("benchmark_ui_calls", [])
    calls.append(
        {
            "case_ids": list(case_ids),
            "model": model,
            "dataset_id": loaded.dataset.dataset_id,
            "results_dir": str(settings.benchmark_results_dir),
        }
    )
    if FORCE_RAISE:
        raise RuntimeError("simulated benchmark runner failure")
    return real_run_benchmark(
        loaded,
        case_ids=case_ids,
        settings=settings,
        model=model,
        llm_factory=perfect_benchmark_llm,
    )


benchmark_ui.run_benchmark = ui_run_benchmark
benchmark_ui.render_benchmark_page(settings)
'''
    return (
        template.replace("__RESULTS_DIR__", json.dumps(str(results_dir)))
        .replace("__DATASET_PATH__", json.dumps(str(dataset_path)))
        .replace("__FORCE_RAISE__", "True" if force_raise else "False")
    )


def _texts(items) -> list[str]:
    return [str(getattr(item, "value", "")) for item in items]


def _markdown_text(app: AppTest) -> str:
    return "\n".join(_texts(app.markdown))


def _metrics(app: AppTest) -> dict[str, str]:
    return {metric.label: metric.value for metric in app.metric}


def _finding_dict() -> dict:
    return {
        "id": "F-01",
        "category": "Error Handling",
        "title": "Division by zero not handled",
        "description": "divide() divides by b without checking whether b is zero.",
        "file_path": "mod.py",
        "line": 2,
        "side": "target",
        "severity": "high",
        "confidence": 0.8,
        "certainty": "confirmed",
        "code_evidence": "return a / b",
        "recommended_fix": "Check b == 0 before dividing.",
        "source_agent": "error-handling-review",
    }


def _completed_case(*, case_id: str = "case-ok", with_matching: bool = True) -> BenchmarkCaseResult:
    matching = None
    if with_matching:
        matching = MatchingResult(
            matches=[
                MatchDecision(
                    matched=True,
                    ground_truth_index=0,
                    predicted_id="F-01",
                    predicted_file="mod.py",
                    predicted_line=2,
                    predicted_category="Error Handling",
                    ground_truth_file="mod.py",
                    ground_truth_line_start=2,
                    ground_truth_line_end=2,
                    ground_truth_category="Error Handling",
                    line_distance=0,
                    text_similarity=0.75,
                    score=1.75,
                    reason=(
                        "matched mod.py:2 to ground truth 0 (mod.py:2-2); "
                        "line distance 0, text similarity 0.75 (per-ground-truth matching rules)"
                    ),
                )
            ]
            if with_matching
            else []
        )
    return BenchmarkCaseResult(
        case_id=case_id,
        name="Completed case",
        description="A completed synthetic benchmark case.",
        status=BenchmarkCaseStatus.COMPLETED,
        complete=True,
        repository="repo",
        base_commit="a" * 40,
        evaluated_commit="b" * 40,
        fix_commit="c" * 40,
        model="test-model",
        metrics=compute_metrics(1, 0, 0, 2) if with_matching else compute_metrics(0, 0, 0, 0),
        matching=matching,
        findings=[_finding_dict()] if with_matching else [],
        review_status="complete",
        review_summary="The five-agent review completed.",
        ground_truth_file="mod.py",
        ground_truth_line_start=2,
        ground_truth_line_end=2,
        ground_truth_category="Error Handling",
        ground_truth_severity="high",
        ground_truth_explanation="Division by zero handling is missing in divide().",
        changed_lines_total=4,
        eligible_non_ground_truth_lines=3,
        flagged_eligible_lines=0,
        limitations=[],
        started_at="2026-01-01T09:00:00+00:00",
        completed_at="2026-01-01T09:00:01+00:00",
        duration_seconds=1.0,
    )


def _complete_run(run_id: str = "complete-ui-run") -> BenchmarkRun:
    case = _completed_case()
    return BenchmarkRun(
        run_id=run_id,
        dataset_id="ui-dataset",
        dataset_name="UI Dataset",
        dataset_fingerprint="f" * 64,
        dataset_path="benchmarks/datasets/ui.json",
        model="test-model",
        status=BenchmarkRunStatus.COMPLETE,
        complete=True,
        metrics=compute_metrics(1, 0, 0, 2),
        scored_case_ids=[case.case_id],
        cases=[case],
        config={"requested_case_ids": [case.case_id]},
        reproducibility={"app_version": __version__, "python_version": "3.13"},
        errors=[],
        started_at="2026-01-01T09:00:00+00:00",
        completed_at="2026-01-01T09:00:01+00:00",
        duration_seconds=1.0,
        saved_path=f"results/{run_id}.json",
    )


def _incomplete_run(run_id: str = "partial-ui-run") -> BenchmarkRun:
    completed = _completed_case(case_id="case-ok")
    completed.matching = MatchingResult(
        matches=[
            MatchDecision(
                matched=True,
                ground_truth_index=0,
                predicted_id="F-01",
                predicted_file="mod.py",
                predicted_line=2,
                predicted_category="Error Handling",
                ground_truth_file="mod.py",
                ground_truth_line_start=2,
                ground_truth_line_end=2,
                ground_truth_category="Error Handling",
                reason="matched mod.py:2 to ground truth 0 (mod.py:2-2); line distance 0",
            )
        ],
        unmatched_predictions=[
            MatchDecision(
                matched=False,
                predicted_id="F-02",
                predicted_file="mod.py",
                predicted_line=4,
                predicted_category="General Suggestions",
                reason=(
                    "duplicate prediction at the same file/line/side/category; "
                    "ground truth 0: category mismatch: predicted 'General Suggestions', "
                    "expected 'Error Handling'"
                ),
            )
        ],
        unmatched_ground_truth=[
            MatchDecision(
                matched=False,
                ground_truth_index=1,
                ground_truth_file="second.py",
                ground_truth_line_start=5,
                ground_truth_line_end=5,
                ground_truth_category="Bugs",
                reason=(
                    "no prediction satisfied the matching rules for ground truth "
                    "second.py:5-5 (F-01: file mismatch: predicted 'mod.py', expected 'second.py')"
                ),
            )
        ],
        duplicate_predictions=1,
    )
    completed.metrics = compute_metrics(1, 1, 1, 2)

    incomplete = BenchmarkCaseResult(
        case_id="case-incomplete",
        name="Incomplete case",
        status=BenchmarkCaseStatus.INCOMPLETE,
        complete=False,
        model="test-model",
        metrics=compute_metrics(1, 0, 0, 3),
        matching=None,
        findings=[_finding_dict()],
        review_status="partial",
        review_summary="INCOMPLETE REVIEW - security-review failed.",
        ground_truth_file="mod.py",
        ground_truth_line_start=2,
        ground_truth_line_end=2,
        ground_truth_category="Error Handling",
        ground_truth_severity="high",
        ground_truth_explanation="Division by zero handling is missing.",
        limitations=["Review is incomplete: security-review failed."],
        started_at="2026-01-02T09:00:00+00:00",
        completed_at="2026-01-02T09:00:01+00:00",
        duration_seconds=1.0,
    )
    failed = BenchmarkCaseResult(
        case_id="case-failed",
        name="Failed case",
        status=BenchmarkCaseStatus.FAILED,
        complete=False,
        error_type="RuntimeError",
        error_message="simulated review failure",
        ground_truth_file="mod.py",
        ground_truth_line_start=2,
        ground_truth_line_end=2,
        ground_truth_category="Error Handling",
        ground_truth_severity="high",
        ground_truth_explanation="Division by zero handling is missing.",
        started_at="2026-01-02T09:00:01+00:00",
        duration_seconds=0.1,
    )
    skipped = BenchmarkCaseResult(
        case_id="case-skipped",
        name="Skipped case",
        status=BenchmarkCaseStatus.SKIPPED,
        complete=False,
        error_message="Case is disabled in the benchmark dataset.",
        ground_truth_file="mod.py",
        ground_truth_line_start=2,
        ground_truth_line_end=2,
        ground_truth_category="Error Handling",
        ground_truth_severity="high",
        ground_truth_explanation="Division by zero handling is missing.",
    )
    return BenchmarkRun(
        run_id=run_id,
        dataset_id="ui-dataset",
        dataset_name="UI Dataset",
        dataset_fingerprint="f" * 64,
        dataset_path="benchmarks/datasets/ui.json",
        model="test-model",
        status=BenchmarkRunStatus.INCOMPLETE,
        complete=False,
        metrics=compute_metrics(1, 1, 1, 2),
        scored_case_ids=[completed.case_id],
        cases=[completed, incomplete, failed, skipped],
        config={
            "requested_case_ids": [
                completed.case_id,
                incomplete.case_id,
                failed.case_id,
                skipped.case_id,
            ],
            "scored_case_ids": [completed.case_id],
        },
        reproducibility={
            "app_version": __version__,
            "python_version": "3.13",
            "dataset_fingerprint": "f" * 64,
        },
        errors=["Benchmark case case-failed failed: RuntimeError: simulated review failure"],
        limitations=[
            "CSV/JSON metrics are excluded for cases that did not complete.",
            "This benchmark is evaluated on synthetic historical bug fixtures.",
        ],
        started_at="2026-01-02T09:00:00+00:00",
        completed_at="2026-01-02T09:00:02+00:00",
        duration_seconds=2.0,
        saved_path=f"results/{run_id}.json",
    )


class BenchmarkPageTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.results_dir = Path(self._tmp.name) / "results"
        self.store = JsonBenchmarkResultStore(self.results_dir)

    def _new_app(
        self,
        *,
        dataset_path: Path | None = None,
        force_raise: bool = False,
    ) -> AppTest:
        script = _runtime_script(
            self.results_dir,
            dataset_path or DATASET_PATH,
            force_raise=force_raise,
        )
        app = AppTest.from_string(script, default_timeout=120)
        app.run()
        self.assertEqual(len(app.exception), 0)
        return app

    def test_dataset_overview_controls_and_empty_history(self) -> None:
        app = self._new_app()
        self.assertEqual(_texts(app.error), [])

        page = _markdown_text(app)
        self.assertIn("## 🧪 Historical Bug Benchmark", page)
        self.assertIn("### Dataset overview", page)
        self.assertIn("### Run benchmark", page)
        self.assertIn("### Benchmark history", page)
        self.assertIn("Local Historical Bug Benchmark", page)
        self.assertIn("local-history-benchmark", page)
        self.assertIn("schema v1", page)

        metrics = _metrics(app)
        self.assertEqual(metrics["Cases"], "3")
        self.assertEqual(metrics["Enabled"], "3")
        self.assertEqual(metrics["Dataset path"], "local_bug_benchmark.json")
        self.assertEqual(len(metrics["Fingerprint (short)"]), 12)

        self.assertEqual(len(app.dataframe), 1)
        cases_table = app.dataframe[0].value
        self.assertEqual(
            list(cases_table["Case ID"]),
            ["division-by-zero", "unsafe-shell-command", "off-by-one-indexing"],
        )
        self.assertEqual(
            list(cases_table["File"]),
            ["calculator.py", "shell_runner.py", "pagination.py"],
        )
        self.assertEqual(list(cases_table["Category"]), ["Error Handling", "Security", "Bugs"])
        self.assertTrue(all(value == "yes" for value in cases_table["Enabled"]))

        captions = "\n".join(_texts(app.caption))
        self.assertIn("Fixing-commit metadata", captions)
        self.assertIn("never included in review prompts", captions)

        multiselect = app.multiselect(key="benchmark_selected_cases")
        self.assertEqual(
            list(multiselect.options),
            [
                "division-by-zero - Division by zero error handling",
                "unsafe-shell-command - Unsafe shell-command construction",
                "off-by-one-indexing - Off-by-one indexing in pagination",
            ],
        )
        self.assertEqual(
            list(multiselect.value),
            ["division-by-zero", "unsafe-shell-command", "off-by-one-indexing"],
        )
        self.assertEqual(app.text_input(key="benchmark_model").value, "test-model")
        self.assertEqual(app.button(key="benchmark_run_button").label, "Run selected benchmark cases")
        self.assertTrue(any("No benchmark runs have been saved yet" in item for item in _texts(app.info)))

    def test_selected_case_run_shows_metrics_chart_details_and_download(self) -> None:
        app = self._new_app()
        app.multiselect(key="benchmark_selected_cases").set_value(["division-by-zero"]).run()
        app.text_input(key="benchmark_model").set_value("scripted-model").run()
        app.button(key="benchmark_run_button").click().run()

        self.assertEqual(len(app.exception), 0)
        self.assertEqual(_texts(app.error), [])
        calls = app.session_state["benchmark_ui_calls"]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["case_ids"], ["division-by-zero"])
        self.assertEqual(calls[0]["model"], "scripted-model")
        self.assertEqual(calls[0]["dataset_id"], "local-history-benchmark")
        self.assertEqual(calls[0]["results_dir"], str(self.results_dir))

        success = _texts(app.success)
        self.assertIn("Benchmark run complete: 1/1 case(s) completed.", success)

        metrics = _metrics(app)
        self.assertEqual(metrics["TP"], "1")
        self.assertEqual(metrics["FP"], "0")
        self.assertEqual(metrics["FN"], "0")
        self.assertEqual(metrics["TN"], "1")
        self.assertEqual(metrics["Precision"], "1.000")
        self.assertEqual(metrics["Recall"], "1.000")
        self.assertEqual(metrics["F1"], "1.000")
        self.assertEqual(metrics["FPR"], "0.000")

        page = _markdown_text(app)
        self.assertIn("### Selected benchmark run", page)
        self.assertIn("**Run ID:** `bench-", page)
        self.assertIn("#### Metric chart", page)
        self.assertIn("rg-bench-chart", page)
        self.assertIn("rg-bench-bar-fill", page)
        self.assertIn("width:100.0%", page)
        self.assertIn(r"matched calculator\.py:2 to ground truth 0", page)
        self.assertIn(r"Missing division\-by\-zero error handling in divide", page)
        self.assertIn("#### False-positive and false-negative summary", page)
        self.assertIn("No false-positive predictions in scored cases.", success)
        self.assertIn("No false-negative ground truths in scored cases.", success)
        self.assertIn("**Accepted findings (1)**", page)
        self.assertIn("Ground-truth explanation:", "\n".join(_texts(app.caption)))
        self.assertIn("Fixing commit (never sent to review):", "\n".join(_texts(app.caption)))

        expander_labels = [expander.label for expander in app.expander]
        self.assertIn("Metric definitions, zero-denominator rules and limitations", expander_labels)
        self.assertIn("Reproducibility metadata", expander_labels)
        self.assertIn(
            "division-by-zero - Division by zero error handling [completed]",
            expander_labels,
        )

        run_frame = next(
            frame.value
            for frame in app.dataframe
            if "Case ID" in frame.value.columns and "Status" in frame.value.columns
        )
        self.assertEqual(list(run_frame["Case ID"]), ["division-by-zero"])
        self.assertEqual(list(run_frame["Status"]), ["completed"])
        self.assertEqual(list(run_frame["Complete"]), ["yes"])

        history_frame = next(
            frame.value
            for frame in app.dataframe
            if "Run ID" in frame.value.columns
        )
        self.assertEqual(len(history_frame), 1)
        self.assertEqual(history_frame.iloc[0]["Status"], "complete")
        self.assertEqual(history_frame.iloc[0]["Complete"], "yes")
        self.assertEqual(history_frame.iloc[0]["TP"], 1)

        downloads = list(app.download_button)
        self.assertEqual(len(downloads), 1)
        self.assertIn("Download benchmark run (JSON)", str(getattr(downloads[0], "label", "")))

        saved = self.store.list_runs()
        self.assertEqual(len(saved), 1)
        self.assertTrue(saved[0].complete)
        self.assertEqual(saved[0].cases[0].case_id, "division-by-zero")
        self.assertEqual(saved[0].cases[0].metrics.tp, 1)

    def test_validation_errors_and_runner_failure_are_shown(self) -> None:
        app = self._new_app()

        app.multiselect(key="benchmark_selected_cases").set_value([]).run()
        app.button(key="benchmark_run_button").click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(
            _texts(app.error),
            ["Select at least one benchmark case to run."],
        )

        app.multiselect(key="benchmark_selected_cases").set_value(["division-by-zero"]).run()
        app.text_input(key="benchmark_model").set_value("   ").run()
        app.button(key="benchmark_run_button").click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(
            _texts(app.error),
            ["Please enter an Ollama model name, for example llama3.2:1b."],
        )

        failing_app = self._new_app(force_raise=True)
        failing_app.multiselect(key="benchmark_selected_cases").set_value(
            ["division-by-zero"]
        ).run()
        failing_app.button(key="benchmark_run_button").click().run()
        self.assertEqual(len(failing_app.exception), 0)
        errors = _texts(failing_app.error)
        self.assertEqual(len(errors), 1)
        self.assertIn("The benchmark could not run", errors[0])
        self.assertIn("simulated benchmark runner failure", errors[0])
        self.assertEqual(failing_app.session_state["benchmark_ui_calls"][0]["case_ids"], ["division-by-zero"])
        self.assertTrue(
            any("No benchmark runs have been saved yet" in item for item in _texts(failing_app.info))
        )

    def test_invalid_dataset_path_shows_error_and_keeps_history_section(self) -> None:
        missing = Path(self._tmp.name) / "missing-dataset.json"
        app = self._new_app(dataset_path=missing)
        self.assertEqual(len(app.exception), 0)
        errors = _texts(app.error)
        self.assertEqual(len(errors), 1)
        self.assertIn("Benchmark dataset could not be loaded", errors[0])
        self.assertIn("not found", errors[0])
        self.assertNotIn("Dataset overview", _markdown_text(app))
        self.assertIn("### Benchmark history", _markdown_text(app))
        self.assertTrue(any("No benchmark runs have been saved yet" in item for item in _texts(app.info)))

        malformed = Path(self._tmp.name) / "malformed.json"
        malformed.write_text("{not valid json", encoding="utf-8")
        bad_app = self._new_app(dataset_path=malformed)
        self.assertEqual(len(bad_app.exception), 0)
        self.assertIn("Benchmark dataset could not be loaded", _texts(bad_app.error)[0])

    def test_incomplete_run_history_selection_fp_fn_summaries_and_complete_banner(self) -> None:
        self.store.save(_complete_run())
        self.store.save(_incomplete_run())

        app = self._new_app()
        self.assertEqual(len(app.exception), 0)

        selector = app.selectbox(key="benchmark_inspect_run_id")
        self.assertEqual(
            selector.options,
            [
                "partial-ui-run | incomplete | 1/4 completed | test-model",
                "complete-ui-run | complete | 1/1 completed | test-model",
            ],
        )
        self.assertEqual(selector.value, "partial-ui-run")

        errors = "\n".join(_texts(app.error))
        self.assertIn("INCOMPLETE BENCHMARK RUN: 1/4 case(s) completed", errors)
        self.assertIn("1 incomplete, 1 failed, 1 skipped", errors)
        self.assertIn("Do not treat these metrics as a complete benchmark result", errors)
        self.assertIn("Case failed: RuntimeError: simulated review failure", errors)
        warnings = "\n".join(_texts(app.warning))
        self.assertIn("returned an incomplete review and is excluded from aggregate metrics", warnings)
        infos = "\n".join(_texts(app.info))
        self.assertIn("Case skipped: Case is disabled in the benchmark dataset", infos)
        self.assertNotIn("Benchmark run complete", _texts(app.success))

        metrics = _metrics(app)
        self.assertEqual(metrics["TP"], "1")
        self.assertEqual(metrics["FP"], "1")
        self.assertEqual(metrics["FN"], "1")
        self.assertEqual(metrics["TN"], "2")
        self.assertEqual(metrics["Precision"], "0.500")
        self.assertEqual(metrics["Recall"], "0.500")
        self.assertEqual(metrics["F1"], "0.500")
        self.assertEqual(metrics["FPR"], "0.333")

        expander_labels = [expander.label for expander in app.expander]
        self.assertIn("Run errors (1)", expander_labels)
        self.assertIn("Metric definitions, zero-denominator rules and limitations", expander_labels)
        self.assertIn("Reproducibility metadata", expander_labels)
        self.assertIn("case-ok - Completed case [completed]", expander_labels)
        self.assertIn("case-incomplete - Incomplete case [incomplete]", expander_labels)
        self.assertIn("case-failed - Failed case [failed]", expander_labels)
        self.assertIn("case-skipped - Skipped case [skipped]", expander_labels)

        frames = [frame.value for frame in app.dataframe]
        history = next(frame for frame in frames if "Run ID" in frame.columns)
        self.assertEqual(list(history["Run ID"]), ["partial-ui-run", "complete-ui-run"])
        self.assertEqual(list(history["Status"]), ["incomplete", "complete"])
        self.assertEqual(list(history["Complete"]), ["no", "yes"])
        self.assertEqual(history.iloc[0]["Completed"], "1/4")
        self.assertEqual(history.iloc[0]["Incomplete"], 1)
        self.assertEqual(history.iloc[0]["Failed"], 1)
        self.assertEqual(history.iloc[0]["Skipped"], 1)

        case_results = next(
            frame
            for frame in frames
            if "Case ID" in frame.columns and "Status" in frame.columns
        )
        self.assertEqual(
            list(case_results["Case ID"]),
            ["case-ok", "case-incomplete", "case-failed", "case-skipped"],
        )
        self.assertEqual(
            list(case_results["Status"]),
            ["completed", "incomplete", "failed", "skipped"],
        )
        self.assertEqual(list(case_results["Complete"]), ["yes", "no", "no", "no"])

        fp_summary = next(frame for frame in frames if "Predicted ID" in frame.columns)
        self.assertEqual(len(fp_summary), 1)
        self.assertEqual(fp_summary.iloc[0]["Case"], "case-ok")
        self.assertEqual(fp_summary.iloc[0]["Predicted ID"], "F-02")
        self.assertEqual(fp_summary.iloc[0]["Location"], "mod.py:4")
        self.assertIn("duplicate prediction", fp_summary.iloc[0]["Explanation"])

        fn_summary = next(frame for frame in frames if "Ground truth location" in frame.columns)
        self.assertEqual(len(fn_summary), 1)
        self.assertEqual(fn_summary.iloc[0]["Case"], "case-ok")
        self.assertEqual(fn_summary.iloc[0]["Ground truth location"], "second.py:5-5")
        self.assertEqual(fn_summary.iloc[0]["Category"], "Bugs")
        self.assertIn("no prediction satisfied the matching rules", fn_summary.iloc[0]["Explanation"])

        self.assertEqual(len(list(app.download_button)), 1)
        page = _markdown_text(app)
        self.assertIn("INCOMPLETE REVIEW", page)
        self.assertIn("partial-ui-run", page)

        # Selecting the older complete run from history replaces the details.
        app.selectbox(key="benchmark_inspect_run_id").set_value("complete-ui-run").run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(_texts(app.error), [])
        success = "\n".join(_texts(app.success))
        self.assertIn("Benchmark run complete: 1/1 case(s) completed.", success)
        self.assertIn("No false-positive predictions in scored cases.", success)
        self.assertIn("No false-negative ground truths in scored cases.", success)
        page = _markdown_text(app)
        self.assertIn("complete-ui-run", page)
        self.assertNotIn("INCOMPLETE BENCHMARK RUN", page)
        self.assertEqual(_metrics(app)["TP"], "1")
        self.assertEqual(_metrics(app)["FP"], "0")
        self.assertEqual(_metrics(app)["FN"], "0")
        self.assertEqual(_metrics(app)["TN"], "2")


if __name__ == "__main__":
    unittest.main()
