"""Phase 7 integration tests: mocked review/benchmark -> SQLite -> reports/exports."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from reviewguard.agents.graph import run_review
from reviewguard.agents.schemas import ReviewStatus
from reviewguard.benchmarking import (
    BenchmarkRunStatus,
    JsonBenchmarkResultStore,
    load_dataset,
    run_benchmark,
)
from reviewguard.config import PROJECT_ROOT
from reviewguard.reporting import (
    FILE_EXTENSIONS,
    MIME_TYPES,
    parse_json_report,
    report_formats,
    render_html,
    render_json,
    render_markdown,
)
from reviewguard.storage import (
    BenchmarkRepository,
    Database,
    ReviewRepository,
    get_dashboard_stats,
)
from tests.agent_test_helpers import make_comparison
from tests.test_agent_pipeline import default_reader, pipeline_llm
from tests.test_benchmarking import perfect_benchmark_llm
from tests.test_storage import make_settings

DATASET_PATH = PROJECT_ROOT / "benchmarks" / "datasets" / "local_bug_benchmark.json"


class ReviewToReportIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.settings = make_settings(self.tmp, database_path=self.tmp / "phase7-review.db")

    def test_mocked_review_persists_retrieves_and_exports_reloadable_reports(self) -> None:
        comparison = make_comparison()
        review = run_review(
            comparison,
            settings=self.settings,
            llm=pipeline_llm(),
            source=default_reader(),
            model="fake-model",
        )
        self.assertTrue(review.complete)
        self.assertEqual(review.review_status, ReviewStatus.COMPLETE)
        self.assertTrue(review.persistence_id)
        self.assertEqual(review.persistence_error, "")

        # Retry with the same inputs is idempotent and never duplicates rows.
        retry = run_review(
            comparison,
            settings=self.settings,
            llm=pipeline_llm(),
            source=default_reader(),
            model="fake-model",
        )
        self.assertEqual(retry.persistence_id, review.persistence_id)

        database = Database(self.settings.database_path)
        try:
            repository = ReviewRepository(database)
            items, total = repository.list_reviews()
            self.assertEqual(total, 1)
            self.assertEqual(items[0].review_id, review.persistence_id)
            self.assertEqual(items[0].status, ReviewStatus.COMPLETE)
            self.assertEqual(items[0].finding_count, len(review.findings))

            record = repository.get(review.persistence_id)
            self.assertIsNotNone(record)
            assert record is not None
            self.assertEqual(record.summary, review.summary)
            self.assertEqual([finding.id for finding in record.findings], [f.id for f in review.findings])
            self.assertEqual(len(record.agent_runs), len(review.agent_runs))
            self.assertEqual(len(record.chunks), len(review.chunks))
            self.assertAlmostEqual(record.duration_seconds, review.duration_seconds, places=2)

            # Dashboard totals come from the same persisted rows.
            stats = get_dashboard_stats(database)
            self.assertEqual(stats.total_reviews, 1)
            self.assertEqual(stats.completed_reviews, 1)
            self.assertEqual(stats.accepted_findings, len(review.findings))
            self.assertTrue(stats.has_any_data)

            # Build, write and reload JSON/Markdown/HTML reports from disk.
            formats = report_formats(record)
            self.assertEqual(set(formats), {"json", "markdown", "html"})
            reloaded: dict[str, str] = {}
            for fmt, payload in formats.items():
                path = self.tmp / f"report-{record.review_id}{FILE_EXTENSIONS[fmt]}"
                path.write_text(payload, encoding="utf-8")
                reloaded[fmt] = path.read_text(encoding="utf-8")
                self.assertEqual(reloaded[fmt], payload)
                self.assertNotIn("raw_diff", payload)
                self.assertNotIn("diff --git", payload)
                self.assertNotIn("ghp_", payload)
                self.assertNotIn("github_token", payload)

            parsed = parse_json_report(reloaded["json"])
            self.assertEqual(parsed.report_type, "review")
            self.assertEqual(parsed.metadata["review_id"], record.review_id)
            self.assertEqual(parsed.status, "complete")
            self.assertEqual(len(parsed.findings), len(record.findings))
            self.assertEqual(parsed.findings[0]["title"], record.findings[0].title)
            self.assertEqual(len(parsed.quality_decisions), len(record.quality_decisions))
            self.assertIsNotNone(parsed.understanding)

            # Re-rendering the parsed JSON gives identical JSON and equivalent text.
            self.assertEqual(render_json(parsed), reloaded["json"])
            self.assertEqual(render_markdown(parsed), reloaded["markdown"])
            html_text = reloaded["html"]
            self.assertTrue(html_text.startswith("<!DOCTYPE html>"))
            self.assertIn(record.review_id, html_text)
            self.assertIn("Findings by severity", html_text)
            self.assertNotIn("<script", html_text.lower())
            self.assertNotIn("http://", html_text.lower())
            self.assertNotIn("https://", html_text.lower())
            self.assertEqual(render_html(parsed), reloaded["html"])

            self.assertEqual(MIME_TYPES["html"], "text/html")
            self.assertEqual(FILE_EXTENSIONS["json"], ".json")
        finally:
            database.close()


class BenchmarkPersistenceIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.settings = make_settings(
            self.tmp,
            database_path=self.tmp / "phase7-benchmark.db",
            benchmark_results_dir=self.tmp / "benchmark-results",
        )
        self.loaded = load_dataset(DATASET_PATH)
        self.store = JsonBenchmarkResultStore(self.settings.benchmark_results_dir)

    def test_mocked_benchmark_persists_to_json_and_sqlite_history_export_round_trip(self) -> None:
        first = run_benchmark(
            self.loaded,
            case_id="division-by-zero",
            settings=self.settings,
            model="test-model",
            llm_factory=perfect_benchmark_llm,
            run_id="integration-bench-1",
        )
        self.assertTrue(first.complete)
        self.assertEqual(first.status, BenchmarkRunStatus.COMPLETE)
        self.assertTrue(first.saved_path)
        self.assertTrue((self.tmp / "benchmark-results" / "integration-bench-1.json").is_file())
        self.assertTrue(first.database_saved)
        self.assertEqual(first.database_error, "")

        second = run_benchmark(
            self.loaded,
            case_id="unsafe-shell-command",
            settings=self.settings,
            model="test-model",
            llm_factory=perfect_benchmark_llm,
            run_id="integration-bench-2",
        )
        self.assertTrue(second.database_saved)
        self.assertEqual(second.database_error, "")

        database = Database(self.settings.database_path)
        try:
            repository = BenchmarkRepository(database)
            runs = repository.list_runs()
            self.assertEqual([run.run_id for run in runs], ["integration-bench-2", "integration-bench-1"])
            stored_first = repository.get("integration-bench-1")
            self.assertIsNotNone(stored_first)
            assert stored_first is not None
            self.assertEqual(stored_first.status, BenchmarkRunStatus.COMPLETE)
            self.assertTrue(stored_first.complete)
            self.assertEqual(stored_first.metrics.tp, 1)
            self.assertEqual(len(stored_first.cases), 1)
            self.assertEqual(stored_first.cases[0].case_id, "division-by-zero")
            self.assertEqual(stored_first.cases[0].ground_truth_file, "calculator.py")

            previous = repository.previous_run(stored_first)
            self.assertIsNone(previous)
            stored_second = repository.get("integration-bench-2")
            assert stored_second is not None
            previous_for_second = repository.previous_run(stored_second)
            self.assertIsNotNone(previous_for_second)
            assert previous_for_second is not None
            self.assertEqual(previous_for_second.run_id, "integration-bench-1")

            history = repository.metric_history(dataset_id=self.loaded.dataset.dataset_id, model="test-model")
            self.assertEqual([run.run_id for run in history], ["integration-bench-2", "integration-bench-1"])

            stats = get_dashboard_stats(database)
            self.assertEqual(stats.total_benchmarks, 2)
            self.assertEqual(stats.completed_benchmarks, 2)
            self.assertEqual(stats.latest_benchmark.run_id, "integration-bench-2")

            # Reports and exports are built from the persisted record and round-trip.
            formats = report_formats(stored_second)
            parsed = parse_json_report(formats["json"])
            self.assertEqual(parsed.report_type, "benchmark")
            self.assertEqual(parsed.metadata["run_id"], "integration-bench-2")
            self.assertEqual(parsed.status, "complete")
            self.assertTrue(parsed.complete)
            self.assertEqual(parsed.metrics["tp"], 1)
            self.assertEqual(len(parsed.benchmark["cases"]), 1)
            self.assertEqual(render_json(parsed), formats["json"])
            self.assertEqual(render_markdown(parsed), formats["markdown"])
            self.assertEqual(render_html(parsed), formats["html"])
            self.assertIn("Benchmark metrics", formats["markdown"])
            self.assertIn("Benchmark Report", formats["html"])

            # JSON store and SQLite agree on run identity/metrics.
            store_run = self.store.load("integration-bench-2")
            self.assertEqual(store_run.metrics.model_dump(mode="json"), stored_second.metrics.model_dump(mode="json"))
            store_export = json.loads(self.store.export_text(stored_second))
            self.assertEqual(store_export["run_id"], "integration-bench-2")
            self.assertEqual(store_export["metrics"]["tp"], 1)
            json_report = json.loads(formats["json"])
            self.assertEqual(json_report["metadata"]["run_id"], store_export["run_id"])
        finally:
            database.close()

    def test_incomplete_benchmark_run_is_persisted_as_incomplete(self) -> None:
        from reviewguard.benchmarking.runner import BenchmarkReviewInput

        def failing_llm(review_input: BenchmarkReviewInput):
            raise RuntimeError("simulated model failure")

        run = run_benchmark(
            self.loaded,
            case_id="division-by-zero",
            settings=self.settings,
            model="test-model",
            llm_factory=failing_llm,
            run_id="integration-bench-failed",
        )
        self.assertFalse(run.complete)
        self.assertEqual(run.status, BenchmarkRunStatus.FAILED)
        self.assertTrue(run.saved_path)
        self.assertTrue(run.database_saved)
        self.assertEqual(run.database_error, "")

        database = Database(self.settings.database_path)
        try:
            stored = BenchmarkRepository(database).get("integration-bench-failed")
            assert stored is not None
            self.assertEqual(stored.status, BenchmarkRunStatus.FAILED)
            self.assertFalse(stored.complete)
            self.assertTrue(stored.errors)
            stats = get_dashboard_stats(database)
            self.assertEqual(stats.failed_benchmarks, 1)
            formats = report_formats(stored)
            parsed = parse_json_report(formats["json"])
            self.assertEqual(parsed.status, "failed")
            self.assertFalse(parsed.complete)
            self.assertIn("FAILED", formats["markdown"])
            self.assertIn('class="badge badge-failed"', formats["html"])
        finally:
            database.close()


if __name__ == "__main__":
    unittest.main()
