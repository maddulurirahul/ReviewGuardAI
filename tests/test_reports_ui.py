"""Phase 7 UI tests for the Reports page (AppTest, temporary SQLite only)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from reviewguard.agents.schemas import ReviewStatus
from reviewguard.benchmarking import BenchmarkRunStatus, compute_metrics
from tests.phase7_ui_helpers import (
    UI_SECRET_TOKEN,
    seed_benchmark,
    seed_review,
    settings_script_expr,
)


def _texts(items) -> list[str]:
    return [str(getattr(item, "value", "")) for item in items]


class ReportsPageTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def _new_app(
        self,
        *,
        name: str = "phase7-ui.db",
        include_token: bool = False,
        broken_db: Path | None = None,
    ) -> AppTest:
        script = settings_script_expr(self.tmp, name=name, include_token=include_token)
        if broken_db is not None:
            script += (
                "from dataclasses import replace\n"
                f"settings = replace(settings, database_path=Path({str(broken_db)!r}))\n"
            )
        script += (
            "from reviewguard.ui.reports import render_reports_page\n"
            "render_reports_page(settings)\n"
        )
        app = AppTest.from_string(script, default_timeout=120)
        app.run()
        self.assertEqual(len(app.exception), 0, [str(exc.value) for exc in app.exception])
        return app

    def _assert_no_secret(self, app: AppTest) -> None:
        values: list[str] = []
        for collection in (
            app.markdown,
            app.caption,
            app.code,
            app.success,
            app.warning,
            app.error,
            app.info,
        ):
            values.extend(_texts(collection))
        for frame in app.dataframe:
            values.append(frame.value.to_string())
        self.assertNotIn(UI_SECRET_TOKEN, "\n".join(values))

    def test_empty_reports_page_shows_info_for_reviews_and_benchmarks(self) -> None:
        app = self._new_app()
        self.assertEqual(_texts(app.error), [])
        self.assertIn(
            "No persisted reviews are available for reporting",
            "\n".join(_texts(app.info)),
        )
        self.assertEqual(len(app.download_button), 0)

        app.selectbox(key="report_type").set_value("benchmark").run()
        self.assertEqual(len(app.exception), 0)
        self.assertIn(
            "No persisted benchmark runs are available for reporting",
            "\n".join(_texts(app.info)),
        )
        self.assertEqual(len(app.download_button), 0)
        self.assertEqual(len(app.code), 0)

    def test_database_unavailable_shows_friendly_error(self) -> None:
        broken = self.tmp / "reports-db-is-a-directory"
        broken.mkdir()
        app = self._new_app(broken_db=broken)
        errors = "\n".join(_texts(app.error))
        self.assertIn("Persisted reviews could not be loaded for reports", errors)
        self.assertEqual(len(app.download_button), 0)

    def test_review_reports_preview_downloads_and_status_distinction(self) -> None:
        complete_id = seed_review(
            self.tmp,
            repo_name="alpha-repo",
            summary="Complete review summary",
            started_at="2026-01-01T09:00:00+00:00",
        )
        failed_id = seed_review(
            self.tmp,
            repo_name="beta-repo",
            status=ReviewStatus.FAILED,
            complete=False,
            findings=[],
            summary="Failed review summary",
            started_at="2026-01-02T09:00:00+00:00",
        )
        partial_id = seed_review(
            self.tmp,
            repo_name="gamma-repo",
            status=ReviewStatus.PARTIAL,
            complete=False,
            findings=[],
            summary="Partial review summary",
            started_at="2026-01-03T09:00:00+00:00",
        )
        app = self._new_app(include_token=True)
        self.assertEqual(_texts(app.error), [])
        self._assert_no_secret(app)

        # Default selection is the newest review (partial): clearly incomplete.
        self.assertEqual(app.selectbox(key="report_review_id").value, partial_id)
        warnings = "\n".join(_texts(app.warning))
        self.assertIn("this review is incomplete", warnings)
        self.assertIn("Do not treat it as a complete review", warnings)

        # Failed review is clearly failed and not complete.
        app.selectbox(key="report_review_id").set_value(failed_id).run()
        errors = "\n".join(_texts(app.error))
        self.assertIn("this review failed and is not complete", errors)
        self.assertEqual(_texts(app.success), [])
        self.assertEqual(_texts(app.warning), [])

        # Complete review is clearly complete and marks a report success.
        app.selectbox(key="report_review_id").set_value(complete_id).run()
        success = "\n".join(_texts(app.success))
        self.assertIn("this report describes a complete review", success)
        self.assertEqual(_texts(app.error), [])
        markdown = "\n".join(_texts(app.markdown))
        self.assertIn("# Review Report -", markdown)
        self.assertIn("Executive summary", markdown)
        self.assertIn("Regulated finding", markdown)
        self.assertEqual(
            sorted(button.key for button in app.download_button),
            [
                "report_review_download_html",
                "report_review_download_json",
                "report_review_download_markdown",
            ],
        )

        # JSON preview matches the persisted review and never includes secrets.
        app.selectbox(key="report_review_preview_format").set_value("json").run()
        self.assertEqual(len(app.code), 1)
        payload = json.loads(app.code[0].value)
        self.assertEqual(payload["report_type"], "review")
        self.assertEqual(payload["metadata"]["review_id"], complete_id)
        self.assertEqual(payload["status"], "complete")
        self.assertTrue(payload["complete"])
        self.assertEqual(len(payload["findings"]), 1)
        self.assertEqual(payload["findings"][0]["title"], "Regulated finding")
        self.assertNotIn("raw_diff", app.code[0].value)
        self._assert_no_secret(app)

        # HTML preview is self-contained, escaped and offline.
        app.selectbox(key="report_review_preview_format").set_value("html").run()
        html_text = app.code[0].value
        self.assertTrue(html_text.startswith("<!DOCTYPE html>"))
        self.assertIn("<style>", html_text)
        self.assertIn("@media print", html_text)
        self.assertNotIn("<script", html_text.lower())
        self.assertNotIn("http://", html_text.lower())
        self.assertNotIn("https://", html_text.lower())
        self.assertIn(complete_id, html_text)
        self.assertIn('class="badge badge-complete"', html_text)
        self._assert_no_secret(app)

    def test_benchmark_reports_preview_downloads_and_incomplete_status(self) -> None:
        seed_benchmark(
            self.tmp,
            run_id="ui-bench-complete",
            started_at="2026-01-01T09:00:00+00:00",
            complete=True,
            metrics=compute_metrics(1, 0, 0, 1),
        )
        seed_benchmark(
            self.tmp,
            run_id="ui-bench-incomplete",
            started_at="2026-01-02T09:00:00+00:00",
            complete=False,
            status=BenchmarkRunStatus.INCOMPLETE,
            error_message="Simulated incomplete benchmark run",
        )
        seed_benchmark(
            self.tmp,
            run_id="ui-bench-failed",
            started_at="2026-01-03T09:00:00+00:00",
            complete=False,
            error_message="Simulated benchmark failure",
        )
        app = self._new_app(include_token=True)
        app.selectbox(key="report_type").set_value("benchmark").run()
        self._assert_no_secret(app)

        # Newest persisted benchmark run failed: clearly failed, not complete.
        self.assertEqual(app.selectbox(key="report_benchmark_id").value, "ui-bench-failed")
        self.assertIn(
            "this benchmark failed and is not complete",
            "\n".join(_texts(app.error)),
        )
        self.assertEqual(_texts(app.success), [])

        # An incomplete benchmark run shows a warning, never success.
        app.selectbox(key="report_benchmark_id").set_value("ui-bench-incomplete").run()
        warnings = "\n".join(_texts(app.warning))
        self.assertIn("this benchmark run is incomplete", warnings)
        self.assertIn("metrics cover completed cases only", warnings)
        self.assertEqual(_texts(app.success), [])
        self.assertEqual(_texts(app.error), [])

        # Select the complete run and verify Markdown preview + downloads.
        app.selectbox(key="report_benchmark_id").set_value("ui-bench-complete").run()
        success = "\n".join(_texts(app.success))
        self.assertIn("this report describes a complete benchmark run", success)
        markdown = "\n".join(_texts(app.markdown))
        self.assertIn("# Benchmark Report -", markdown)
        self.assertIn("Benchmark metrics", markdown)
        self.assertIn("ui-bench-complete", markdown)
        self.assertEqual(
            sorted(button.key for button in app.download_button),
            [
                "report_benchmark_download_html",
                "report_benchmark_download_json",
                "report_benchmark_download_markdown",
            ],
        )

        # JSON preview reflects the persisted benchmark record.
        app.selectbox(key="report_benchmark_preview_format").set_value("json").run()
        payload = json.loads(app.code[0].value)
        self.assertEqual(payload["report_type"], "benchmark")
        self.assertEqual(payload["metadata"]["run_id"], "ui-bench-complete")
        self.assertEqual(payload["status"], "complete")
        self.assertTrue(payload["complete"])
        self.assertEqual(payload["metrics"]["tp"], 1)
        self.assertIn("cases", payload["benchmark"])
        self.assertIn("false_positives", payload)
        self.assertIn("false_negatives", payload)
        self._assert_no_secret(app)

        # HTML preview is self-contained and offline.
        app.selectbox(key="report_benchmark_preview_format").set_value("html").run()
        html_text = app.code[0].value
        self.assertTrue(html_text.startswith("<!DOCTYPE html>"))
        self.assertIn("@media print", html_text)
        self.assertNotIn("<script", html_text.lower())
        self.assertNotIn("http://", html_text.lower())
        self.assertNotIn("https://", html_text.lower())
        self.assertIn("ui-bench-complete", html_text)
        self.assertIn('class="badge badge-complete"', html_text)
        self._assert_no_secret(app)


if __name__ == "__main__":
    unittest.main()
