"""Phase 7 UI tests for the SQLite-backed Dashboard page (AppTest, no live model)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from reviewguard.agents.schemas import ReviewStatus
from reviewguard.benchmarking import BenchmarkMetrics, compute_metrics
from tests.phase7_ui_helpers import seed_benchmark, seed_review, settings_script_expr


def _texts(items) -> list[str]:
    return [str(getattr(item, "value", "")) for item in items]


def _metrics(app: AppTest) -> dict[str, str]:
    return {metric.label: metric.value for metric in app.metric}


class DashboardPageTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def _new_app(self, *, db_name: str = "phase7-ui.db") -> AppTest:
        script = (
            settings_script_expr(self.tmp, name=db_name)
            + "from reviewguard.ui.dashboard import render_dashboard_page\n"
            + "render_dashboard_page(settings)\n"
        )
        app = AppTest.from_string(script, default_timeout=120)
        app.run()
        self.assertEqual(len(app.exception), 0, [str(exc.value) for exc in app.exception])
        return app

    def test_empty_database_shows_empty_state_and_no_invented_metrics(self) -> None:
        app = self._new_app()
        self.assertEqual(_texts(app.error), [])
        self.assertEqual(len(app.metric), 0)
        self.assertEqual(len(app.dataframe), 0)
        info = "\n".join(_texts(app.info))
        self.assertIn("No reviews or benchmark runs have been persisted yet", info)
        self.assertIn("saved to SQLite automatically", info)
        page = "\n".join(_texts(app.markdown))
        captions = "\n".join(_texts(app.caption))
        self.assertIn("Dashboard", page)
        self.assertIn("nothing on this page is estimated or invented", captions)
        self.assertNotIn("Total reviews", page)

    def test_dashboard_shows_actual_sqlite_totals_and_recent_activity(self) -> None:
        seed_review(
            self.tmp,
            summary="Searchable summary alpha-token",
            repo_name="alpha-repo",
            started_at="2026-12-19T09:00:00+00:00",
        )
        seed_review(
            self.tmp,
            summary="Failed review summary",
            repo_name="beta-repo",
            status=ReviewStatus.FAILED,
            complete=False,
            findings=[],
            started_at="2026-12-19T10:00:00+00:00",
        )
        seed_benchmark(
            self.tmp,
            run_id="ui-bench-ok",
            started_at="2026-12-19T11:00:00+00:00",
            metrics=compute_metrics(1, 0, 0, 1),
        )

        app = self._new_app()
        self.assertEqual(_texts(app.error), [])
        metrics = _metrics(app)
        self.assertEqual(metrics["Total reviews"], "2")
        self.assertEqual(metrics["Complete"], "1")
        self.assertEqual(metrics["Partial"], "0")
        self.assertEqual(metrics["Failed"], "1")
        self.assertEqual(metrics["Accepted findings"], "1")
        self.assertEqual(metrics["Rejected findings"], "4")
        self.assertEqual(metrics["Quality decisions"], "2")
        self.assertEqual(metrics["Severity groups"], "5")
        self.assertEqual(metrics["Critical"], "0")
        self.assertEqual(metrics["High"], "1")
        self.assertEqual(metrics["Medium"], "0")
        self.assertEqual(metrics["Low"], "0")
        self.assertEqual(metrics["Info"], "0")
        self.assertEqual(metrics["Total benchmark runs"], "1")
        self.assertEqual(metrics["Complete benchmark runs"], "1")
        self.assertEqual(metrics["Incomplete benchmark runs"], "0")
        self.assertEqual(metrics["Failed benchmark runs"], "0")
        self.assertEqual(metrics["Latest precision"], "1.000")
        self.assertEqual(metrics["Latest recall"], "1.000")
        self.assertEqual(metrics["Latest F1"], "1.000")
        self.assertEqual(metrics["Latest FPR"], "0.000")

        page = "\n".join(_texts(app.markdown))
        for heading in (
            "### Reviews",
            "### Findings and quality",
            "### Benchmarks",
            "### Latest benchmark run",
            "### Recent reviews",
            "### Recent benchmarks",
        ):
            self.assertIn(heading, page)
        success = "\n".join(_texts(app.success))
        self.assertIn("Latest benchmark run `ui-bench-ok` is COMPLETE (1/1 cases)", success)

        reviews_frame = next(
            frame.value for frame in app.dataframe if "Review ID" in frame.value.columns
        )
        self.assertEqual(len(reviews_frame), 2)
        self.assertEqual(set(reviews_frame["Status"]), {"COMPLETE", "FAILED"})
        self.assertEqual(set(reviews_frame["Repository"]), {"alpha-repo", "beta-repo"})
        benchmarks_frame = next(
            frame.value for frame in app.dataframe if "Persisted run" in frame.value.columns
        )
        self.assertEqual(list(benchmarks_frame["Persisted run"]), ["ui-bench-ok"])
        self.assertEqual(float(benchmarks_frame.iloc[0]["F1"]), 1.0)

    def test_failed_latest_benchmark_is_clearly_not_complete(self) -> None:
        seed_benchmark(
            self.tmp,
            run_id="ui-bench-fail",
            started_at="2026-12-19T12:00:00+00:00",
            complete=False,
            error_message="Simulated failure",
        )
        app = self._new_app()
        self.assertEqual(_texts(app.error), [])
        metrics = _metrics(app)
        self.assertEqual(metrics["Total benchmark runs"], "1")
        self.assertEqual(metrics["Failed benchmark runs"], "1")
        self.assertEqual(metrics["Complete benchmark runs"], "0")
        warnings = "\n".join(_texts(app.warning))
        self.assertIn("ui-bench-fail", warnings)
        self.assertIn("FAILED and NOT complete", warnings)
        self.assertIn("NOT complete", warnings)
        self.assertEqual(_texts(app.success), [])

    def test_database_unavailable_shows_friendly_error_without_crashing(self) -> None:
        broken = self.tmp / "database-is-a-directory"
        broken.mkdir()
        script = (
            settings_script_expr(self.tmp, name="unused.db")
            + f"from dataclasses import replace\n"
            + f"settings = replace(settings, database_path=Path({str(broken)!r}))\n"
            + "from reviewguard.ui.dashboard import render_dashboard_page\n"
            + "render_dashboard_page(settings)\n"
        )
        app = AppTest.from_string(script, default_timeout=120)
        app.run()
        self.assertEqual(len(app.exception), 0, [str(exc.value) for exc in app.exception])
        self.assertEqual(len(app.metric), 0)
        self.assertEqual(len(app.dataframe), 0)
        errors = "\n".join(_texts(app.error))
        self.assertTrue(
            "dashboard database is unavailable" in errors
            or "dashboard data could not be read from SQLite" in errors,
            errors,
        )


if __name__ == "__main__":
    unittest.main()
