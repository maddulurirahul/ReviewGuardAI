"""Phase 7 UI tests for SQLite-persisted benchmark history on the Benchmark page.

Uses temporary SQLite databases and the real local benchmark dataset file.
No Ollama model is called: benchmark runs are seeded directly into the database
and the page is only inspected, not executed against a model.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from reviewguard.benchmarking import compute_metrics
from tests.phase7_ui_helpers import seed_benchmark, settings_script_expr


def _texts(items) -> list[str]:
    return [str(getattr(item, "value", "")) for item in items]


class BenchmarkPersistedHistoryUITests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def _new_app(
        self,
        *,
        name: str = "phase7-ui.db",
        broken_db: Path | None = None,
    ) -> AppTest:
        script = settings_script_expr(self.tmp, name=name)
        if broken_db is not None:
            script += (
                "from dataclasses import replace\n"
                f"settings = replace(settings, database_path=Path({str(broken_db)!r}))\n"
            )
        script += (
            "from reviewguard.ui.benchmark import render_benchmark_page\n"
            "render_benchmark_page(settings)\n"
        )
        app = AppTest.from_string(script, default_timeout=120)
        app.run()
        self.assertEqual(len(app.exception), 0, [str(exc.value) for exc in app.exception])
        return app

    def _persisted_frames(self, app: AppTest):
        frames = [
            frame.value
            for frame in app.dataframe
            if "Persisted run" in frame.value.columns
        ]
        history = [frame for frame in frames if "Started (UTC)" in frame.columns]
        metrics = [frame for frame in frames if "Started (UTC)" not in frame.columns]
        return history, metrics

    def test_empty_sqlite_shows_persisted_empty_info_without_extra_download(self) -> None:
        app = self._new_app()
        info = "\n".join(_texts(app.info))
        self.assertIn("No benchmark runs have been persisted to SQLite yet", info)
        history, metrics = self._persisted_frames(app)
        self.assertEqual(history, [])
        self.assertEqual(metrics, [])
        self.assertNotIn(
            "benchmark_persisted_download_json",
            [button.key for button in app.download_button],
        )
        self.assertEqual(len(app.exception), 0)

    def test_persisted_history_comparison_case_details_and_gated_json_export(self) -> None:
        seed_benchmark(
            self.tmp,
            run_id="ui-bench-old",
            started_at="2026-01-01T09:00:00+00:00",
            complete=True,
            metrics=compute_metrics(1, 1, 1, 0),
        )
        seed_benchmark(
            self.tmp,
            run_id="ui-bench-new",
            started_at="2026-01-02T09:00:00+00:00",
            complete=True,
            metrics=compute_metrics(1, 0, 0, 1),
        )
        app = self._new_app()
        self.assertEqual(_texts(app.error), [])

        history, metrics = self._persisted_frames(app)
        self.assertEqual(len(history), 1)
        self.assertEqual(len(metrics), 1)
        self.assertEqual(list(history[0]["Persisted run"]), ["ui-bench-new", "ui-bench-old"])
        self.assertEqual(list(history[0]["Status"]), ["complete", "complete"])
        self.assertEqual(list(history[0]["Complete"]), ["yes", "yes"])
        self.assertEqual(list(history[0]["Completed / total"]), ["1/1", "1/1"])
        old_row = history[0][history[0]["Persisted run"] == "ui-bench-old"].iloc[0]
        self.assertEqual(int(old_row["TP"]), 1)
        self.assertEqual(int(old_row["FP"]), 1)
        self.assertEqual(int(old_row["FN"]), 1)
        self.assertEqual(int(old_row["TN"]), 0)
        self.assertEqual(float(old_row["F1"]), 0.5)
        new_row = history[0][history[0]["Persisted run"] == "ui-bench-new"].iloc[0]
        self.assertEqual(int(new_row["FP"]), 0)
        self.assertEqual(int(new_row["TN"]), 1)
        self.assertEqual(float(new_row["F1"]), 1.0)
        self.assertEqual(list(metrics[0]["Persisted run"]), ["ui-bench-new", "ui-bench-old"])
        self.assertEqual(list(metrics[0]["F1"]), [1.0, 0.5])

        # Default inspection selects the newest persisted run.
        inspect = app.selectbox(key="benchmark_persisted_run_select")
        self.assertEqual(inspect.value, "ui-bench-new")
        success = "\n".join(_texts(app.success))
        self.assertIn("Persisted run COMPLETE: 1/1 case(s) completed.", success)
        self.assertNotIn("Persisted benchmark run", "\n".join(_texts(app.warning)))

        # Previous-run comparison against the earlier persisted run.
        captions = "\n".join(_texts(app.caption))
        self.assertIn("Comparing `ui-bench-new` against the previous persisted run `ui-bench-old`", captions)
        self.assertIn("Previous status: COMPLETE (complete).", captions)
        comparison = [
            frame.value
            for frame in app.dataframe
            if {"Metric", "Selected run", "Previous run", "Change"}
            <= set(frame.value.columns)
        ]
        self.assertEqual(len(comparison), 1)
        rows = comparison[0].set_index("Metric")
        self.assertEqual(rows.loc["F1", "Selected run"], "1.000")
        self.assertEqual(rows.loc["F1", "Previous run"], "0.500")
        self.assertEqual(rows.loc["F1", "Change"], "+0.500")
        self.assertEqual(rows.loc["FP", "Change"], "-1")
        self.assertEqual(rows.loc["TN", "Change"], "+1")
        self.assertEqual(rows.loc["TP", "Change"], "+0")

        # Persisted case details remain inspectable and marked complete.
        labels = [expander.label for expander in app.expander]
        self.assertIn("Persisted case-ok - Example case [completed]", labels)

        # The persisted JSON export button is hidden until the checkbox is enabled.
        self.assertNotIn(
            "benchmark_persisted_download_json",
            [button.key for button in app.download_button],
        )
        app.checkbox(key="benchmark_show_persisted_export").check().run()
        self.assertEqual(len(app.exception), 0)
        persisted_buttons = [
            button for button in app.download_button if button.key == "benchmark_persisted_download_json"
        ]
        self.assertEqual(len(persisted_buttons), 1)
        self.assertIn("persisted benchmark run", persisted_buttons[0].label.lower())

        # Selecting the older run shows there is no previous persisted run.
        app.selectbox(key="benchmark_persisted_run_select").set_value("ui-bench-old").run()
        self.assertEqual(len(app.exception), 0)
        captions = "\n".join(_texts(app.caption))
        self.assertIn("No previous persisted run exists for the same dataset and model", captions)
        labels = [expander.label for expander in app.expander]
        self.assertIn("Persisted case-ok - Example case [completed]", labels)
        success = "\n".join(_texts(app.success))
        self.assertIn("Persisted run COMPLETE: 1/1 case(s) completed.", success)

    def test_incomplete_persisted_run_is_clearly_marked_not_complete(self) -> None:
        seed_benchmark(
            self.tmp,
            run_id="ui-bench-failed",
            started_at="2026-01-03T09:00:00+00:00",
            complete=False,
            error_message="Simulated benchmark failure",
        )
        app = self._new_app()
        warnings = "\n".join(_texts(app.warning))
        self.assertIn("Persisted benchmark run FAILED: 0/1 case(s) completed", warnings)
        self.assertIn("Do not treat these metrics as a complete benchmark result.", warnings)
        self.assertEqual(_texts(app.success), [])
        history, metrics = self._persisted_frames(app)
        self.assertEqual(list(history[0]["Status"]), ["failed"])
        self.assertEqual(list(history[0]["Complete"]), ["no"])
        self.assertEqual(list(history[0]["Completed / total"]), ["0/1"])
        self.assertEqual(float(metrics[0].iloc[0]["F1"]), 0.0)
        labels = [expander.label for expander in app.expander]
        self.assertIn("Persisted case-ok - Example case [failed]", labels)
        errors = "\n".join(_texts(app.error))
        self.assertIn("Case failed", errors)
        self.assertIn("Simulated benchmark failure", errors)

    def test_database_unavailable_shows_warning_and_keeps_benchmark_page_usable(self) -> None:
        broken = self.tmp / "benchmark-db-is-a-directory"
        broken.mkdir()
        app = self._new_app(broken_db=broken)
        warnings = "\n".join(_texts(app.warning))
        self.assertIn("Persisted benchmark history could not be loaded from SQLite", warnings)
        markdown = "\n".join(_texts(app.markdown))
        self.assertIn("Dataset overview", markdown)
        history, metrics = self._persisted_frames(app)
        self.assertEqual(history, [])
        self.assertEqual(metrics, [])
        self.assertNotIn(
            "benchmark_persisted_download_json",
            [button.key for button in app.download_button],
        )


if __name__ == "__main__":
    unittest.main()
