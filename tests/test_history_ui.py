"""Phase 7 UI tests for the SQLite-backed Review History page (AppTest, no live model).

Temporary databases only. No production database and no Ollama model is used.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from reviewguard.agents.schemas import ReviewStatus
from tests.phase7_ui_helpers import seed_review, settings_script_expr


def _texts(items) -> list[str]:
    return [str(getattr(item, "value", "")) for item in items]


class ReviewHistoryPageTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def _new_app(self, *, name: str = "phase7-ui.db", broken_db: Path | None = None) -> AppTest:
        script = settings_script_expr(self.tmp, name=name)
        if broken_db is not None:
            script += (
                "from dataclasses import replace\n"
                f"settings = replace(settings, database_path=Path({str(broken_db)!r}))\n"
            )
        script += (
            "from reviewguard.ui.history import render_history_page\n"
            "render_history_page(settings)\n"
        )
        app = AppTest.from_string(script, default_timeout=120)
        app.run()
        self.assertEqual(len(app.exception), 0, [str(exc.value) for exc in app.exception])
        return app

    def _history_frame(self, app: AppTest):
        frames = [frame.value for frame in app.dataframe if "Review ID" in frame.value.columns]
        self.assertEqual(len(frames), 1, "expected one review history table")
        return frames[0]

    def test_empty_history_shows_info_and_no_downloads(self) -> None:
        app = self._new_app()
        self.assertEqual(_texts(app.error), [])
        self.assertEqual(len(app.dataframe), 0)
        self.assertEqual(len(app.download_button), 0)
        info = "\n".join(_texts(app.info))
        self.assertIn("No reviews match the current filters", info)
        self.assertIn("Run an AI review from the Repository page", info)

    def test_database_unavailable_shows_friendly_error(self) -> None:
        broken = self.tmp / "history-db-is-a-directory"
        broken.mkdir()
        app = self._new_app(broken_db=broken)
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.dataframe), 0)
        errors = "\n".join(_texts(app.error))
        self.assertIn("Review history could not be loaded", errors)

    def test_history_queries_lists_filters_search_pages_and_downloads(self) -> None:
        alpha_id = seed_review(
            self.tmp,
            repo_name="alpha-repo",
            summary="Searchable summary with unique-token alpha",
            started_at="2026-01-01T09:00:00+00:00",
        )
        beta_id = seed_review(
            self.tmp,
            repo_name="beta-repo",
            status=ReviewStatus.FAILED,
            complete=False,
            findings=[],
            summary="Failed beta review",
            started_at="2026-01-02T09:00:00+00:00",
        )
        gamma_id = seed_review(
            self.tmp,
            repo_name="gamma-repo",
            status=ReviewStatus.PARTIAL,
            complete=False,
            findings=[],
            summary="Partial gamma review",
            started_at="2026-01-03T09:00:00+00:00",
        )
        empty_id = seed_review(
            self.tmp,
            repo_name="delta-repo",
            status=ReviewStatus.EMPTY,
            complete=True,
            findings=[],
            empty_diff=True,
            summary="Empty diff review",
            started_at="2026-01-04T09:00:00+00:00",
        )
        extra_ids = [
            seed_review(
                self.tmp,
                repo_name="epsilon-repo",
                summary=f"Extra review {index}",
                started_at=f"2026-02-0{index + 1}T09:00:00+00:00",
            )
            for index in range(3)
        ]
        self.assertEqual(len({alpha_id, beta_id, gamma_id, empty_id, *extra_ids}), 7)

        app = self._new_app()
        self.assertEqual(_texts(app.error), [])
        frame = self._history_frame(app)
        self.assertEqual(len(frame), 7)
        # Default newest-first order.
        self.assertEqual(frame.iloc[0]["Repository"], "epsilon-repo")
        captions = "\n".join(_texts(app.caption))
        self.assertIn("page 1 of 1", captions)

        # Row-level columns come from SQLite records.
        alpha_row = frame[frame["Review ID"] == alpha_id].iloc[0]
        self.assertEqual(alpha_row["Repository"], "alpha-repo")
        self.assertEqual(alpha_row["Status"], "COMPLETE")
        self.assertEqual(alpha_row["Complete"], "yes")
        self.assertEqual(int(alpha_row["Findings"]), 1)
        self.assertEqual(int(alpha_row["Rejected"]), 2)
        self.assertEqual(int(alpha_row["High"]), 1)
        failed_row = frame[frame["Review ID"] == beta_id].iloc[0]
        self.assertEqual(failed_row["Status"], "FAILED")
        self.assertEqual(failed_row["Complete"], "no")
        self.assertEqual(int(failed_row["Findings"]), 0)
        empty_row = frame[frame["Review ID"] == empty_id].iloc[0]
        self.assertEqual(empty_row["Status"], "EMPTY")

        # Pagination: 5 rows per page over 7 records, then go to page 2.
        app.selectbox(key="history_page_size").set_value(5).run()
        self.assertEqual(len(self._history_frame(app)), 5)
        captions = "\n".join(_texts(app.caption))
        self.assertIn("Showing 5 of 7 matching review(s) - page 1 of 2", captions)
        app.number_input(key="history_page").set_value(2).run()
        self.assertEqual(len(self._history_frame(app)), 2)
        page_two = self._history_frame(app)
        self.assertEqual(set(page_two["Repository"]), {"alpha-repo", "beta-repo"})
        # The default-selected failed review shows its status error, not a query error.
        errors = "\n".join(_texts(app.error))
        self.assertNotIn("could not be queried", errors)
        self.assertIn("FAILED REVIEW", errors)
        app.selectbox(key="history_selected_review").set_value(alpha_id).run()
        self.assertEqual(_texts(app.error), [])

        # Search matches summary/findings text via parameterised SQL.
        app.number_input(key="history_page").set_value(1).run()
        app.selectbox(key="history_page_size").set_value(10).run()
        app.text_input(key="history_search").set_value("unique-token").run()
        frame = self._history_frame(app)
        self.assertEqual(list(frame["Review ID"]), [alpha_id])
        self.assertIn("Showing 1 of 1 matching review(s)", "\n".join(_texts(app.caption)))

        # Repository filter.
        app.text_input(key="history_search").set_value("").run()
        app.selectbox(key="history_repository").set_value("gamma-repo").run()
        frame = self._history_frame(app)
        self.assertEqual(list(frame["Review ID"]), [gamma_id])

        # Status filters distinguish partial, failed and empty outcomes.
        app.selectbox(key="history_repository").set_value("All repositories").run()
        app.selectbox(key="history_status").set_value("failed").run()
        self.assertEqual(list(self._history_frame(app)["Review ID"]), [beta_id])
        app.selectbox(key="history_status").set_value("partial").run()
        self.assertEqual(list(self._history_frame(app)["Review ID"]), [gamma_id])
        app.selectbox(key="history_status").set_value("empty").run()
        self.assertEqual(list(self._history_frame(app)["Review ID"]), [empty_id])
        app.selectbox(key="history_status").set_value("all").run()

        # Date range filter (inclusive UTC day bounds).
        app.text_input(key="history_date_from").set_value("2026-01-02").run()
        app.text_input(key="history_date_to").set_value("2026-01-03").run()
        frame = self._history_frame(app)
        self.assertEqual(set(frame["Review ID"]), {beta_id, gamma_id})

        # Invalid date is rejected with a readable error, not a crash.
        app.text_input(key="history_date_from").set_value("not-a-date").run()
        errors = "\n".join(_texts(app.error))
        self.assertIn("Invalid date 'not-a-date'", errors)
        self.assertEqual(len(app.exception), 0)
        app.text_input(key="history_date_from").set_value("").run()
        app.text_input(key="history_date_to").set_value("").run()

        # Sorting: repository name descending puts gamma before epsilon.
        app.selectbox(key="history_sort").set_value("repository_name").run()
        self.assertEqual(self._history_frame(app).iloc[0]["Repository"], "gamma-repo")
        app.checkbox(key="history_descending").uncheck().run()
        self.assertEqual(self._history_frame(app).iloc[0]["Repository"], "alpha-repo")

        # Detail view: default selection is the newest matching review.
        app.selectbox(key="history_sort").set_value("started_at").run()
        app.checkbox(key="history_descending").check().run()
        detail_select = app.selectbox(key="history_selected_review")
        self.assertTrue(detail_select.value)
        # Explicitly inspect the newest review from the sorted table.
        app.selectbox(key="history_selected_review").set_value(extra_ids[-1]).run()
        self.assertEqual(_texts(app.error), [])
        downloads = [button.key for button in app.download_button]
        self.assertEqual(
            sorted(downloads),
            ["history_download_html", "history_download_json", "history_download_markdown"],
        )

        # Complete review detail shows findings, severity grouping and agents.
        app.selectbox(key="history_selected_review").set_value(alpha_id).run()
        success = "\n".join(_texts(app.success))
        self.assertIn("is COMPLETE", success)
        markdown = "\n".join(_texts(app.markdown))
        unescaped_markdown = markdown.replace("\\", "")
        self.assertIn("Regulated finding", markdown)
        self.assertIn("High (1)", markdown)
        self.assertIn("security-review", unescaped_markdown)
        self.assertIn("change-understanding", unescaped_markdown)
        expander_labels = "\n".join(expander.label for expander in app.expander)
        self.assertIn("Rejected findings (1)", expander_labels)
        self.assertIn("Quality decisions (1)", expander_labels)

        # Failed, partial and empty reviews are clearly distinguished.
        app.selectbox(key="history_selected_review").set_value(beta_id).run()
        errors = "\n".join(_texts(app.error))
        self.assertIn("FAILED REVIEW", errors)
        self.assertIn("not a complete review", errors)
        app.selectbox(key="history_selected_review").set_value(gamma_id).run()
        warnings = "\n".join(_texts(app.warning))
        self.assertIn("INCOMPLETE REVIEW (PARTIAL)", warnings)
        app.selectbox(key="history_selected_review").set_value(empty_id).run()
        info = "\n".join(_texts(app.info))
        self.assertIn("EMPTY diff", info)
        self.assertEqual(_texts(app.error), [])


if __name__ == "__main__":
    unittest.main()
