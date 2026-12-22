"""UI tests for reviewguard.ui.repository using Streamlit's AppTest (no browser needed)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from tests.test_git_manager import GIT_EXE, build_sample_history, init_repo, run_git

# Minimal Streamlit script that renders the repository page on its own.
PAGE_SCRIPT = """
from reviewguard.config import get_settings
from reviewguard.logging_config import setup_logging
from reviewguard.ui.repository import render_repository_page

settings = get_settings()
setup_logging(settings)
render_repository_page(settings)
"""


@unittest.skipUnless(GIT_EXE, "git must be installed to run these tests")
class RepositoryPageTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.repo_path = Path(self._tmp.name) / "demo-repo"
        init_repo(self.repo_path)
        self.shas = build_sample_history(self.repo_path)
        run_git(self.repo_path, "branch", "feature/old", self.shas["c1"])

    # -- helpers ------------------------------------------------------------
    def _new_app(self) -> AppTest:
        app = AppTest.from_string(PAGE_SCRIPT, default_timeout=60)
        app.run()
        return app

    def _load_repo(self, app: AppTest, path: str | None = None) -> AppTest:
        app.text_input(key="repo_local_path").set_value(path if path is not None else str(self.repo_path))
        app.button(key="repo_load_local_button").click().run()
        return app

    def _metrics(self, app: AppTest) -> dict[str, str]:
        return {metric.label: metric.value for metric in app.metric}

    def _expander_labels(self, app: AppTest) -> list[str]:
        """Labels of the per-file diff expanders (excluding the manual-refs expander)."""
        return [expander.label for expander in app.expander if not expander.label.startswith("Advanced:")]

    # -- tests --------------------------------------------------------------
    def test_initial_page_asks_for_a_repository(self) -> None:
        app = self._new_app()
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any("Load a repository" in info.value for info in app.info))

    def test_load_local_repository_shows_overview_branches_and_commits(self) -> None:
        app = self._load_repo(self._new_app())

        self.assertEqual(len(app.exception), 0)
        self.assertEqual([e.value for e in app.error], [])

        markdown_text = "\n".join(m.value for m in app.markdown)
        self.assertIn("demo-repo", markdown_text)
        self.assertIn("main", markdown_text)
        self.assertIn("feature/old", markdown_text)

        selectboxes = {s.key: s for s in app.selectbox}
        self.assertEqual(selectboxes["repo_branch_select"].options, ["main", "feature/old"])
        self.assertEqual(len(selectboxes["repo_base_select"].options), 3)
        self.assertEqual(len(selectboxes["repo_target_select"].options), 3)
        # Defaults: base = second newest commit, target = newest commit.
        self.assertEqual(selectboxes["repo_base_select"].value, self.shas["c2"])
        self.assertEqual(selectboxes["repo_target_select"].value, self.shas["c3"])

        self.assertEqual(len(app.dataframe), 1)
        commits_table = app.dataframe[0].value
        self.assertEqual(list(commits_table["Commit"]), [self.shas["c3"][:7], self.shas["c2"][:7], self.shas["c1"][:7]])
        self.assertEqual(
            list(commits_table["Title"]),
            ["Rename utils module and clean up files", "Update greeting and add helper module", "Initial commit"],
        )

    def test_compare_commits_shows_metrics_summary_and_diff_viewer(self) -> None:
        app = self._load_repo(self._new_app())
        app.button(key="repo_compare_button").click().run()

        self.assertEqual(len(app.exception), 0)
        self.assertEqual([e.value for e in app.error], [])
        metrics = self._metrics(app)
        self.assertEqual(metrics["Files changed"], "4")
        self.assertEqual(metrics["Added lines"], "+4")
        self.assertEqual(metrics["Deleted lines"], "-3")
        self.assertEqual(metrics["Changed sections"], "2")
        self.assertEqual(metrics["Renamed files"], "2")

        # Second table = changed file summary (first one is the recent commits table).
        # Git lists changed files by their path in the target tree.
        self.assertEqual(len(app.dataframe), 2)
        summary = app.dataframe[1].value
        self.assertEqual(list(summary["Status"]), ["Renamed", "Modified", "Deleted", "Renamed"])
        self.assertEqual(
            list(summary["File"]),
            ["utils.py → helpers.py", "logo.bin", "notes.txt", "old.txt → renamed.txt"],
        )
        self.assertEqual(list(summary["Added"]), [4, 0, 0, 0])
        self.assertEqual(list(summary["Deleted"]), [0, 0, 3, 0])
        self.assertEqual(list(summary["Line diff"]), ["available", "binary file", "available", "not available"])

        labels = self._expander_labels(app)
        self.assertEqual(len(labels), 4)
        self.assertTrue(any("Deleted · notes.txt · +0" in label for label in labels))
        self.assertTrue(any("Renamed · utils.py → helpers.py" in label for label in labels))
        self.assertTrue(any("Modified · logo.bin" in label for label in labels))

        # The diff viewer renders one HTML table per file that has hunks:
        # helpers.py (edits) and notes.txt (deleted). The binary file and the
        # pure rename have no hunks, so they show an explanation instead.
        diff_tables = [block.value for block in app.get("html") if '<div class="rg-diff">' in block.value]
        self.assertEqual(len(diff_tables), 2)
        self.assertTrue(any("Binary file" in info.value for info in app.info))

        # notes.txt was deleted: base line numbers 1..3, no target numbers.
        notes_table = next(table for table in diff_tables if "line one" in table)
        self.assertIn("@@ -1,3 +0,0 @@", notes_table)
        self.assertEqual(notes_table.count('<tr class="rg-del">'), 3)
        self.assertIn('<td class="rg-ln">1</td><td class="rg-ln"></td><td class="rg-mark">-</td><td class="rg-code">line one</td>', notes_table)
        self.assertIn('<td class="rg-ln">3</td><td class="rg-ln"></td><td class="rg-mark">-</td><td class="rg-code">line three</td>', notes_table)

        # helpers.py gained 4 lines at target lines 12..15 (context ends at line 11).
        helpers_table = next(table for table in diff_tables if "def divide" in table)
        self.assertIn("@@ -9,3 +9,7 @@", helpers_table)
        self.assertEqual(helpers_table.count('<tr class="rg-add">'), 4)
        self.assertIn('<td class="rg-ln"></td><td class="rg-ln">14</td><td class="rg-mark">+</td><td class="rg-code">def divide(a, b):</td>', helpers_table)
        self.assertIn('<td class="rg-ln">11</td><td class="rg-ln">11</td><td class="rg-mark"> </td><td class="rg-code">    return a * b</td>', helpers_table)

    def test_comparison_with_added_files_and_line_counts(self) -> None:
        app = self._load_repo(self._new_app())
        app.selectbox(key="repo_base_select").set_value(self.shas["c1"]).run()
        app.selectbox(key="repo_target_select").set_value(self.shas["c2"]).run()
        app.button(key="repo_compare_button").click().run()

        self.assertEqual(len(app.exception), 0)
        metrics = self._metrics(app)
        self.assertEqual(metrics["Files changed"], "3")
        self.assertEqual(metrics["Added lines"], "+13")
        self.assertEqual(metrics["Deleted lines"], "-2")
        self.assertEqual(metrics["Changed sections"], "6")
        self.assertEqual(metrics["Renamed files"], "0")

        labels = self._expander_labels(app)
        self.assertTrue(any("Added · new_file.py · +2 −0" in label for label in labels))
        self.assertEqual(len([label for label in labels if "Modified · " in label]), 2)

    def test_manual_commit_references_are_validated_and_compared(self) -> None:
        app = self._load_repo(self._new_app())
        # HEAD~1 is the second commit (c2), HEAD is the third (c3): 4 changed files.
        app.text_input(key="repo_base_manual").set_value("HEAD~1").run()
        app.text_input(key="repo_target_manual").set_value("HEAD").run()
        app.button(key="repo_compare_button").click().run()

        self.assertEqual(len(app.exception), 0)
        self.assertEqual([e.value for e in app.error], [])
        self.assertEqual(self._metrics(app)["Files changed"], "4")
        self.assertEqual(self._metrics(app)["Added lines"], "+4")

    def test_invalid_manual_commit_reference_shows_error(self) -> None:
        app = self._load_repo(self._new_app())
        app.text_input(key="repo_base_manual").set_value("no-such-commit").run()
        app.button(key="repo_compare_button").click().run()

        self.assertEqual(len(app.exception), 0)
        errors = [e.value for e in app.error]
        self.assertEqual(len(errors), 1)
        self.assertIn("Could not compare commits", errors[0])
        self.assertIn("no-such-commit", errors[0])
        self.assertNotIn("Files changed", self._metrics(app))

    def test_invalid_path_shows_error(self) -> None:
        app = self._new_app()
        self._load_repo(app, str(Path(self._tmp.name) / "missing-folder"))

        self.assertEqual(len(app.exception), 0)
        errors = [e.value for e in app.error]
        self.assertEqual(len(errors), 1)
        self.assertIn("Could not load repository", errors[0])
        self.assertIn("does not exist", errors[0])

    def test_empty_local_repository_loads_gracefully(self) -> None:
        empty_repo = Path(self._tmp.name) / "empty-repo"
        init_repo(empty_repo)
        app = self._load_repo(self._new_app(), str(empty_repo))

        self.assertEqual(len(app.exception), 0)
        self.assertEqual([e.value for e in app.error], [])
        markdown_text = "\n".join(m.value for m in app.markdown)
        self.assertIn("empty-repo", markdown_text)
        info_messages = [info.value for info in app.info]
        self.assertTrue(any("no branches yet" in message for message in info_messages))
        self.assertTrue(any("No commits found" in message for message in info_messages))
        self.assertTrue(any("no commits to compare" in message for message in info_messages))

    def test_plain_directory_shows_error(self) -> None:
        plain = Path(self._tmp.name) / "plain-folder"
        plain.mkdir()
        app = self._new_app()
        self._load_repo(app, str(plain))

        self.assertEqual(len(app.exception), 0)
        errors = [e.value for e in app.error]
        self.assertEqual(len(errors), 1)
        self.assertIn("not a Git repository", errors[0])

    def test_swap_button_exchanges_selection(self) -> None:
        app = self._load_repo(self._new_app())
        app.button(key="repo_swap_button").click().run()

        self.assertEqual(len(app.exception), 0)
        selectboxes = {s.key: s for s in app.selectbox}
        self.assertEqual(selectboxes["repo_base_select"].value, self.shas["c3"])
        self.assertEqual(selectboxes["repo_target_select"].value, self.shas["c2"])

    def test_switching_branch_reloads_commits_and_resets_comparison(self) -> None:
        app = self._load_repo(self._new_app())
        app.button(key="repo_compare_button").click().run()
        self.assertIn("Files changed", self._metrics(app))

        app.selectbox(key="repo_branch_select").set_value("feature/old").run()

        self.assertEqual(len(app.exception), 0)
        self.assertEqual([e.value for e in app.error], [])
        self.assertEqual(len(app.dataframe), 1)  # comparison result was cleared
        self.assertEqual(len(app.dataframe[0].value), 1)
        self.assertEqual(app.dataframe[0].value["Commit"].tolist(), [self.shas["c1"][:7]])
        selectboxes = {s.key: s for s in app.selectbox}
        self.assertEqual(len(selectboxes["repo_base_select"].options), 1)

    def test_file_filter_limits_the_diff_viewer(self) -> None:
        app = self._load_repo(self._new_app())
        app.button(key="repo_compare_button").click().run()

        app.selectbox(key="repo_file_filter").set_value("Deleted").run()

        self.assertEqual(len(app.exception), 0)
        labels = self._expander_labels(app)
        self.assertEqual(len(labels), 1)
        self.assertTrue(labels[0].startswith("🔴 Deleted · notes.txt"))

    def test_same_commit_twice_reports_no_differences(self) -> None:
        app = self._load_repo(self._new_app())
        app.selectbox(key="repo_base_select").set_value(self.shas["c3"]).run()
        app.selectbox(key="repo_target_select").set_value(self.shas["c3"]).run()
        app.button(key="repo_compare_button").click().run()

        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any("No differences found" in info.value for info in app.info))
        self.assertEqual(self._metrics(app)["Files changed"], "0")


if __name__ == "__main__":
    unittest.main()
