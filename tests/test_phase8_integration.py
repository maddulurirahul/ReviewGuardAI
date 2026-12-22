"""Phase 8 integration tests: mocked repository, pasted-code and GitHub PR
reviews -> temporary SQLite -> review-type aware reports.

All LLM calls are scripted and all GitHub HTTP calls use fake sessions. No
Ollama request, GitHub request or GitHub write is made anywhere.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from reviewguard.agents.graph import run_review
from reviewguard.analysis.code_loader import build_pasted_code_comparison
from reviewguard.pasted_review import run_pasted_code_review
from reviewguard.pr_review import run_pull_request_review
from reviewguard.reporting import (
    build_report,
    parse_json_report,
    render_html,
    render_json,
    render_markdown,
    report_formats,
)
from reviewguard.storage import (
    Database,
    ReviewRepository,
    get_dashboard_stats,
)
from tests.agent_test_helpers import make_comparison
from tests.test_agent_pipeline import default_reader, pipeline_llm
from tests.test_pasted_review import PASTED_SOURCE, pasted_llm
from tests.test_pr_review import (
    TOKEN,
    FakeResponse,
    FakeSession,
    PR_FILES,
    PR_JSON,
    PR_URL,
    make_client,
    pr_llm,
)
from tests.test_storage import make_settings


class Phase8EndToEndTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.settings = replace(
            make_settings(self.tmp, database_path=self.tmp / "phase8.db"),
            github_token=TOKEN,
        )

    def test_mocked_three_review_types_persist_and_reports_distinguish_them(self) -> None:
        # 1) Repository review (local Git-style source).
        reader = default_reader()
        reader.root = self.tmp / "alpha-repo"
        repo_review = run_review(
            make_comparison(),
            settings=self.settings,
            llm=pipeline_llm(),
            source=reader,
            model="fake-model",
        )
        self.assertTrue(repo_review.complete)
        self.assertTrue(repo_review.persistence_id)

        # 2) Pasted-code review.
        pasted = run_pasted_code_review(
            PASTED_SOURCE,
            language="python",
            file_name="snippet",
            settings=self.settings,
            llm=pasted_llm(path="snippet.py", line=5),
            model="fake-model",
        )
        self.assertTrue(pasted.review.complete)
        self.assertTrue(pasted.review.persistence_id)

        # 3) GitHub pull-request review (fake HTTP session only, no publication).
        client, session = make_client(
            [FakeResponse(PR_JSON), FakeResponse(PR_FILES)], token=TOKEN
        )
        pr_result = run_pull_request_review(
            client,
            7,
            settings=self.settings,
            llm=pr_llm(),
            model="fake-model",
            include_test_inspection=False,
        )
        self.assertTrue(pr_result.review.complete)
        self.assertTrue(pr_result.review.persistence_id)
        self.assertEqual(session.post_count, 0)
        self.assertEqual(pr_result.preview.inline_comment_count, 1)

        ids = {
            "repository": repo_review.persistence_id,
            "pasted_code": pasted.review.persistence_id,
            "github_pr": pr_result.review.persistence_id,
        }
        self.assertEqual(len(set(ids.values())), 3)

        database = Database(self.settings.database_path)
        try:
            repository = ReviewRepository(database)
            items, total = repository.list_reviews()
            self.assertEqual(total, 3)
            by_type = {item.review_type: item for item in items}
            self.assertEqual(set(by_type), {"repository", "pasted_code", "github_pr"})
            self.assertEqual(by_type["repository"].review_type_label, "Repository review")
            self.assertEqual(by_type["repository"].repository_source, "local")
            self.assertEqual(by_type["repository"].repository_name, "alpha-repo")
            self.assertEqual(by_type["pasted_code"].review_type_label, "Pasted code review")
            self.assertEqual(by_type["pasted_code"].repository_name, "snippet.py")
            self.assertEqual(by_type["github_pr"].review_type_label, "GitHub pull request review")
            self.assertEqual(by_type["github_pr"].repository_name, "octocat/Hello-World")

            stats = get_dashboard_stats(database)
            self.assertEqual(stats.total_reviews, 3)
            self.assertEqual(stats.completed_reviews, 3)

            labels = {
                "repository": ("Repository review", "local"),
                "pasted_code": ("Pasted code review", "pasted-code"),
                "github_pr": ("GitHub pull request review", "github-pr"),
            }
            rendered: dict[str, dict[str, str]] = {}
            for review_type, review_id in ids.items():
                record = repository.get(review_id)
                self.assertIsNotNone(record)
                assert record is not None
                self.assertEqual(record.review_type, review_type)
                label, source = labels[review_type]
                self.assertEqual(record.review_type_label, label)
                self.assertEqual(record.repository_source, source)

                document = build_report(record)
                self.assertEqual(document.metadata["review_type"], review_type)
                self.assertEqual(document.metadata["review_type_label"], label)
                self.assertEqual(document.repository["source"], source)
                document_json = json.dumps(document.model_dump(mode="json"))
                self.assertNotIn("raw_diff", document_json)
                self.assertNotIn("diff --git", document_json)

                formats = report_formats(record)
                rendered[review_type] = formats
                parsed = parse_json_report(formats["json"])
                self.assertEqual(parsed.metadata["review_type"], review_type)
                self.assertEqual(parsed.metadata["review_type_label"], label)
                self.assertIn(f"| Review type | {label} |", formats["markdown"])
                self.assertIn(label, formats["html"])
                self.assertEqual(render_json(parsed), formats["json"])
                self.assertEqual(render_markdown(parsed), formats["markdown"])
                self.assertEqual(render_html(parsed), formats["html"])
                for name, payload in formats.items():
                    with self.subTest(review_type=review_type, format=name):
                        self.assertNotIn(TOKEN, payload)
                        self.assertNotIn("ghp_", payload)
                        self.assertNotIn("github_token", payload)
                        self.assertNotIn("diff --git", payload)
                        self.assertNotIn("raw_diff", payload)

            # Each review's report carries only its own review-type label and source.
            self.assertNotIn("Pasted code review", rendered["repository"]["markdown"])
            self.assertNotIn("GitHub pull request review", rendered["repository"]["markdown"])
            self.assertIn("| Source | pasted-code |", rendered["pasted_code"]["markdown"])
            self.assertIn("| Source | github-pr |", rendered["github_pr"]["markdown"])
            self.assertIn("| Source | local |", rendered["repository"]["markdown"])
            # The PR report is self-contained HTML without scripts or external resources.
            html_text = rendered["github_pr"]["html"]
            self.assertNotIn("<script", html_text.lower())
            self.assertNotIn("<link", html_text.lower())
            self.assertNotIn("src=\"http", html_text.lower())
            self.assertEqual(
                sorted(
                    parsed.metadata["review_id"]
                    for parsed in (parse_json_report(rendered[t]["json"]) for t in ids)
                ),
                sorted(ids.values()),
            )
        finally:
            database.close()

        # Secrets, tokens and raw diffs never reach the SQLite file itself.
        raw_database = (self.tmp / "phase8.db").read_bytes()
        self.assertNotIn(TOKEN.encode("utf-8"), raw_database)
        self.assertNotIn(b"ghp_", raw_database)
        self.assertNotIn(b"github_token", raw_database)
        self.assertNotIn(b"diff --git", raw_database)

    def test_pasted_and_pr_reviews_ignore_non_default_settings_database_guard(self) -> None:
        # Explicit temporary settings always persist; the default production
        # database path is never touched by these tests.
        first = run_pasted_code_review(
            PASTED_SOURCE,
            language="python",
            file_name="snippet",
            settings=self.settings,
            llm=pasted_llm(path="snippet.py", line=5),
            model="fake-model",
        )
        self.assertEqual(first.review.persistence_error, "")
        self.assertNotEqual(self.settings.database_path, Path("data/reviewguard.db"))
        self.assertFalse((Path(__file__).resolve().parent.parent / "data" / "reviewguard.db").exists())

    def test_pasted_review_idempotency_key_is_stable_for_same_content(self) -> None:
        change, first_comparison = build_pasted_code_comparison(
            PASTED_SOURCE, language="python", file_name="snippet"
        )
        _, second_comparison = build_pasted_code_comparison(
            PASTED_SOURCE, language="python", file_name="snippet"
        )
        self.assertEqual(first_comparison.target.sha, second_comparison.target.sha)
        self.assertEqual(first_comparison.base.sha, second_comparison.base.sha)
        first = run_pasted_code_review(
            PASTED_SOURCE,
            language="python",
            file_name="snippet",
            settings=self.settings,
            llm=pasted_llm(path="snippet.py", line=5),
            model="fake-model",
        )
        second = run_pasted_code_review(
            PASTED_SOURCE,
            language="python",
            file_name="snippet",
            settings=self.settings,
            llm=pasted_llm(path="snippet.py", line=5),
            model="fake-model",
        )
        self.assertEqual(first.review.persistence_id, second.review.persistence_id)
        database = Database(self.settings.database_path)
        try:
            items, total = ReviewRepository(database).list_reviews()
            self.assertEqual(total, 1)
            self.assertEqual(items[0].repository_name, change.file_path)
        finally:
            database.close()


if __name__ == "__main__":
    unittest.main()
