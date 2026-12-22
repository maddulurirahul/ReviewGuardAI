"""Phase 8 tests: mocked pasted-code review through the five-agent pipeline.

The LLM is scripted (no Ollama) and persistence uses a temporary SQLite file.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from reviewguard.agents.schemas import Certainty, FindingCategory, ReviewStatus
from reviewguard.analysis.code_loader import PastedCodeError
from reviewguard.pasted_review import (
    PASTED_CODE_REVIEW_LABEL,
    PASTED_CODE_REVIEW_TYPE,
    PastedReviewResult,
    prepare_pasted_code,
    run_pasted_code_review,
)
from reviewguard.reporting import (
    build_report,
    parse_json_report,
    render_html,
    render_json,
    render_markdown,
    report_formats,
)
from reviewguard.storage import Database, ReviewRepository
from tests.agent_test_helpers import (
    ScriptedStructuredLLM,
    final_response,
    finding_dict,
    findings_response,
    understanding_response,
)
from tests.test_agent_pipeline import AGENT_NAMES
from tests.test_storage import make_settings

PASTED_SOURCE = (
    "import os\n"
    "\n"
    "def run(user_input):\n"
    "    command = 'ls ' + user_input\n"
    "    return os.system(command)\n"
)


def pasted_llm(path: str = "app.py", line: int = 5, evidence: str = "return os.system(command)"):
    security = finding_dict(
        title="User input reaches os.system",
        description="The pasted helper passes input straight to the shell.",
        file_path=path,
        side="target",
        line=line,
        category="Security",
        severity="high",
        confidence=0.9,
        certainty="confirmed",
        code_evidence=evidence,
        recommended_fix="Use subprocess.run with a list of arguments and shell=False.",
    )
    return ScriptedStructuredLLM(
        [
            understanding_response(
                purpose="Run shell commands built from user input.",
                file_summaries=[
                    {"file_path": path, "change_type": "added", "summary": "Runs os.system on pasted input."}
                ],
                important_changes=["Shell command execution added in pasted code"],
            ),
            findings_response(security),
            findings_response(),
            findings_response(),
            final_response(
                summary="The pasted code passes user input to os.system.",
                key_risks=["User input reaches os.system"],
                recommendations=["Use subprocess.run with shell=False"],
                assessments=[
                    {
                        "finding_id": "F-01",
                        "severity": "high",
                        "confidence": 0.92,
                        "certainty": "confirmed",
                        "reason": "Evidence matches the pasted line.",
                    }
                ],
            ),
        ]
    )


class PastedReviewPipelineTests(unittest.TestCase):
    def test_mocked_pipeline_reviews_pasted_code_with_exact_line_numbers(self) -> None:
        llm = pasted_llm()
        result = run_pasted_code_review(
            PASTED_SOURCE,
            language="python",
            file_name="app",
            llm=llm,
            model="fake-model",
        )
        self.assertIsInstance(result, PastedReviewResult)
        self.assertEqual(result.review_type, PASTED_CODE_REVIEW_TYPE)
        self.assertEqual(result.review_type_label, PASTED_CODE_REVIEW_LABEL)
        self.assertEqual(result.change.file_path, "app.py")
        self.assertEqual(result.change.line_count, 5)

        # All five existing agents ran in order on the synthetic added-file diff.
        self.assertEqual([call["agent_name"] for call in llm.calls], list(AGENT_NAMES))
        security_prompt = llm.calls[1]["prompt"]
        self.assertIn("app.py", security_prompt)
        self.assertIn("return os.system(command)", security_prompt)

        review = result.review
        self.assertTrue(review.complete)
        self.assertEqual(review.review_status, ReviewStatus.COMPLETE)
        self.assertEqual(review.errors, [])
        self.assertEqual(review.model, "fake-model")
        self.assertEqual(review.target_sha, result.comparison.target.sha)
        self.assertEqual(review.base_sha, "0" * 40)
        self.assertEqual(review.finding_count, 1)
        finding = review.findings[0]
        self.assertEqual(finding.category, FindingCategory.SECURITY)
        self.assertEqual(finding.file_path, "app.py")
        self.assertEqual(finding.target_line, 5)
        self.assertIsNone(finding.base_line)
        self.assertEqual(finding.code_evidence, "return os.system(command)")
        self.assertEqual(finding.certainty, Certainty.CONFIRMED)
        self.assertEqual(finding.severity.value, "high")
        self.assertTrue(finding.description)
        self.assertTrue(finding.recommended_fix)
        self.assertEqual(finding.source_agent, "security-review")

        # No repository exists for pasted code, so test inspection is skipped.
        self.assertEqual(review.inspected_test_files, [])
        self.assertIsNotNone(review.understanding)
        self.assertNotIn("tests/", llm.calls[3]["prompt"])

    def test_finding_with_invented_evidence_is_rejected(self) -> None:
        llm = pasted_llm(line=2, evidence="os.system('rm -rf /')")
        result = run_pasted_code_review(
            PASTED_SOURCE,
            language="python",
            file_name="app.py",
            llm=llm,
            model="fake-model",
        )
        self.assertEqual(result.review.finding_count, 0)
        rejected = result.review.rejected_details
        self.assertEqual(len(rejected), 1)
        self.assertIn(rejected[0].stage, ("evidence-validation", "diff-validation"))
        self.assertIn("code evidence", rejected[0].reason.lower())

    def test_wrong_line_is_relocated_only_when_evidence_uniquely_matches(self) -> None:
        # The agent claims line 2, but the quoted code uniquely exists on line 5.
        llm = pasted_llm(line=2)
        result = run_pasted_code_review(
            PASTED_SOURCE,
            language="python",
            file_name="app.py",
            llm=llm,
            model="fake-model",
        )
        self.assertTrue(result.review.complete)
        self.assertEqual(result.review.finding_count, 1)
        finding = result.review.findings[0]
        self.assertEqual(finding.file_path, "app.py")
        self.assertEqual(finding.target_line, 5)

    def test_empty_pasted_code_fails_before_any_model_call(self) -> None:
        llm = pasted_llm()
        with self.assertRaises(PastedCodeError):
            run_pasted_code_review(" \n\t ", llm=llm, model="fake-model")
        self.assertEqual(llm.calls, [])

    def test_oversized_pasted_code_fails_before_any_model_call(self) -> None:
        llm = pasted_llm()
        with self.assertRaises(PastedCodeError):
            run_pasted_code_review(
                "x" * 100_001,
                language="python",
                llm=llm,
                model="fake-model",
            )
        self.assertEqual(llm.calls, [])

    def test_prepare_pasted_code_does_not_need_an_llm(self) -> None:
        change, comparison = prepare_pasted_code(
            "print('hi')\n", language="python", file_name="hello"
        )
        self.assertEqual(change.file_path, "hello.py")
        self.assertEqual(comparison.target.title, "Pasted code review: hello.py")
        self.assertEqual(comparison.analysis.files[0].path, "hello.py")

    def test_default_file_name_and_plain_text_language(self) -> None:
        result = run_pasted_code_review(
            "some notes\nmore notes\n",
            file_name=None,
            llm=pasted_llm(path="pasted_code.txt", line=1, evidence="some notes"),
            model="fake-model",
        )
        self.assertEqual(result.change.file_path, "pasted_code.txt")
        self.assertEqual(result.change.language, "text")
        self.assertTrue(result.review.complete)


class PastedReviewPersistenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.settings = make_settings(self.tmp, database_path=self.tmp / "pasted.db")

    def test_pasted_review_persists_label_and_is_idempotent(self) -> None:
        first = run_pasted_code_review(
            PASTED_SOURCE,
            language="python",
            file_name="app.py",
            settings=self.settings,
            llm=pasted_llm(),
            model="fake-model",
        )
        self.assertTrue(first.review.complete)
        self.assertTrue(first.review.persistence_id)
        self.assertEqual(first.review.persistence_error, "")

        second = run_pasted_code_review(
            PASTED_SOURCE,
            language="python",
            file_name="app.py",
            settings=self.settings,
            llm=pasted_llm(),
            model="fake-model",
        )
        self.assertEqual(second.review.persistence_id, first.review.persistence_id)

        database = Database(self.settings.database_path)
        try:
            repository = ReviewRepository(database)
            items, total = repository.list_reviews()
            self.assertEqual(total, 1)
            item = items[0]
            self.assertEqual(item.review_type, "pasted_code")
            self.assertEqual(item.review_type_label, "Pasted code review")
            self.assertEqual(item.repository_source, "pasted-code")
            self.assertEqual(item.repository_name, "app.py")

            record = repository.get(first.review.persistence_id)
            self.assertIsNotNone(record)
            assert record is not None
            self.assertEqual(record.review_type, "pasted_code")
            self.assertEqual(record.repository_location, "")
            self.assertEqual(record.repository_source, "pasted-code")
            self.assertEqual(record.target_commit.sha, first.comparison.target.sha)
            self.assertEqual(record.target_commit.title, "Pasted code review: app.py")
            self.assertEqual(record.base_commit.sha, "0" * 40)
            self.assertNotIn("os.system", record.repository_name)
            self.assertNotIn("import os", record.repository_name)
            # Non-secret review settings only; raw source is not stored as metadata.
            self.assertNotIn("import os", str(record.settings))
            self.assertNotIn("os.system", str(record.settings))
            self.assertNotIn("github_token", str(record.settings))

            # Reports distinguish pasted-code reviews from repository reviews.
            document = build_report(record)
            self.assertEqual(document.metadata["review_type"], "pasted_code")
            self.assertEqual(document.metadata["review_type_label"], "Pasted code review")
            self.assertEqual(document.repository["source"], "pasted-code")

            formats = report_formats(record)
            self.assertIn("Pasted code review", formats["markdown"])
            self.assertIn("| Review type | Pasted code review |", formats["markdown"])
            self.assertIn("Review type", formats["html"])
            self.assertIn("Pasted code review", formats["html"])
            parsed = parse_json_report(formats["json"])
            self.assertEqual(parsed.metadata["review_type"], "pasted_code")
            self.assertEqual(render_json(parsed), formats["json"])
            self.assertEqual(render_markdown(parsed), formats["markdown"])
            self.assertEqual(render_html(parsed), formats["html"])
            self.assertNotIn("raw_diff", formats["json"])
            self.assertNotIn("diff --git", formats["json"])
        finally:
            database.close()

    def test_persistence_failure_does_not_change_review_outcome(self) -> None:
        broken = make_settings(
            self.tmp,
            database_path=self.tmp / "blocking-file",
        )
        (self.tmp / "blocking-file").write_text("file blocks folder", encoding="utf-8")
        result = run_pasted_code_review(
            PASTED_SOURCE,
            language="python",
            file_name="app.py",
            settings=broken,
            llm=pasted_llm(),
            model="fake-model",
        )
        self.assertTrue(result.review.complete)
        self.assertEqual(result.review.review_status, ReviewStatus.COMPLETE)
        self.assertEqual(result.review.finding_count, 1)
        self.assertTrue(result.review.persistence_error)


if __name__ == "__main__":
    unittest.main()
