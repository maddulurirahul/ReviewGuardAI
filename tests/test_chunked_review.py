"""Phase 4 integration tests: chunked reviews, retries, recovery and aggregation.

All model calls are scripted fakes; no live Ollama server or repository code is
used here.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from reviewguard.agents.graph import AGENT_NAMES, run_review
from reviewguard.agents.llm import LLMResponseError
from reviewguard.agents.schemas import AgentStatus, ChunkStatus, LineSide, ReviewStatus, Severity
from reviewguard.analysis.chunking import plan_diff_chunks
from reviewguard.config import Settings
from reviewguard.ollama_client import OllamaClientError
from tests.agent_test_helpers import (
    ScriptedStructuredLLM,
    finding_dict,
    findings_response,
    make_comparison,
    understanding_response,
)


def added_file_diff(path: str, count: int) -> str:
    """Build an added-file diff whose line contents are predictable for evidence."""
    lines = [line_content(index, path) for index in range(1, count + 1)]
    body = "\n".join("+" + line for line in lines)
    return (
        f"diff --git a/{path} b/{path}\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        f"+++ b/{path}\n"
        f"@@ -0,0 +1,{count} @@\n"
        f"{body}\n"
    )


def line_content(index: int, path: str) -> str:
    return f"value_{index}_{path.replace('.', '_')} = {index}"


def chunk_settings(
    *,
    chunk_chars: int = 600,
    overlap: int = 60,
    retries: int = 0,
    max_chunks: int = 30,
) -> Settings:
    return Settings(
        app_env="testing",
        log_level="INFO",
        log_dir=Path(tempfile.gettempdir()) / "reviewguard-test-logs",
        ollama_host="http://localhost:11434",
        ollama_model="test-model",
        ollama_timeout=5.0,
        review_chunk_chars=chunk_chars,
        review_chunk_overlap_chars=overlap,
        review_chunk_max_retries=retries,
        review_max_chunks=max_chunks,
    )


class StaticReader:
    """Read-only repository source with no test files for changed code."""

    def __init__(self, files: list[str]) -> None:
        self.files = list(files)

    def list_files(self, ref: str) -> list[str]:
        return list(self.files)

    def read_file(self, path: str, ref: str) -> str | None:
        return None


class ExplodingReader:
    def list_files(self, ref: str):
        raise AssertionError("inspection must not run for an empty diff")

    def read_file(self, path: str, ref: str):
        raise AssertionError("inspection must not run for an empty diff")


def understanding_for(purpose: str, files: list[str] | None = None) -> dict:
    return understanding_response(
        purpose=purpose,
        file_summaries=[
            {"file_path": path, "change_type": "added", "summary": f"Summary of {path}."}
            for path in (files or [])
        ],
    )


def final_for(summary: str, *, risks: list[str] | None = None, recommendations: list[str] | None = None) -> dict:
    return {
        "summary": summary,
        "key_risks": risks or [],
        "recommendations": recommendations or [],
        "assessments": [],
    }


def security_finding(path: str, line: int, *, title: str, severity: str = "high") -> dict:
    return finding_dict(
        title=title,
        description=f"Changed line in {path} performs an unsafe operation.",
        file_path=path,
        side="target",
        line=line,
        code_evidence=line_content(line, path),
        category="Security",
        severity=severity,
        confidence=0.8,
        certainty="potential",
        recommended_fix="Validate the value before using it.",
    )


def error_finding(path: str, line: int, *, title: str, severity: str = "medium") -> dict:
    return finding_dict(
        title=title,
        description=f"Changed line in {path} can fail without handling.",
        file_path=path,
        side="target",
        line=line,
        code_evidence=line_content(line, path),
        category="Error Handling",
        severity=severity,
        confidence=0.7,
        certainty="potential",
        recommended_fix="Handle the failure path explicitly.",
    )


def chunk_script(
    *,
    file: str,
    purpose: str,
    summary: str,
    security: list[dict] | None = None,
    error: list[dict] | None = None,
    tests: list[dict] | None = None,
    risks: list[str] | None = None,
    recommendations: list[str] | None = None,
) -> list:
    """Five responses for one complete chunk review."""
    return [
        understanding_for(purpose, [file]),
        findings_response(*(security or [])),
        findings_response(*(error or [])),
        findings_response(*(tests or [])),
        final_for(summary, risks=risks, recommendations=recommendations),
    ]


class ChunkedReviewTests(unittest.TestCase):
    def test_small_diff_keeps_single_chunk_behavior_and_no_chunk_marker(self) -> None:
        comparison = make_comparison(added_file_diff("app.py", 3))
        llm = ScriptedStructuredLLM(
            chunk_script(
                file="app.py",
                purpose="Adds a small module.",
                summary="Small change reviewed.",
            )
        )
        with self.assertLogs("reviewguard.agents.graph", level="INFO"):
            review = run_review(
                comparison,
                settings=chunk_settings(),
                llm=llm,
                source=StaticReader(["app.py"]),
                model="fake-model",
            )

        self.assertEqual([call["agent_name"] for call in llm.calls], list(AGENT_NAMES))
        self.assertTrue(all("Diff chunk:" not in call["prompt"] for call in llm.calls))
        self.assertTrue(review.complete)
        self.assertEqual(review.review_status, ReviewStatus.COMPLETE)
        self.assertEqual(review.summary, "Small change reviewed.")
        self.assertEqual(review.limitations, [])
        self.assertEqual(len(review.chunks), 1)
        chunk = review.chunks[0]
        self.assertEqual(chunk.index, 1)
        self.assertEqual(chunk.status, ChunkStatus.COMPLETED)
        self.assertEqual(chunk.files, ["app.py"])
        self.assertEqual(chunk.attempts, 1)
        self.assertEqual(chunk.finding_count, 0)
        self.assertEqual(chunk.errors, [])
        self.assertEqual(chunk.retry_errors, [])
        self.assertFalse(chunk.truncated)
        self.assertIn("small module", review.understanding.purpose if review.understanding else "")

    def test_large_diff_runs_independent_chunk_reviews_and_preserves_findings(self) -> None:
        paths = ["a.py", "b.py", "c.py"]
        comparison = make_comparison("".join(added_file_diff(path, 8) for path in paths))
        chunk_findings = {
            "a.py": security_finding("a.py", 2, title="Unsafe a.py operation", severity="medium"),
            "b.py": security_finding("b.py", 3, title="Unsafe b.py operation", severity="high"),
            "c.py": security_finding("c.py", 4, title="Unsafe c.py operation", severity="low"),
        }
        responses: list = []
        for path in paths:
            responses.extend(
                chunk_script(
                    file=path,
                    purpose=f"Review {path} changes.",
                    summary=f"Reviewed {path}.",
                    security=[chunk_findings[path]],
                    risks=[f"Risk in {path}"],
                    recommendations=[f"Fix {path}"],
                )
            )
        llm = ScriptedStructuredLLM(responses)
        with self.assertLogs("reviewguard.agents.graph", level="INFO"):
            review = run_review(
                comparison,
                settings=chunk_settings(chunk_chars=600, overlap=60),
                llm=llm,
                source=StaticReader(paths),
                model="fake-model",
            )

        self.assertEqual(len(llm.calls), 15)
        for chunk_number, path in enumerate(paths, start=1):
            calls = llm.calls[(chunk_number - 1) * 5 : chunk_number * 5]
            self.assertEqual([call["agent_name"] for call in calls], list(AGENT_NAMES))
            for call in calls:
                self.assertIn(f"Diff chunk: {chunk_number} of 3", call["prompt"])
                self.assertIn(path, call["prompt"])
                path_header = next(
                    line for line in call["prompt"].splitlines() if line.startswith("Changed file paths:")
                )
                self.assertIn(path, path_header)
                for other in set(paths) - {path}:
                    self.assertNotIn(other, path_header)
                if "ANNOTATED DIFF:" in call["prompt"]:
                    diff_section = call["prompt"].split("ANNOTATED DIFF:", 1)[1]
                    self.assertIn(path, diff_section)
                    for other in set(paths) - {path}:
                        self.assertNotIn(other, diff_section)

        self.assertTrue(review.complete)
        self.assertEqual(review.review_status, ReviewStatus.COMPLETE)
        self.assertEqual(review.failed_agents, [])
        self.assertEqual(review.skipped_agents, [])
        self.assertEqual(review.errors, [])
        self.assertEqual(review.limitations, [])
        self.assertEqual([chunk.status for chunk in review.chunks], [ChunkStatus.COMPLETED] * 3)
        self.assertEqual([chunk.files for chunk in review.chunks], [["a.py"], ["b.py"], ["c.py"]])
        self.assertEqual([chunk.attempts for chunk in review.chunks], [1, 1, 1])
        self.assertEqual([chunk.finding_count for chunk in review.chunks], [1, 1, 1])
        self.assertEqual([chunk.rejected_findings for chunk in review.chunks], [0, 0, 0])
        self.assertEqual([chunk.duplicates_removed for chunk in review.chunks], [0, 0, 0])
        self.assertTrue(all(chunk.char_count <= 600 for chunk in review.chunks))
        self.assertTrue(all(chunk.line_ranges for chunk in review.chunks))

        # Findings were merged across chunks and ordered deterministically by severity.
        self.assertEqual(
            [finding.title for finding in review.findings],
            ["Unsafe b.py operation", "Unsafe a.py operation", "Unsafe c.py operation"],
        )
        self.assertEqual([finding.id for finding in review.findings], ["F-01", "F-02", "F-03"])
        by_file = {finding.file_path: finding for finding in review.findings}
        self.assertEqual(by_file["b.py"].target_line, 3)
        self.assertIsNone(by_file["b.py"].base_line)
        self.assertEqual(by_file["b.py"].code_evidence, line_content(3, "b.py"))
        self.assertEqual(by_file["b.py"].severity, Severity.HIGH)
        self.assertEqual(by_file["a.py"].target_line, 2)
        self.assertEqual(by_file["a.py"].code_evidence, line_content(2, "a.py"))
        self.assertEqual(by_file["c.py"].target_line, 4)
        self.assertEqual(by_file["c.py"].code_evidence, line_content(4, "c.py"))
        self.assertTrue(all(finding.source_agent == "security-review" for finding in review.findings))
        self.assertEqual(review.category_counts["Security"], 3)

        self.assertIsNotNone(review.understanding)
        assert review.understanding is not None
        for chunk_number, path in enumerate(paths, start=1):
            self.assertIn(f"Chunk {chunk_number}: Review {path} changes.", review.understanding.purpose)
        self.assertEqual(
            [summary.file_path for summary in review.understanding.file_summaries],
            paths,
        )
        self.assertEqual(review.key_risks, [f"Risk in {path}" for path in paths])
        self.assertEqual(review.recommendations, [f"Fix {path}" for path in paths])
        self.assertIn("Chunk 1: Reviewed a.py.", review.summary)
        self.assertIn("Chunk 3: Reviewed c.py.", review.summary)
        self.assertEqual(len(review.agent_runs), 15)
        self.assertEqual(review.agent_runs[0].detail, "[chunk 1] Explained purpose and 1 file(s); 0 risk finding(s).")
        self.assertEqual(review.agent_runs[5].detail, "[chunk 2] Explained purpose and 1 file(s); 0 risk finding(s).")

    def test_oversized_single_line_is_reviewed_without_truncation(self) -> None:
        long_line = "payload = '" + ("x" * 600) + "'"
        diff = (
            "diff --git a/huge.py b/huge.py\n"
            "new file mode 100644\n"
            "--- /dev/null\n"
            "+++ b/huge.py\n"
            "@@ -0,0 +1,1 @@\n"
            f"+{long_line}\n"
        )
        comparison = make_comparison(diff)
        llm = ScriptedStructuredLLM(
            [
                understanding_for("Reviews an oversized line.", ["huge.py"]),
                findings_response(),
                findings_response(),
                findings_response(),
                final_for("Huge line reviewed without truncation."),
            ]
        )
        with self.assertLogs("reviewguard.agents.graph", level="INFO"):
            review = run_review(
                comparison,
                settings=chunk_settings(chunk_chars=120, overlap=0),
                llm=llm,
                source=StaticReader(["huge.py"]),
                model="fake-model",
            )

        self.assertTrue(review.complete)
        self.assertEqual(review.review_status, ReviewStatus.COMPLETE)
        self.assertEqual(len(review.chunks), 1)
        chunk = review.chunks[0]
        self.assertEqual(chunk.status, ChunkStatus.COMPLETED)
        self.assertEqual(chunk.files, ["huge.py"])
        self.assertFalse(chunk.truncated)
        self.assertGreater(chunk.char_count, 120)
        self.assertIn("exceeded the configured budget", chunk.detail)
        self.assertIn(long_line, llm.calls[0]["prompt"])
        self.assertNotIn("diff truncated", llm.calls[0]["prompt"])
        self.assertTrue(any("larger than the configured chunk budget" in item for item in review.limitations))
        self.assertTrue(any("without truncating any line" in item for item in review.limitations))

    def test_retry_recovers_failed_attempt_in_same_chunk(self) -> None:
        comparison = make_comparison(added_file_diff("app.py", 8))
        finding = security_finding("app.py", 4, title="Retry-recognised issue")
        first_attempt = [
            understanding_for("First attempt understanding.", ["app.py"]),
            LLMResponseError("temporary security failure"),
            findings_response(),
            findings_response(),
            final_for("Partial result before retry."),
        ]
        second_attempt = chunk_script(
            file="app.py",
            purpose="Second attempt understanding.",
            summary="Recovered on retry.",
            security=[finding],
        )
        llm = ScriptedStructuredLLM(first_attempt + second_attempt)
        with self.assertLogs("reviewguard.agents.graph", level="WARNING") as logs:
            review = run_review(
                comparison,
                settings=chunk_settings(chunk_chars=600, overlap=60, retries=1),
                llm=llm,
                source=StaticReader(["app.py"]),
                model="fake-model",
            )

        self.assertIn("retrying", "\n".join(logs.output).lower())
        self.assertEqual(len(llm.calls), 10)  # first attempt failed, second succeeded
        self.assertEqual(len(review.chunks), 1)
        chunk = review.chunks[0]
        self.assertEqual(chunk.attempts, 2)
        self.assertEqual(chunk.status, ChunkStatus.COMPLETED)
        self.assertEqual(chunk.errors, [])
        self.assertEqual(len(chunk.retry_errors), 1)
        self.assertEqual(chunk.retry_errors[0].agent, "security-review")
        self.assertEqual(chunk.retry_errors[0].error_type, "LLMResponseError")
        self.assertEqual(chunk.finding_count, 1)
        self.assertTrue(review.complete)
        self.assertEqual(review.review_status, ReviewStatus.COMPLETE)
        self.assertEqual(review.failed_agents, [])
        self.assertEqual(review.errors, [])
        self.assertEqual(review.summary, "Recovered on retry.")
        self.assertEqual(len(review.findings), 1)
        self.assertEqual(review.findings[0].title, "Retry-recognised issue")
        self.assertTrue(any("needed 2 attempt(s)" in item for item in review.limitations))
        self.assertTrue(any("recovered errors" in item for item in review.limitations))

    def test_retry_exhaustion_marks_chunk_partial_and_continues(self) -> None:
        comparison = make_comparison(added_file_diff("a.py", 8) + added_file_diff("b.py", 8))

        def partial_attempt(path: str) -> list:
            return [
                understanding_for(f"Understanding {path}.", [path]),
                LLMResponseError("security agent down"),
                findings_response(error_finding(path, 2, title=f"Error issue in {path}")),
                findings_response(),
                final_for(f"Partial summary for {path}.", risks=[f"Partial risk in {path}"]),
            ]

        llm = ScriptedStructuredLLM(
            partial_attempt("a.py")
            + partial_attempt("a.py")
            + chunk_script(
                file="b.py",
                purpose="Understanding b.py.",
                summary="Full summary for b.py.",
                security=[security_finding("b.py", 3, title="Unsafe b.py operation")],
                risks=["Risk in b.py"],
            )
        )
        with self.assertLogs("reviewguard.agents.graph", level="WARNING") as logs:
            review = run_review(
                comparison,
                settings=chunk_settings(chunk_chars=600, overlap=60, retries=1),
                llm=llm,
                source=StaticReader(["a.py", "b.py"]),
                model="fake-model",
            )

        self.assertIn("retrying", "\n".join(logs.output).lower())
        self.assertEqual(len(llm.calls), 15)
        self.assertEqual(len(review.chunks), 2)
        first, second = review.chunks
        self.assertEqual(first.status, ChunkStatus.PARTIAL)
        self.assertEqual(first.attempts, 2)
        self.assertEqual(len(first.retry_errors), 1)
        self.assertEqual(len(first.errors), 1)
        self.assertEqual(first.errors[0].agent, "security-review")
        self.assertEqual(first.finding_count, 1)
        self.assertEqual(second.status, ChunkStatus.COMPLETED)
        self.assertEqual(second.attempts, 1)
        self.assertEqual(second.finding_count, 1)
        self.assertFalse(review.complete)
        self.assertEqual(review.review_status, ReviewStatus.PARTIAL)
        self.assertEqual(review.failed_agents, ["security-review"])
        self.assertEqual(review.skipped_agents, [])
        self.assertEqual(len(review.errors), 1)
        self.assertTrue(review.summary.startswith("INCOMPLETE REVIEW - these agent(s) failed or were skipped: security-review"))
        self.assertIn("chunk(s) 1 were not fully reviewed", review.summary)
        self.assertIn("Chunk 1: Partial summary for a.py.", review.summary)
        self.assertIn("Chunk 2: Full summary for b.py.", review.summary)
        self.assertEqual(review.key_risks, ["Partial risk in a.py", "Risk in b.py"])
        self.assertTrue(any("Chunk 1 was only partially reviewed" in item for item in review.limitations))
        self.assertTrue(any("security-review" in item for item in review.limitations))
        self.assertTrue(any("Chunk 1 needed 2 attempt(s)" in item for item in review.limitations))
        self.assertEqual(
            [finding.title for finding in review.findings],
            ["Unsafe b.py operation", "Error issue in a.py"],
        )
        self.assertEqual([chunk.finding_count for chunk in review.chunks], [1, 1])

    def test_failed_chunk_produces_no_result_and_next_chunk_still_runs(self) -> None:
        comparison = make_comparison(added_file_diff("a.py", 8) + added_file_diff("b.py", 8))
        llm = ScriptedStructuredLLM(
            [OllamaClientError("Could not connect to Ollama.")]
            + chunk_script(
                file="b.py",
                purpose="Understanding b.py.",
                summary="Reviewed b.py despite earlier failure.",
                security=[security_finding("b.py", 5, title="Issue in b.py")],
            )
        )
        with self.assertLogs("reviewguard.agents.graph", level="INFO"):
            review = run_review(
                comparison,
                settings=chunk_settings(chunk_chars=600, overlap=60, retries=0),
                llm=llm,
                source=StaticReader(["a.py", "b.py"]),
                model="fake-model",
            )

        self.assertEqual(len(llm.calls), 6)  # one fatal call in chunk 1, five in chunk 2
        first, second = review.chunks
        self.assertEqual(first.status, ChunkStatus.FAILED)
        self.assertEqual(first.attempts, 1)
        self.assertEqual(first.finding_count, 0)
        self.assertEqual(first.errors[0].error_type, "OllamaClientError")
        self.assertEqual(
            [run.status for run in first.agent_runs],
            [AgentStatus.FAILED] + [AgentStatus.SKIPPED] * 4,
        )
        self.assertEqual(second.status, ChunkStatus.COMPLETED)
        self.assertEqual(second.attempts, 1)
        self.assertEqual(second.finding_count, 1)
        self.assertFalse(review.complete)
        self.assertEqual(review.review_status, ReviewStatus.PARTIAL)
        self.assertEqual(review.failed_agents, ["change-understanding"])
        self.assertEqual(
            review.skipped_agents,
            ["security-review", "error-handling-review", "test-coverage-review", "final-review"],
        )
        self.assertEqual(len(review.findings), 1)
        self.assertEqual(review.findings[0].title, "Issue in b.py")
        self.assertTrue(review.summary.startswith("INCOMPLETE REVIEW"))
        self.assertIn("Chunk 2: Reviewed b.py despite earlier failure.", review.summary)
        self.assertTrue(any("Chunk 1 failed and produced no useful review result" in item for item in review.limitations))
        self.assertIn("chunk(s) 1 were not fully reviewed", review.summary)
        self.assertEqual(len(review.agent_runs), 10)

    def test_chunks_beyond_max_are_skipped_explicitly(self) -> None:
        paths = ["a.py", "b.py", "c.py"]
        comparison = make_comparison("".join(added_file_diff(path, 8) for path in paths))
        responses: list = []
        for path in paths[:2]:
            responses.extend(
                chunk_script(
                    file=path,
                    purpose=f"Review {path}.",
                    summary=f"Reviewed {path}.",
                    security=[security_finding(path, 2, title=f"Issue in {path}")],
                )
            )
        llm = ScriptedStructuredLLM(responses)
        with self.assertLogs("reviewguard.agents.graph", level="INFO") as logs:
            review = run_review(
                comparison,
                settings=chunk_settings(chunk_chars=600, overlap=60, max_chunks=2),
                llm=llm,
                source=StaticReader(paths),
                model="fake-model",
            )

        self.assertIn("skipped", "\n".join(logs.output).lower())
        self.assertEqual(len(llm.calls), 10)
        for call in llm.calls:
            self.assertIn("Diff chunk:", call["prompt"])
            path_header = next(
                line for line in call["prompt"].splitlines() if line.startswith("Changed file paths:")
            )
            self.assertNotIn("c.py", path_header)
            if "ANNOTATED DIFF:" in call["prompt"]:
                self.assertNotIn("c.py", call["prompt"].split("ANNOTATED DIFF:", 1)[1])
        self.assertEqual([chunk.status for chunk in review.chunks], [ChunkStatus.COMPLETED, ChunkStatus.COMPLETED, ChunkStatus.SKIPPED])
        self.assertEqual(review.chunks[2].index, 3)
        self.assertEqual(review.chunks[2].files, ["c.py"])
        self.assertEqual(review.chunks[2].attempts, 0)
        self.assertEqual(review.chunks[2].finding_count, 0)
        self.assertEqual(review.chunks[2].agent_runs, [])
        self.assertEqual(review.chunks[2].errors, [])
        self.assertIn("not reviewed", review.chunks[2].detail)
        self.assertFalse(review.complete)
        self.assertEqual(review.review_status, ReviewStatus.PARTIAL)
        self.assertEqual(review.failed_agents, [])
        self.assertEqual(review.skipped_agents, [])
        self.assertTrue(review.summary.startswith("INCOMPLETE REVIEW - chunk(s) 3 were not fully reviewed."))
        self.assertIn("Chunk 1: Reviewed a.py.", review.summary)
        self.assertIn("Chunk 2: Reviewed b.py.", review.summary)
        self.assertNotIn("c.py", review.summary)
        self.assertTrue(any("Chunk 3 was not reviewed because the review limit of 2 chunk(s)" in item for item in review.limitations))
        self.assertEqual([finding.file_path for finding in review.findings], ["a.py", "b.py"])
        self.assertEqual([chunk.finding_count for chunk in review.chunks], [1, 1, 0])

    def test_cross_chunk_duplicate_findings_are_removed(self) -> None:
        comparison = make_comparison(added_file_diff("dup.py", 8))
        duplicate = security_finding("dup.py", 4, title="Shared overlap issue")
        duplicate["description"] = "The same defect is visible in both overlapping chunks."
        responses: list = []
        for chunk_number in (1, 2, 3):
            responses.extend(
                chunk_script(
                    file="dup.py",
                    purpose=f"Chunk {chunk_number} overlap review.",
                    summary=f"Summary {chunk_number}.",
                    security=[duplicate],
                )
            )
        llm = ScriptedStructuredLLM(responses)
        with self.assertLogs("reviewguard.agents.graph", level="INFO"):
            review = run_review(
                comparison,
                settings=chunk_settings(chunk_chars=350, overlap=100),
                llm=llm,
                source=StaticReader(["dup.py"]),
                model="fake-model",
            )

        self.assertEqual(len(llm.calls), 15)
        self.assertEqual(len(review.chunks), 3)
        self.assertTrue(all(chunk.status == ChunkStatus.COMPLETED for chunk in review.chunks))
        self.assertEqual(len(review.findings), 1)
        self.assertEqual(review.findings[0].title, "Shared overlap issue")
        self.assertEqual(review.findings[0].target_line, 4)
        self.assertEqual(review.findings[0].code_evidence, line_content(4, "dup.py"))
        self.assertEqual(review.duplicates_removed, 2)
        self.assertEqual(review.rejected_findings, 0)
        self.assertTrue(review.complete)
        self.assertEqual(review.review_status, ReviewStatus.COMPLETE)
        self.assertEqual(review.limitations, [])
        self.assertEqual([chunk.finding_count for chunk in review.chunks], [1, 0, 0])
        self.assertEqual([chunk.duplicates_removed for chunk in review.chunks], [0, 1, 1])

    def test_all_chunks_failing_marks_review_failed(self) -> None:
        comparison = make_comparison(added_file_diff("a.py", 8) + added_file_diff("b.py", 8))
        llm = ScriptedStructuredLLM(
            [
                OllamaClientError("Ollama is not running."),
                OllamaClientError("Ollama is not running."),
            ]
        )
        with self.assertLogs("reviewguard.agents.graph", level="INFO"):
            review = run_review(
                comparison,
                settings=chunk_settings(chunk_chars=600, overlap=60, retries=0),
                llm=llm,
                source=StaticReader(["a.py", "b.py"]),
                model="fake-model",
            )

        self.assertEqual(len(llm.calls), 2)
        self.assertFalse(review.complete)
        self.assertEqual(review.review_status, ReviewStatus.FAILED)
        self.assertEqual([chunk.status for chunk in review.chunks], [ChunkStatus.FAILED, ChunkStatus.FAILED])
        self.assertEqual([chunk.finding_count for chunk in review.chunks], [0, 0])
        self.assertEqual(review.findings, [])
        self.assertEqual(len(review.errors), 2)
        self.assertTrue(review.summary.startswith("INCOMPLETE REVIEW - Ollama could not complete the review"))
        self.assertIn("0 finding(s) from chunks that ran are shown", review.summary)
        self.assertTrue(any("Chunk 1 failed" in item for item in review.limitations))
        self.assertTrue(any("Chunk 2 failed" in item for item in review.limitations))

    def test_base_side_line_and_evidence_survive_chunk_boundaries(self) -> None:
        source_lines = [
            f"    value_{index} = compute({index}, 'service.py')" for index in range(1, 16)
        ]
        hunk_lines: list[str] = []
        for index, line in enumerate(source_lines, start=1):
            if index == 6:
                hunk_lines.append("-    old_call(user_input)  # removed when fixing the bug")
                hunk_lines.append("+    new_call(user_input, checked=True)")
                hunk_lines.append("+    log_call(user_input)")
            else:
                hunk_lines.append(" " + line)
        diff = (
            "diff --git a/service.py b/service.py\n"
            "--- a/service.py\n"
            "+++ b/service.py\n"
            "@@ -1,15 +1,16 @@\n"
            + "\n".join(hunk_lines)
            + "\n"
        )
        comparison = make_comparison(diff)
        plan = plan_diff_chunks(comparison.analysis, max_chunk_chars=300, overlap_chars=80)
        self.assertGreater(plan.chunk_count, 2)
        removed_text = "old_call(user_input)  # removed when fixing the bug"
        chunk_finding = finding_dict(
            title="Removed line accepted unchecked input",
            description="The removed line called old_call with unvalidated user input.",
            file_path="service.py",
            side="base",
            line=6,
            code_evidence=removed_text,
            category="Security",
            severity="high",
            confidence=0.8,
            certainty="confirmed",
        )
        responses: list = []
        chunks_with_removed_line = 0
        for chunk in plan.chunks:
            contains_removed = any(
                line.kind == "removed" and line.old_line == 6
                for file_diff in chunk.analysis.files
                for hunk in file_diff.hunks
                for line in hunk.lines
            )
            if contains_removed:
                chunks_with_removed_line += 1
            responses.extend(
                chunk_script(
                    file="service.py",
                    purpose=f"Review chunk {chunk.index} of service.py.",
                    summary=f"Reviewed chunk {chunk.index}.",
                    security=[chunk_finding] if contains_removed else [],
                )
            )
        self.assertEqual(chunks_with_removed_line, 2)  # overlap puts the line in two chunks

        llm = ScriptedStructuredLLM(responses)
        with self.assertLogs("reviewguard.agents.graph", level="INFO"):
            review = run_review(
                comparison,
                settings=chunk_settings(chunk_chars=300, overlap=80, retries=0),
                llm=llm,
                source=StaticReader(["service.py"]),
                model="fake-model",
            )

        self.assertEqual(len(llm.calls), plan.chunk_count * 5)
        self.assertTrue(review.complete)
        self.assertEqual(review.review_status, ReviewStatus.COMPLETE)
        self.assertEqual(len(review.findings), 1)
        finding = review.findings[0]
        self.assertEqual(finding.file_path, "service.py")
        self.assertEqual(finding.side, LineSide.BASE)
        self.assertEqual(finding.base_line, 6)
        self.assertIsNone(finding.target_line)
        self.assertEqual(finding.code_evidence, removed_text)
        self.assertEqual(review.duplicates_removed, 1)
        self.assertEqual(review.rejected_findings, 0)
        self.assertEqual(review.limitations, [])

    def test_empty_diff_status_is_empty_with_no_chunks(self) -> None:
        llm = ScriptedStructuredLLM([])
        with self.assertLogs("reviewguard.agents.graph", level="INFO"):
            review = run_review(
                make_comparison(""),
                settings=chunk_settings(),
                llm=llm,
                source=ExplodingReader(),
                model="fake-model",
            )

        self.assertTrue(review.empty_diff)
        self.assertTrue(review.complete)
        self.assertEqual(review.review_status, ReviewStatus.EMPTY)
        self.assertEqual(review.chunks, [])
        self.assertEqual(review.findings, [])
        self.assertEqual(llm.calls, [])


if __name__ == "__main__":
    unittest.main()
