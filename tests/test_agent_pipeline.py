"""LangGraph pipeline tests for the Phase 3 multi-agent review (no live model needed)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from reviewguard.agents.graph import AGENT_NAMES, ReviewPipeline, build_review_graph, run_review
from reviewguard.agents.llm import LLMResponseError
from reviewguard.agents.schemas import AgentStatus, Certainty, FindingCategory, Severity
from reviewguard.agents.context import build_review_context
from reviewguard.config import Settings
from reviewguard.ollama_client import OllamaClientError, OllamaConnectionError
from tests.agent_test_helpers import (
    ScriptedStructuredLLM,
    finding_dict,
    findings_response,
    make_comparison,
    understanding_response,
)


class FakeFileReader:
    """In-memory read-only repository source for test inspection."""

    def __init__(self, files: dict[str, str]) -> None:
        self.files = files
        self.list_calls: list[str] = []
        self.read_calls: list[tuple[str, str]] = []

    def list_files(self, ref: str) -> list[str]:
        self.list_calls.append(ref)
        return list(self.files)

    def read_file(self, path: str, ref: str) -> str | None:
        self.read_calls.append((path, ref))
        return self.files.get(path)


class ExplodingReader:
    """Source that must not be touched (used for the empty-diff short circuit)."""

    def list_files(self, ref: str):
        raise AssertionError("list_files must not be called for an empty diff")

    def read_file(self, path: str, ref: str):
        raise AssertionError("read_file must not be called for an empty diff")


SECURITY_FINDING = finding_dict(
    file_path="app.py",
    side="target",
    line=7,
    code_evidence="return os.system(command)",
    category="Security",
    severity="high",
    confidence=0.85,
    certainty="confirmed",
    title="User input reaches os.system",
    recommended_fix="Use subprocess.run with a list of arguments and shell=False.",
)

ERROR_FINDING = finding_dict(
    file_path="helpers.py",
    side="target",
    line=6,
    code_evidence="return a / b",
    category="Error Handling",
    severity="medium",
    confidence=0.6,
    certainty="potential",
    title="divide() does not handle b == 0",
    recommended_fix="Check b == 0 and raise a clear ValueError.",
)

TEST_FINDING = finding_dict(
    file_path="new_module.py",
    side="target",
    line=1,
    code_evidence='API_KEY = "secret"',
    category="Missing Tests",
    severity="low",
    confidence=0.5,
    certainty="confirmed",
    title="No test covers the new module constant",
    recommended_fix="Add a test that imports new_module.",
)


def default_reader() -> FakeFileReader:
    return FakeFileReader(
        {
            "app.py": "import os\n\ndef run(user_input):\n    return os.system(command)\n",
            "helpers.py": "def add(a, b):\n    return a + b\n\n\ndef divide(a, b):\n    return a / b\n",
            "new_module.py": 'API_KEY = "secret"\nprint(API_KEY)\n',
            "tests/test_new_module.py": "import new_module\n\ndef test_key():\n    assert new_module.API_KEY\n",
            "tests/test_app.py": "def test_run():\n    assert True\n",
        }
    )


def pipeline_llm(*, security=None, error=None, tests=None, final=None, understanding=None, extra_after_security=None):
    return ScriptedStructuredLLM(
        [
            understanding_response() if understanding is None else understanding,
            findings_response(*(security if security is not None else [SECURITY_FINDING])),
            findings_response(*(error if error is not None else [ERROR_FINDING])),
            findings_response(*(tests if tests is not None else [TEST_FINDING])),
            final
            if final is not None
            else {
                "summary": "The change validates input, adds helpers and adds a module.",
                "key_risks": ["Shell command uses user input"],
                "recommendations": ["Use subprocess with shell=False"],
                "assessments": [],
            },
        ]
    )


class GraphStructureTests(unittest.TestCase):
    def test_graph_contains_all_five_agents_in_order(self) -> None:
        context = build_review_context(make_comparison())
        pipeline = ReviewPipeline.with_llm(context, ScriptedStructuredLLM([]))
        graph = build_review_graph(pipeline).get_graph()

        self.assertEqual(
            sorted(node for node in graph.nodes if not node.startswith("__")),
            sorted(
                [
                    "change_understanding",
                    "security_review",
                    "error_handling_review",
                    "test_coverage_review",
                    "final_review",
                ]
            ),
        )
        edges = {(edge.source, edge.target) for edge in graph.edges}
        self.assertEqual(
            edges,
            {
                ("__start__", "change_understanding"),
                ("change_understanding", "security_review"),
                ("security_review", "error_handling_review"),
                ("error_handling_review", "test_coverage_review"),
                ("test_coverage_review", "final_review"),
                ("final_review", "__end__"),
            },
        )

    def test_agent_names_constant(self) -> None:
        self.assertEqual(
            AGENT_NAMES,
            (
                "change-understanding",
                "security-review",
                "error-handling-review",
                "test-coverage-review",
                "final-review",
            ),
        )


class CompleteReviewTests(unittest.TestCase):
    def test_full_mocked_pipeline_produces_complete_structured_review(self) -> None:
        llm = ScriptedStructuredLLM(
            [
                understanding_response(),
                findings_response(SECURITY_FINDING),
                findings_response(ERROR_FINDING),
                findings_response(TEST_FINDING),
                {
                    "summary": "The change validates input, adds helpers and adds a module.",
                    "key_risks": ["Shell command uses user input"],
                    "recommendations": ["Use subprocess with shell=False"],
                    "assessments": [
                        {
                            "finding_id": "F-01",
                            "severity": "high",
                            "confidence": 0.95,
                            "certainty": "potential",
                            "reason": "Downgrade: user input may be sanitised elsewhere.",
                        },
                        {
                            "finding_id": "F-02",
                            "severity": "medium",
                            "confidence": 0.75,
                            "certainty": "confirmed",  # must NOT be upgraded
                            "reason": "Tried to upgrade a potential risk.",
                        },
                        {
                            "finding_id": "F-99",
                            "severity": "critical",
                            "confidence": 0.99,
                            "certainty": "confirmed",
                            "reason": "Unknown ID must be ignored.",
                        },
                    ],
                },
            ]
        )
        reader = default_reader()

        with self.assertLogs("reviewguard.agents.graph", level="INFO"):
            review = run_review(make_comparison(), llm=llm, source=reader, model="fake-model")

        # Call order and agent prompts.
        self.assertEqual(
            [call["agent_name"] for call in llm.calls],
            list(AGENT_NAMES),
        )
        coverage_prompt = llm.calls[3]["prompt"]
        self.assertIn("tests/test_new_module.py", coverage_prompt)
        self.assertIn("def test_key():", coverage_prompt)
        self.assertIn("tests/test_app.py", coverage_prompt)  # related to app.py
        final_prompt = llm.calls[4]["prompt"]
        self.assertIn("F-01 | Security", final_prompt)
        self.assertIn("F-02 | Error Handling", final_prompt)
        self.assertIn("F-03 | Missing Tests", final_prompt)
        self.assertIn("FAILED AGENTS: none", final_prompt)

        # Result metadata.
        self.assertTrue(review.complete)
        self.assertFalse(review.empty_diff)
        self.assertEqual(review.failed_agents, [])
        self.assertEqual(review.skipped_agents, [])
        self.assertEqual(review.errors, [])
        self.assertEqual(review.model, "fake-model")
        self.assertEqual(review.base_sha, "a" * 40)
        self.assertEqual(review.target_sha, "b" * 40)
        self.assertEqual(
            [run.agent for run in review.agent_runs],
            list(AGENT_NAMES),
        )
        self.assertTrue(all(run.status == AgentStatus.COMPLETED for run in review.agent_runs))
        self.assertTrue(all(run.duration_seconds >= 0 for run in review.agent_runs))
        self.assertEqual(review.summary, "The change validates input, adds helpers and adds a module.")
        self.assertEqual(review.key_risks, ["Shell command uses user input"])
        self.assertEqual(review.recommendations, ["Use subprocess with shell=False"])
        self.assertEqual(review.inspected_test_files, ["tests/test_app.py", "tests/test_new_module.py"])
        self.assertTrue(review.test_inspection_complete)
        self.assertEqual(reader.list_calls, [make_comparison().target.sha])

        # Findings: sorted by severity, assessed, validated.
        self.assertEqual([finding.id for finding in review.findings], ["F-01", "F-02", "F-03"])
        security = review.findings[0]
        self.assertEqual(security.category, FindingCategory.SECURITY)
        self.assertEqual(security.file_path, "app.py")
        self.assertEqual(security.target_line, 7)
        self.assertIsNone(security.base_line)
        self.assertEqual(security.code_evidence, "return os.system(command)")
        self.assertEqual(security.confidence, 0.95)
        self.assertEqual(security.certainty, Certainty.POTENTIAL)  # downgraded by final review
        self.assertEqual(security.source_agent, "security-review")
        self.assertEqual(security.recommended_fix, "Use subprocess.run with a list of arguments and shell=False.")

        error = review.findings[1]
        self.assertEqual(error.category, FindingCategory.ERROR_HANDLING)
        self.assertEqual(error.file_path, "helpers.py")
        self.assertEqual(error.target_line, 6)
        self.assertEqual(error.confidence, 0.75)
        self.assertEqual(error.certainty, Certainty.POTENTIAL)  # upgrade attempt ignored
        self.assertEqual(error.source_agent, "error-handling-review")

        tests = review.findings[2]
        self.assertEqual(tests.category, FindingCategory.MISSING_TESTS)
        self.assertEqual(tests.file_path, "new_module.py")
        self.assertEqual(tests.target_line, 1)
        self.assertEqual(tests.certainty, Certainty.CONFIRMED)
        self.assertEqual(tests.source_agent, "test-coverage-review")

        self.assertEqual(
            review.category_counts,
            {"Bugs": 0, "Security": 1, "Error Handling": 1, "Missing Tests": 1, "General Suggestions": 0},
        )
        self.assertEqual(review.finding_count, 3)
        self.assertEqual(review.rejected_findings, 0)
        self.assertEqual(review.duplicates_removed, 0)
        self.assertEqual(review.limitations, [])
        self.assertIsNotNone(review.understanding)
        assert review.understanding is not None
        self.assertEqual(review.understanding.purpose, "Validate user input before running a shell command and add helper functions.")
        self.assertEqual(len(review.understanding.file_summaries), 4)

    def test_final_assessment_can_raise_severity_and_resorts_findings(self) -> None:
        llm = pipeline_llm(
            understanding=understanding_response(file_summaries=[]),
            security=[],
            error=[ERROR_FINDING],
            tests=[TEST_FINDING],
            final={
                "summary": "Summary",
                "assessments": [
                    {"finding_id": "F-02", "severity": "critical", "confidence": 0.99, "certainty": None}
                ],
            },
        )
        review = run_review(make_comparison(), llm=llm, source=default_reader(), model="fake")

        self.assertTrue(review.complete)
        # Before the final review: error finding (medium) = F-01, test finding (low) = F-02.
        # The assessment raises F-02 to critical, so it moves to the top and is re-numbered F-01.
        self.assertEqual([finding.title for finding in review.findings], [TEST_FINDING["title"], ERROR_FINDING["title"]])
        self.assertEqual([finding.id for finding in review.findings], ["F-01", "F-02"])
        self.assertEqual(review.findings[0].severity, Severity.CRITICAL)
        self.assertEqual(review.findings[0].confidence, 0.99)
        self.assertEqual(review.findings[0].certainty, Certainty.CONFIRMED)  # None keeps certainty
        self.assertEqual(review.findings[0].source_agent, "test-coverage-review")
        self.assertEqual(review.findings[1].severity, Severity.MEDIUM)

    def test_rejected_and_duplicate_findings_are_reported(self) -> None:
        duplicate_of_security = finding_dict(
            file_path="app.py",
            side="target",
            line=7,
            code_evidence="return os.system(command)",
            category="Security",
            severity="low",
            confidence=0.4,
            title="User input reaches os.system",
        )
        invented = finding_dict(file_path="ghost.py", line=3, code_evidence="eval(x)", title="Invented issue")
        llm = pipeline_llm(security=[SECURITY_FINDING, invented], error=[duplicate_of_security], tests=[])
        with self.assertLogs("reviewguard.agents.graph", level="INFO"):
            with self.assertLogs("reviewguard.agents.base", level="WARNING"):
                review = run_review(make_comparison(), llm=llm, source=default_reader(), model="fake")

        self.assertTrue(review.complete)  # rejected findings are not agent failures
        self.assertEqual(review.finding_count, 1)
        self.assertEqual(review.findings[0].severity, Severity.HIGH)  # more severe duplicate kept
        self.assertEqual(review.findings[0].source_agent, "security-review")
        self.assertEqual(review.rejected_findings, 1)
        self.assertEqual(review.duplicates_removed, 1)
        self.assertTrue(any("1 model-reported finding(s) were rejected" in item for item in review.limitations))
        self.assertIn("1 duplicate finding(s) were removed", llm.calls[4]["prompt"])

    def test_findings_can_point_at_every_changed_file_including_deleted_lines(self) -> None:
        findings = [
            # Deleted file: base side line 2.
            finding_dict(
                file_path="old_notes.txt",
                side="base",
                line=2,
                code_evidence="line two",
                category="General Suggestions",
                severity="low",
                title="Old note removed",
            ),
            # Context line (both sides) in a modified file.
            finding_dict(
                file_path="app.py",
                side="target",
                line=3,
                code_evidence="def run(user_input):",
                category="Security",
                severity="info",
                title="Function name is vague",
            ),
            # Renamed file: new path target line 6.
            finding_dict(
                file_path="helpers.py",
                side="target",
                line=6,
                code_evidence="return a / b",
                category="Error Handling",
                severity="high",
                title="Unchecked division",
            ),
            # Added file: target line 2.
            finding_dict(
                file_path="new_module.py",
                side="target",
                line=2,
                code_evidence="print(API_KEY)",
                category="Security",
                severity="medium",
                title="Secret printed to stdout",
            ),
        ]
        llm = pipeline_llm(security=[findings[1], findings[3]], error=[findings[2]], tests=[findings[0]])
        review = run_review(make_comparison(), llm=llm, source=default_reader(), model="fake")

        self.assertTrue(review.complete)
        by_file = {finding.file_path: finding for finding in review.findings}
        self.assertEqual(set(by_file), {"app.py", "helpers.py", "new_module.py", "old_notes.txt"})

        deleted = by_file["old_notes.txt"]
        self.assertEqual(deleted.side.value, "base")
        self.assertEqual(deleted.base_line, 2)
        self.assertEqual(deleted.line, 2)
        self.assertIsNone(deleted.target_line)

        context_line = by_file["app.py"]
        self.assertEqual((context_line.base_line, context_line.target_line), (3, 3))
        self.assertEqual(context_line.category, FindingCategory.SECURITY)

        renamed = by_file["helpers.py"]
        self.assertEqual((renamed.base_line, renamed.target_line), (None, 6))

        added = by_file["new_module.py"]
        self.assertEqual((added.base_line, added.target_line), (None, 2))

        # Every prompt saw all four changed files.
        for call in llm.calls[:3]:
            for path in ("app.py", "helpers.py", "new_module.py", "old_notes.txt"):
                self.assertIn(path, call["prompt"])

    def test_change_understanding_risk_findings_flow_into_final_review(self) -> None:
        risk = finding_dict(
            file_path="helpers.py",
            side="target",
            line=6,
            code_evidence="return a / b",
            category="Bugs",
            severity="medium",
            confidence=0.7,
            certainty="potential",
            title="Possible division by zero",
        )
        llm = pipeline_llm(
            understanding=understanding_response(risk_findings=[risk]),
            security=[],
            error=[],
            tests=[],
        )
        review = run_review(make_comparison(), llm=llm, source=default_reader(), model="fake")

        self.assertTrue(review.complete)
        self.assertEqual(review.finding_count, 1)
        finding = review.findings[0]
        self.assertEqual(finding.category, FindingCategory.BUGS)
        self.assertEqual(finding.source_agent, "change-understanding")
        self.assertEqual(finding.target_line, 6)
        self.assertIn("Bugs", final_prompt := llm.calls[4]["prompt"])
        self.assertIn("F-01 | Bugs", final_prompt)

    def test_understanding_prompt_includes_prior_change_understanding_for_later_agents(self) -> None:
        llm = pipeline_llm(security=[], error=[], tests=[])
        run_review(make_comparison(), llm=llm, source=default_reader(), model="fake")
        for call in llm.calls[1:4]:
            self.assertIn("CHANGE UNDERSTANDING FROM THE PREVIOUS AGENT", call["prompt"])
            self.assertIn("Validate user input before running a shell command", call["prompt"])

    def test_model_resolution_prefers_explicit_model_and_settings(self) -> None:
        comparison = make_comparison()
        review_explicit = run_review(
            comparison, llm=pipeline_llm(), source=default_reader(), model="explicit-model"
        )
        self.assertEqual(review_explicit.model, "explicit-model")

        settings = Settings(
            app_env="testing",
            log_level="INFO",
            log_dir=Path(tempfile.gettempdir()) / "reviewguard-test-logs",
            ollama_host="http://localhost:11434",
            ollama_model="gemma3:1b",
            ollama_timeout=5.0,
        )
        review_settings = run_review(comparison, llm=pipeline_llm(), source=default_reader(), settings=settings)
        self.assertEqual(review_settings.model, "gemma3:1b")


class _FakeOllamaClient:
    """Mimics OllamaClient.generate with scripted JSON answers."""

    def __init__(self, answers: list[str], model: str = "llama3.2:1b") -> None:
        self.answers = list(answers)
        self.model = model
        self.calls: list[dict] = []

    def generate(self, prompt, *, system=None, model=None, fmt=None, timeout=None, options=None):
        self.calls.append({"prompt": prompt, "system": system, "model": model, "fmt": fmt, "options": options})
        item = self.answers[min(len(self.calls) - 1, len(self.answers) - 1)]
        if isinstance(item, BaseException):
            raise item
        return item


class OllamaIntegrationTests(unittest.TestCase):
    def test_run_review_uses_structured_llm_over_client_generate(self) -> None:
        answers = [
            json.dumps(understanding_response()),
            json.dumps(findings_response(SECURITY_FINDING)),
            json.dumps(findings_response(ERROR_FINDING)),
            json.dumps(findings_response(TEST_FINDING)),
            json.dumps({"summary": "Done via fake Ollama client.", "assessments": []}),
        ]
        client = _FakeOllamaClient(answers, model="qwen2.5:1.5b")

        with self.assertLogs("reviewguard.agents.graph", level="INFO"):
            review = run_review(make_comparison(), client=client, source=default_reader())  # type: ignore[arg-type]

        self.assertTrue(review.complete)
        self.assertEqual(review.model, "qwen2.5:1.5b")
        self.assertEqual(len(client.calls), 5)
        self.assertTrue(all(call["fmt"] == "json" for call in client.calls))
        self.assertTrue(all(call["system"] for call in client.calls))
        for call in client.calls:
            self.assertIn("Rules:", call["prompt"] + call["system"])
        self.assertEqual(review.finding_count, 3)

    def test_malformed_model_answer_is_retried_once_then_succeeds(self) -> None:
        answers = [
            json.dumps(understanding_response()),
            "not valid json at all",
            json.dumps(findings_response(SECURITY_FINDING)),
            json.dumps(findings_response(ERROR_FINDING)),
            json.dumps(findings_response(TEST_FINDING)),
            json.dumps({"summary": "Recovered after retry.", "assessments": []}),
        ]
        client = _FakeOllamaClient(answers)

        with self.assertLogs("reviewguard.agents.llm", level="WARNING"):
            with self.assertLogs("reviewguard.agents.graph", level="INFO"):
                review = run_review(make_comparison(), client=client, source=default_reader())  # type: ignore[arg-type]

        self.assertTrue(review.complete)
        self.assertEqual(len(client.calls), 6)  # security agent was asked twice
        self.assertIn("YOUR PREVIOUS REPLY WAS REJECTED", client.calls[2]["prompt"])
        self.assertEqual(review.finding_count, 3)

    def test_persistently_malformed_answer_fails_only_that_agent(self) -> None:
        answers = [
            json.dumps(understanding_response()),
            "broken",
            "still broken",
            json.dumps(findings_response(ERROR_FINDING)),
            json.dumps(findings_response(TEST_FINDING)),
            json.dumps({"summary": "Security agent failed.", "assessments": []}),
        ]
        client = _FakeOllamaClient(answers)

        with self.assertLogs("reviewguard.agents.llm", level="WARNING"):
            with self.assertLogs("reviewguard.agents.graph", level="WARNING") as graph_logs:
                review = run_review(make_comparison(), client=client, source=default_reader())  # type: ignore[arg-type]

        self.assertFalse(review.complete)
        self.assertEqual(review.failed_agents, ["security-review"])
        self.assertEqual(review.skipped_agents, [])
        self.assertEqual(len(review.errors), 1)
        self.assertEqual(review.errors[0].agent, "security-review")
        self.assertEqual(review.errors[0].error_type, "LLMResponseError")
        self.assertTrue(review.summary.startswith("INCOMPLETE REVIEW"))
        self.assertIn("security-review", review.summary)
        self.assertEqual(review.finding_count, 2)
        statuses = {run.agent: run.status for run in review.agent_runs}
        self.assertEqual(statuses["security-review"], AgentStatus.FAILED)
        self.assertEqual(statuses["error-handling-review"], AgentStatus.COMPLETED)
        self.assertEqual(statuses["final-review"], AgentStatus.COMPLETED)
        self.assertTrue(any("security-review failed" in line for line in graph_logs.output))
        # The final prompt tells the model an agent failed, and the summary warns the user.
        self.assertIn("FAILED AGENTS: security-review", client.calls[-1]["prompt"])
        self.assertTrue(any("security-review" in item for item in review.limitations))


class EmptyDiffTests(unittest.TestCase):
    def test_empty_diff_skips_every_agent_without_calling_the_model(self) -> None:
        llm = ScriptedStructuredLLM([])  # any call would raise AssertionError
        comparison = make_comparison("")

        with self.assertLogs("reviewguard.agents.graph", level="INFO"):
            review = run_review(comparison, llm=llm, source=ExplodingReader(), model="fake-model")

        self.assertTrue(review.empty_diff)
        self.assertTrue(review.complete)
        self.assertEqual(review.findings, [])
        self.assertEqual(review.failed_agents, [])
        self.assertEqual(review.skipped_agents, list(AGENT_NAMES))
        self.assertEqual(llm.calls, [])
        self.assertEqual(
            [run.status for run in review.agent_runs],
            [AgentStatus.SKIPPED] * 5,
        )
        self.assertTrue(all("diff is empty" in run.detail for run in review.agent_runs))
        self.assertIn("No changes were found", review.summary)
        self.assertIn("nothing to review", review.summary)
        self.assertEqual(review.limitations, [])
        self.assertIsNone(review.understanding)
        self.assertEqual(review.model, "fake-model")
        self.assertTrue(review.test_inspection_complete)
        self.assertEqual(review.category_counts, {"Bugs": 0, "Security": 0, "Error Handling": 0, "Missing Tests": 0, "General Suggestions": 0})

    def test_empty_diff_does_not_require_an_llm_answer(self) -> None:
        client = _FakeOllamaClient([], model="some-model")
        review = run_review(make_comparison(""), client=client, source=ExplodingReader())  # type: ignore[arg-type]
        self.assertTrue(review.complete)
        self.assertTrue(review.empty_diff)
        self.assertEqual(client.calls, [])
        self.assertEqual(review.model, "some-model")


class AgentFailureTests(unittest.TestCase):
    def test_other_agents_continue_when_one_agent_fails(self) -> None:
        llm = ScriptedStructuredLLM(
            [
                understanding_response(),
                LLMResponseError("security-review did not return valid JSON: oops", raw_response="oops"),
                findings_response(ERROR_FINDING),
                findings_response(TEST_FINDING),
                {
                    "summary": "Everything except security was reviewed.",
                    "key_risks": [],
                    "recommendations": [],
                    "assessments": [],
                },
            ]
        )
        with self.assertLogs("reviewguard.agents.graph", level="WARNING") as logs:
            review = run_review(make_comparison(), llm=llm, source=default_reader(), model="fake")

        self.assertFalse(review.complete)
        self.assertEqual(review.failed_agents, ["security-review"])
        self.assertEqual(review.skipped_agents, [])
        self.assertEqual(
            [run.agent for run in review.agent_runs],
            list(AGENT_NAMES),
        )
        self.assertEqual(
            [run.status for run in review.agent_runs],
            [
                AgentStatus.COMPLETED,
                AgentStatus.FAILED,
                AgentStatus.COMPLETED,
                AgentStatus.COMPLETED,
                AgentStatus.COMPLETED,
            ],
        )
        failed_run = review.agent_runs[1]
        self.assertIn("LLMResponseError", failed_run.detail)
        self.assertEqual(review.errors[0].agent, "security-review")
        self.assertEqual(review.errors[0].error_type, "LLMResponseError")
        self.assertIn("oops", review.errors[0].message)
        self.assertTrue(review.summary.startswith("INCOMPLETE REVIEW - these agent(s) failed or were skipped: security-review."))
        self.assertIn("Everything except security was reviewed.", review.summary)
        self.assertTrue(any("Review is incomplete" in item and "security-review" in item for item in review.limitations))
        self.assertEqual(review.finding_count, 2)
        self.assertEqual([finding.category for finding in review.findings], [FindingCategory.ERROR_HANDLING, FindingCategory.MISSING_TESTS])
        self.assertIn("FAILED AGENTS: security-review", llm.calls[4]["prompt"])
        self.assertTrue(any("security-review failed" in line for line in logs.output))

    def test_unexpected_exception_in_an_agent_is_contained(self) -> None:
        class Boom(Exception):
            pass

        llm = ScriptedStructuredLLM(
            [
                understanding_response(),
                Boom("something unexpected"),
                findings_response(ERROR_FINDING),
                findings_response(TEST_FINDING),
                {"summary": "Partial review.", "assessments": []},
            ]
        )
        with self.assertLogs("reviewguard.agents.graph", level="ERROR"):
            review = run_review(make_comparison(), llm=llm, source=default_reader(), model="fake")

        self.assertFalse(review.complete)
        self.assertEqual(review.failed_agents, ["security-review"])
        self.assertEqual(review.errors[0].error_type, "Boom")
        self.assertEqual(review.errors[0].message, "something unexpected")
        self.assertTrue(review.summary.startswith("INCOMPLETE REVIEW"))
        self.assertEqual(review.finding_count, 2)

    def test_change_understanding_failure_does_not_stop_specialists(self) -> None:
        llm = ScriptedStructuredLLM(
            [
                ValueError("could not understand"),
                findings_response(SECURITY_FINDING),
                findings_response(ERROR_FINDING),
                findings_response(TEST_FINDING),
                {"summary": "Specialists reviewed without a change summary.", "assessments": []},
            ]
        )
        with self.assertLogs("reviewguard.agents.graph", level="ERROR"):
            review = run_review(make_comparison(), llm=llm, source=default_reader(), model="fake")

        self.assertFalse(review.complete)
        self.assertEqual(review.failed_agents, ["change-understanding"])
        self.assertIsNone(review.understanding)
        self.assertEqual(review.finding_count, 3)
        self.assertIn("CHANGE UNDERSTANDING: not available", llm.calls[1]["prompt"])
        self.assertIn("FAILED AGENTS: change-understanding", llm.calls[4]["prompt"])

    def test_final_review_failure_keeps_earlier_findings_with_fallback_summary(self) -> None:
        llm = ScriptedStructuredLLM(
            [
                understanding_response(),
                findings_response(SECURITY_FINDING),
                findings_response(ERROR_FINDING),
                findings_response(TEST_FINDING),
                LLMResponseError("final-review failed"),
            ]
        )
        with self.assertLogs("reviewguard.agents.graph", level="WARNING"):
            review = run_review(make_comparison(), llm=llm, source=default_reader(), model="fake")

        self.assertFalse(review.complete)
        self.assertEqual(review.failed_agents, ["final-review"])
        self.assertEqual(review.skipped_agents, [])
        self.assertEqual(review.finding_count, 3)
        self.assertTrue(review.summary.startswith("INCOMPLETE REVIEW - the Final Review Agent failed"))
        self.assertEqual(review.key_risks, [])
        self.assertEqual(review.recommendations, [])
        self.assertEqual(review.errors[0].agent, "final-review")
        self.assertEqual(review.agent_runs[-1].status, AgentStatus.FAILED)
        self.assertTrue(any("final-review" in item for item in review.limitations))


class OllamaFailureTests(unittest.TestCase):
    def test_connection_failure_on_first_agent_skips_the_rest(self) -> None:
        client = _FakeOllamaClient([OllamaConnectionError("Could not connect to http://localhost:11434.")])
        with self.assertLogs("reviewguard.agents.graph", level="INFO"):
            review = run_review(make_comparison(), client=client, source=default_reader())  # type: ignore[arg-type]

        self.assertFalse(review.complete)
        self.assertFalse(review.empty_diff)
        self.assertEqual(len(client.calls), 1)  # no further model calls after Ollama was unreachable
        self.assertEqual(review.failed_agents, ["change-understanding"])
        self.assertEqual(
            review.skipped_agents,
            ["security-review", "error-handling-review", "test-coverage-review", "final-review"],
        )
        self.assertEqual(
            [run.status for run in review.agent_runs],
            [AgentStatus.FAILED] + [AgentStatus.SKIPPED] * 4,
        )
        self.assertEqual(review.errors[0].error_type, "OllamaConnectionError")
        self.assertIn("OllamaConnectionError", review.agent_runs[0].detail)
        self.assertIn("skipped", review.agent_runs[1].detail.lower())
        self.assertTrue(review.summary.startswith("INCOMPLETE REVIEW - Ollama could not complete the review"))
        self.assertIn("Could not connect", review.summary)
        self.assertEqual(review.findings, [])
        self.assertTrue(any("change-understanding" in item for item in review.limitations))
        self.assertTrue(any("skipped" in item for item in review.limitations))

    def test_connection_failure_mid_review_keeps_earlier_findings(self) -> None:
        risk = finding_dict(
            file_path="helpers.py",
            side="target",
            line=6,
            code_evidence="return a / b",
            category="Bugs",
            severity="medium",
            confidence=0.7,
            certainty="potential",
            title="Possible division by zero",
        )
        llm = ScriptedStructuredLLM(
            [
                understanding_response(risk_findings=[risk]),
                OllamaClientError("Ollama returned HTTP 404 for model 'missing:1b'."),
            ]
        )
        with self.assertLogs("reviewguard.agents.graph", level="INFO"):
            review = run_review(make_comparison(), llm=llm, source=default_reader(), model="missing:1b")

        self.assertFalse(review.complete)
        self.assertEqual(len(llm.calls), 2)
        self.assertEqual(review.failed_agents, ["security-review"])
        self.assertEqual(
            review.skipped_agents,
            ["error-handling-review", "test-coverage-review", "final-review"],
        )
        self.assertEqual(review.finding_count, 1)
        self.assertEqual(review.findings[0].category, FindingCategory.BUGS)
        self.assertEqual(review.findings[0].source_agent, "change-understanding")
        self.assertIn("1 finding(s) from earlier agents are shown", review.summary)
        self.assertIn("HTTP 404", review.summary)
        self.assertEqual(review.duplicates_removed, 0)
        self.assertEqual(review.errors[0].error_type, "OllamaClientError")

    def test_timeout_error_is_treated_as_ollama_failure(self) -> None:
        llm = ScriptedStructuredLLM([OllamaClientError("timed out")])
        with self.assertLogs("reviewguard.agents.graph", level="INFO"):
            review = run_review(make_comparison(), llm=llm, source=default_reader(), model="fake")
        self.assertFalse(review.complete)
        self.assertEqual(len(llm.calls), 1)
        self.assertEqual(review.errors[0].message, "timed out")


class TestInspectionAndLimitTests(unittest.TestCase):
    def test_test_coverage_is_downgraded_when_no_repository_reader_is_available(self) -> None:
        llm = pipeline_llm(tests=[TEST_FINDING])
        with self.assertLogs("reviewguard.agents.test_coverage_agent", level="INFO"):
            with self.assertLogs("reviewguard.agents.graph", level="INFO"):
                review = run_review(make_comparison(), llm=llm, source=None, model="fake")

        self.assertTrue(review.complete)  # agents completed; limitation is recorded separately
        self.assertFalse(review.test_inspection_complete)
        self.assertEqual(review.inspected_test_files, [])
        self.assertEqual(review.finding_count, 3)
        tests = next(finding for finding in review.findings if finding.category == FindingCategory.MISSING_TESTS)
        self.assertEqual(tests.certainty, Certainty.POTENTIAL)  # was confirmed in the model answer
        self.assertTrue(any("Test file inspection was incomplete" in item for item in review.limitations))
        coverage_prompt = llm.calls[3]["prompt"]
        self.assertIn("could NOT be inspected", coverage_prompt)
        self.assertIn("TEST INSPECTION: incomplete", llm.calls[4]["prompt"])

    def test_inspection_disabled_explicitly(self) -> None:
        llm = pipeline_llm(tests=[TEST_FINDING])
        with self.assertLogs("reviewguard.agents.test_coverage_agent", level="INFO"):
            with self.assertLogs("reviewguard.agents.graph", level="INFO"):
                review = run_review(
                    make_comparison(), llm=llm, source=default_reader(), model="fake", include_test_inspection=False
                )
        self.assertFalse(review.test_inspection_complete)
        self.assertEqual(review.inspected_test_files, [])
        self.assertTrue(any("disabled" in item for item in review.limitations))
        tests = next(finding for finding in review.findings if finding.category == FindingCategory.MISSING_TESTS)
        self.assertEqual(tests.certainty, Certainty.POTENTIAL)

    def test_message_that_test_file_listing_fails_is_a_limitation_not_a_crash(self) -> None:
        class BrokenReader:
            def list_files(self, ref: str):
                raise RuntimeError("github rate limit exceeded")

            def read_file(self, path: str, ref: str):
                return None

        llm = pipeline_llm(tests=[TEST_FINDING])
        with self.assertLogs("reviewguard.agents.test_inspector", level="WARNING"):
            with self.assertLogs("reviewguard.agents.test_coverage_agent", level="INFO"):
                with self.assertLogs("reviewguard.agents.graph", level="INFO"):
                    review = run_review(make_comparison(), llm=llm, source=BrokenReader(), model="fake")

        self.assertTrue(review.complete)
        self.assertFalse(review.test_inspection_complete)
        self.assertTrue(any("github rate limit exceeded" in item for item in review.limitations))
        tests = next(finding for finding in review.findings if finding.category == FindingCategory.MISSING_TESTS)
        self.assertEqual(tests.certainty, Certainty.POTENTIAL)

    def test_large_diff_is_truncated_and_reported_as_limitation(self) -> None:
        llm = pipeline_llm(security=[], error=[], tests=[])
        with self.assertLogs("reviewguard.agents.graph", level="INFO"):
            review = run_review(
                make_comparison(), llm=llm, source=default_reader(), model="fake", max_diff_chars=250
            )

        self.assertTrue(review.complete)
        self.assertTrue(any("truncated" in item for item in review.limitations))
        self.assertIn("has been truncated", llm.calls[0]["prompt"])
        self.assertIn("diff truncated", llm.calls[0]["prompt"])
        self.assertIn("the diff was truncated", llm.calls[4]["prompt"])


if __name__ == "__main__":
    unittest.main()
