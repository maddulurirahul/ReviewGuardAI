"""Independent tests for each Phase 3 review agent (mocked model answers only)."""

from __future__ import annotations

import unittest

from reviewguard.agents.base import AgentRequest, BaseReviewAgent
from reviewguard.agents.change_understanding import ChangeUnderstandingAgent
from reviewguard.agents.context import TestFileContext, TestInspection, build_review_context
from reviewguard.agents.error_handling_agent import ErrorHandlingReviewAgent
from reviewguard.agents.final_review_agent import FinalReviewAgent
from reviewguard.agents.llm import LLMResponseError, StructuredLLM
from reviewguard.agents.schemas import (
    Certainty,
    ChangeUnderstandingDraft,
    FinalReviewDraft,
    FindingCategory,
    FindingsDraft,
    LineSide,
    ReviewFinding,
    Severity,
)
from reviewguard.agents.security_agent import SecurityReviewAgent
from reviewguard.agents.test_coverage_agent import TestCoverageReviewAgent
from tests.agent_test_helpers import (
    ScriptedStructuredLLM,
    draft,
    final_response,
    finding_dict,
    findings_response,
    make_comparison,
    understanding_response,
)


def make_request(*, complete: bool = True, with_test_file: bool = True) -> AgentRequest:
    context = build_review_context(make_comparison())
    inspected = (
        (
            TestFileContext(
                path="tests/test_app.py",
                content="def test_run():\n    assert run('x') == 0\n",
                line_count=2,
                reason="related to app.py",
            ),
        )
        if with_test_file
        else ()
    )
    inspection = TestInspection(
        complete=complete,
        repository_file_count=5,
        inspected_files=inspected,
        changed_test_files=(),
        source_test_map=(("app.py", ("tests/test_app.py",) if with_test_file else ()),),
        limitations=() if complete else ("Some test files could not be inspected.",),
    )
    return AgentRequest(context=context.with_test_inspection(inspection))


def finding(id_: str, **overrides) -> ReviewFinding:
    data = finding_dict(**overrides)
    data.update(
        {
            "category": overrides.get("category", "Security"),
            "side": "target",
            "line": 5,
            "base_line": None,
            "target_line": 5,
            "source_agent": "test",
            "id": id_,
        }
    )
    return ReviewFinding.model_validate(data)


class AgentInterfaceTests(unittest.TestCase):
    def test_all_agents_are_base_review_agents_with_metadata(self) -> None:
        llm = ScriptedStructuredLLM([])
        agents: list[BaseReviewAgent] = [
            ChangeUnderstandingAgent(llm),
            SecurityReviewAgent(llm),
            ErrorHandlingReviewAgent(llm),
            TestCoverageReviewAgent(llm),
            FinalReviewAgent(llm),
        ]
        names = [agent.name for agent in agents]
        self.assertEqual(
            names,
            [
                "change-understanding",
                "security-review",
                "error-handling-review",
                "test-coverage-review",
                "final-review",
            ],
        )
        self.assertEqual(len(set(names)), 5)
        for agent in agents:
            with self.subTest(agent=agent.name):
                self.assertIsInstance(agent, BaseReviewAgent)
                self.assertTrue(agent.display_name)
                self.assertTrue(agent.description)
                self.assertTrue(callable(agent.run))

    def test_agent_prompts_use_the_structured_generator_with_agent_name(self) -> None:
        llm = ScriptedStructuredLLM([findings_response()])
        SecurityReviewAgent(llm).run(make_request())
        call = llm.calls[0]
        self.assertEqual(call["agent_name"], "security-review")
        self.assertEqual(call["schema"], FindingsDraft)
        self.assertIn("Security Review Agent", call["system"])
        self.assertIn("ANNOTATED DIFF", call["prompt"])


class ChangeUnderstandingAgentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.request = make_request()

    def test_summarises_every_changed_file(self) -> None:
        llm = ScriptedStructuredLLM([understanding_response()])
        result = ChangeUnderstandingAgent(llm).run(self.request)

        self.assertEqual(result.purpose, "Validate user input before running a shell command and add helper functions.")
        self.assertEqual(
            [(summary.file_path, summary.change_type) for summary in result.file_summaries],
            [
                ("app.py", "modified"),
                ("helpers.py", "renamed"),
                ("new_module.py", "added"),
                ("old_notes.txt", "deleted"),
            ],
        )
        self.assertEqual(result.important_changes, ["Input validation added", "divide() helper added"])
        self.assertEqual(result.risky_findings, [])
        self.assertEqual(result.rejected_findings, 0)

        prompt = llm.calls[0]["prompt"]
        self.assertIn("app.py", prompt)
        self.assertIn("helpers.py", prompt)
        self.assertIn("old_notes.txt", prompt)
        self.assertIn("Renamed from utils.py to helpers.py", prompt)
        self.assertIn("=== FILE 4/4: old_notes.txt", prompt)

    def test_file_summaries_for_unknown_files_are_dropped_and_duplicates_merged(self) -> None:
        payload = understanding_response(
            file_summaries=[
                {"file_path": "app.py", "change_type": "added", "summary": "First summary for app."},
                {"file_path": "b/app.py", "change_type": "modified", "summary": "Duplicate for app."},
                {"file_path": "invented.py", "change_type": "added", "summary": "Does not exist."},
                {"file_path": "utils.py", "change_type": "renamed", "summary": "Old path of the renamed file."},
            ]
        )
        llm = ScriptedStructuredLLM([payload])
        with self.assertLogs("reviewguard.agents.change_understanding", level="WARNING") as logs:
            result = ChangeUnderstandingAgent(llm).run(self.request)

        self.assertEqual([summary.file_path for summary in result.file_summaries], ["app.py", "helpers.py"])
        # The real diff status wins over the model's guess.
        self.assertEqual(result.file_summaries[0].change_type, "modified")
        self.assertEqual(result.file_summaries[1].change_type, "renamed")
        self.assertTrue(any("invented.py" in line for line in logs.output))

    def test_risky_findings_are_validated_against_the_diff(self) -> None:
        payload = understanding_response(
            risk_findings=[
                finding_dict(
                    file_path="helpers.py",
                    side="target",
                    line=6,
                    code_evidence="return a / b",
                    category="Bugs",
                    title="Division can raise ZeroDivisionError",
                    certainty="potential",
                ),
                finding_dict(
                    file_path="app.py",
                    line=999,
                    code_evidence="os.system('rm -rf /')",
                    title="Invented risk",
                ),
                finding_dict(
                    file_path="app.py",
                    line=7,
                    code_evidence="return os.system(command)",
                    category="Missing Tests",
                    title="Missing tests for run",
                ),
            ]
        )
        llm = ScriptedStructuredLLM([payload])
        with self.assertLogs("reviewguard.agents.change_understanding", level="WARNING"):
            result = ChangeUnderstandingAgent(llm).run(self.request)

        self.assertEqual(result.rejected_findings, 1)
        self.assertEqual(len(result.risky_findings), 2)
        bug = result.risky_findings[0]
        self.assertEqual(bug.file_path, "helpers.py")
        self.assertEqual(bug.target_line, 6)
        self.assertEqual(bug.category, FindingCategory.BUGS)
        self.assertEqual(bug.source_agent, "change-understanding")
        # This agent never inspects tests, so it cannot claim missing tests.
        missing_tests = result.risky_findings[1]
        self.assertEqual(missing_tests.category, FindingCategory.GENERAL_SUGGESTIONS)
        self.assertEqual(missing_tests.source_agent, "change-understanding")

    def test_invalid_model_response_raises(self) -> None:
        llm = StructuredLLM(_BadTextClient(), max_attempts=1)
        with self.assertLogs("reviewguard.agents.llm", level="WARNING"):
            with self.assertRaises(LLMResponseError):
                ChangeUnderstandingAgent(llm).run(self.request)


class _BadTextClient:
    def generate(self, prompt, **kwargs):
        return "this is not JSON"


class FindingAgentTests(unittest.TestCase):
    def test_security_agent_returns_validated_security_findings(self) -> None:
        llm = ScriptedStructuredLLM(
            [
                findings_response(
                    finding_dict(
                        file_path="app.py",
                        side="target",
                        line=7,
                        code_evidence="return os.system(command)",
                        category="General Suggestions",
                        severity="high",
                        confidence=0.9,
                        certainty="confirmed",
                        title="Shell command uses user input",
                        recommended_fix="Use subprocess.run with a list of arguments and shell=False.",
                    ),
                    notes="Checked app.py and new_module.py.",
                )
            ]
        )
        result = SecurityReviewAgent(llm).run(make_request())

        self.assertEqual(len(result.findings), 1)
        found = result.findings[0]
        self.assertEqual(found.category, FindingCategory.SECURITY)  # forced to the agent's category
        self.assertEqual(found.file_path, "app.py")
        self.assertEqual(found.target_line, 7)
        self.assertIsNone(found.base_line)
        self.assertEqual(found.code_evidence, "return os.system(command)")
        self.assertEqual(found.severity, Severity.HIGH)
        self.assertEqual(found.certainty, Certainty.CONFIRMED)
        self.assertEqual(found.source_agent, "security-review")
        self.assertEqual(result.notes, "Checked app.py and new_module.py.")
        self.assertEqual(result.rejected, 0)

    def test_security_agent_rejects_invented_findings(self) -> None:
        llm = ScriptedStructuredLLM(
            [
                findings_response(
                    finding_dict(file_path="ghost.py", line=1, code_evidence="eval(x)"),
                    finding_dict(file_path="app.py", line=2, code_evidence="eval(x)"),
                )
            ]
        )
        with self.assertLogs("reviewguard.agents.base", level="WARNING") as logs:
            result = SecurityReviewAgent(llm).run(make_request())

        self.assertEqual(result.findings, ())
        self.assertEqual(result.rejected, 2)
        self.assertTrue(any("ghost.py" in line for line in logs.output))

    def test_security_agent_prompt_includes_change_understanding(self) -> None:
        understanding = ChangeUnderstandingAgent(
            ScriptedStructuredLLM([understanding_response()])
        ).run(make_request())
        request = AgentRequest(context=make_request().context, understanding=understanding)
        llm = ScriptedStructuredLLM([findings_response()])
        SecurityReviewAgent(llm).run(request)

        prompt = llm.calls[0]["prompt"]
        self.assertIn("CHANGE UNDERSTANDING FROM THE PREVIOUS AGENT", prompt)
        self.assertIn("Validate user input before running a shell command", prompt)
        self.assertIn("app.py (modified): Validates input and changes the command.", prompt)

    def test_security_agent_without_understanding_notes_that_clearly(self) -> None:
        llm = ScriptedStructuredLLM([findings_response()])
        SecurityReviewAgent(llm).run(make_request())
        self.assertIn("CHANGE UNDERSTANDING: not available", llm.calls[0]["prompt"])

    def test_error_handling_agent_uses_its_own_category_and_prompt(self) -> None:
        llm = ScriptedStructuredLLM(
            [
                findings_response(
                    finding_dict(
                        file_path="helpers.py",
                        side="target",
                        line=6,
                        code_evidence="return a / b",
                        category="Bugs",
                        severity="medium",
                        certainty="potential",
                        title="ZeroDivisionError is not handled",
                    )
                )
            ]
        )
        result = ErrorHandlingReviewAgent(llm).run(make_request())

        self.assertEqual(len(result.findings), 1)
        self.assertEqual(result.findings[0].category, FindingCategory.ERROR_HANDLING)
        self.assertEqual(result.findings[0].source_agent, "error-handling-review")
        self.assertEqual(result.findings[0].target_line, 6)
        self.assertIn("Error Handling Review Agent", llm.calls[0]["system"])
        self.assertNotIn("TEST INSPECTION", llm.calls[0]["prompt"])

    def test_error_handling_agent_accepts_empty_findings(self) -> None:
        llm = ScriptedStructuredLLM([{"findings": []}])
        result = ErrorHandlingReviewAgent(llm).run(make_request())
        self.assertEqual(result.findings, ())
        self.assertEqual(result.rejected, 0)
        self.assertEqual(result.notes, "")

    def test_invalid_structured_answer_fails_the_agent(self) -> None:
        llm = StructuredLLM(_BadTextClient(), max_attempts=1)
        with self.assertLogs("reviewguard.agents.llm", level="WARNING"):
            with self.assertRaises(LLMResponseError):
                SecurityReviewAgent(llm).run(make_request())


class TestCoverageAgentTests(unittest.TestCase):
    def test_prompt_contains_inspected_test_files_and_inspection_status(self) -> None:
        llm = ScriptedStructuredLLM([findings_response()])
        TestCoverageReviewAgent(llm).run(make_request(complete=True, with_test_file=True))

        prompt = llm.calls[0]["prompt"]
        self.assertIn("TEST INSPECTION (existing tests in the target commit)", prompt)
        self.assertIn("=== tests/test_app.py (2 lines) ===  reason: related to app.py", prompt)
        self.assertIn("   1: def test_run():", prompt)
        self.assertIn("   2:     assert run('x') == 0", prompt)
        self.assertIn("Test files changed in this diff: none", prompt)
        self.assertIn("- app.py: tests/test_app.py", prompt)
        self.assertIn("Test Coverage Agent", llm.calls[0]["system"])
        self.assertIn("MUST inspect the provided test file contents", llm.calls[0]["system"])

    def test_prompt_warns_when_inspection_is_incomplete(self) -> None:
        llm = ScriptedStructuredLLM([findings_response()])
        TestCoverageReviewAgent(llm).run(make_request(complete=False, with_test_file=False))

        prompt = llm.calls[0]["prompt"]
        self.assertIn("could NOT be inspected", prompt)
        self.assertIn("Do NOT claim that tests are missing", prompt)
        self.assertIn("Some test files could not be inspected.", prompt)

    def test_confirmed_finding_is_downgraded_when_inspection_is_incomplete(self) -> None:
        llm = ScriptedStructuredLLM(
            [
                findings_response(
                    finding_dict(
                        file_path="helpers.py",
                        side="target",
                        line=6,
                        code_evidence="return a / b",
                        category="Missing Tests",
                        certainty="confirmed",
                        title="No test covers divide",
                    )
                )
            ]
        )
        with self.assertLogs("reviewguard.agents.test_coverage_agent", level="INFO") as logs:
            result = TestCoverageReviewAgent(llm).run(make_request(complete=False, with_test_file=True))

        self.assertEqual(len(result.findings), 1)
        self.assertEqual(result.findings[0].certainty, Certainty.POTENTIAL)
        self.assertEqual(result.findings[0].category, FindingCategory.MISSING_TESTS)
        self.assertEqual(result.findings[0].source_agent, "test-coverage-review")
        self.assertTrue(any("downgraded" in line for line in logs.output))

    def test_confirmed_finding_is_kept_when_inspection_is_complete(self) -> None:
        llm = ScriptedStructuredLLM(
            [
                findings_response(
                    finding_dict(
                        file_path="helpers.py",
                        side="target",
                        line=6,
                        code_evidence="return a / b",
                        category="Missing Tests",
                        certainty="confirmed",
                        title="No test covers divide",
                    )
                )
            ]
        )
        result = TestCoverageReviewAgent(llm).run(make_request(complete=True, with_test_file=True))
        self.assertEqual(result.findings[0].certainty, Certainty.CONFIRMED)

    def test_potential_finding_stays_potential_when_inspection_is_complete(self) -> None:
        llm = ScriptedStructuredLLM(
            [
                findings_response(
                    finding_dict(
                        file_path="helpers.py",
                        line=6,
                        code_evidence="return a / b",
                        category="Missing Tests",
                        certainty="potential",
                        title="Consider testing division by zero",
                    )
                )
            ]
        )
        result = TestCoverageReviewAgent(llm).run(make_request(complete=True, with_test_file=True))
        self.assertEqual(result.findings[0].certainty, Certainty.POTENTIAL)


class FinalReviewAgentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.request = AgentRequest(
            context=make_request().context,
            understanding=ChangeUnderstandingAgent(
                ScriptedStructuredLLM([understanding_response()])
            ).run(make_request()),
            findings=(
                finding("F-01", category="Security", certainty="confirmed"),
                finding("F-02", category="Missing Tests", certainty="potential", title="Missing tests", line=6, code_evidence="return a / b", file_path="helpers.py"),
            ),
            failed_agents=("error-handling-review",),
            skipped_agents=("final-review",),
            rejected_findings=2,
            duplicates_removed=1,
        )

    def test_final_agent_prompt_lists_candidates_and_failures(self) -> None:
        llm = ScriptedStructuredLLM([final_response()])
        result = FinalReviewAgent(llm).run(self.request)

        self.assertIsInstance(result, FinalReviewDraft)
        self.assertEqual(result.summary, "The change validates input and adds helpers.")
        call = llm.calls[0]
        self.assertEqual(call["schema"], FinalReviewDraft)
        self.assertEqual(call["agent_name"], "final-review")
        self.assertIn("Final Review Agent", call["system"])
        prompt = call["prompt"]
        self.assertIn("CANDIDATE FINDINGS", prompt)
        self.assertIn("F-01 | Security", prompt)
        self.assertIn("F-02 | Missing Tests", prompt)
        self.assertIn("FAILED AGENTS: error-handling-review", prompt)
        self.assertIn("SKIPPED AGENTS: final-review", prompt)
        self.assertIn("2 candidate finding(s) were rejected", prompt)
        self.assertIn("1 duplicate finding(s) were removed", prompt)
        self.assertIn("TEST INSPECTION: complete", prompt)
        self.assertIn("tests/test_app.py", prompt)

    def test_final_agent_handles_no_findings(self) -> None:
        request = AgentRequest(context=self.request.context, understanding=self.request.understanding)
        llm = ScriptedStructuredLLM([final_response(assessments=[])])
        result = FinalReviewAgent(llm).run(request)
        self.assertIn("CANDIDATE FINDINGS: none.", llm.calls[0]["prompt"])
        self.assertEqual(result.assessments, [])

    def test_final_agent_returns_assessments(self) -> None:
        llm = ScriptedStructuredLLM(
            [
                final_response(
                    assessments=[
                        {
                            "finding_id": "F-01",
                            "severity": "critical",
                            "confidence": 0.95,
                            "certainty": "confirmed",
                            "reason": "Confirmed command injection.",
                        }
                    ]
                )
            ]
        )
        result = FinalReviewAgent(llm).run(self.request)
        self.assertEqual(len(result.assessments), 1)
        self.assertEqual(result.assessments[0].finding_id, "F-01")
        self.assertEqual(result.assessments[0].severity, Severity.CRITICAL)
        self.assertEqual(result.assessments[0].confidence, 0.95)
        self.assertEqual(result.assessments[0].certainty, Certainty.CONFIRMED)


if __name__ == "__main__":
    unittest.main()
