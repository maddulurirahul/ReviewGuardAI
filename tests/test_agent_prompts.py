"""Unit tests for the structured prompt builders in reviewguard.agents.prompts."""

from __future__ import annotations

import unittest

from reviewguard.agents.context import (
    TestFileContext,
    TestInspection,
    build_review_context,
)
from reviewguard.agents.prompts import (
    ANNOTATED_DIFF_LEGEND,
    CHANGE_UNDERSTANDING_SYSTEM,
    COMMON_JSON_RULES,
    build_change_understanding_prompt,
    build_final_review_prompt,
    build_finding_prompt,
    error_handling_system_prompt,
    final_review_system_prompt,
    render_comparison_header,
    render_diff_section,
    render_findings_for_final_review,
    render_test_inspection,
    render_understanding,
    security_system_prompt,
    test_coverage_system_prompt,
)
from reviewguard.agents.schemas import (
    ChangeUnderstanding,
    FileSummary,
    FindingCategory,
    ReviewFinding,
)
from tests.agent_test_helpers import finding_dict, make_comparison


def make_understanding() -> ChangeUnderstanding:
    return ChangeUnderstanding(
        purpose="Validate input before running a shell command.",
        file_summaries=[
            FileSummary(file_path="app.py", change_type="modified", summary="Validates the user input."),
            FileSummary(file_path="helpers.py", change_type="renamed", summary="Adds divide()."),
        ],
        important_changes=["Input validation added", "divide() helper added"],
    )


def make_finding(**overrides) -> ReviewFinding:
    side = overrides.get("side", "target")
    line = overrides.get("line", 7)
    data = finding_dict(**overrides)
    data.update(
        {
            "category": overrides.get("category", "Security"),
            "side": side,
            "line": line,
            "base_line": overrides.get("base_line"),
            "target_line": overrides.get("target_line", line if side == "target" else None),
            "source_agent": overrides.get("source_agent", "security-review"),
            "id": overrides.get("id", "F-01"),
        }
    )
    return ReviewFinding.model_validate(data)


class SystemPromptTests(unittest.TestCase):
    def test_common_rules_cover_the_review_requirements(self) -> None:
        self.assertIn("ONE JSON object only", COMMON_JSON_RULES)
        self.assertIn("Never invent files, line numbers", COMMON_JSON_RULES)
        self.assertIn("exact line number", COMMON_JSON_RULES)
        self.assertIn("code_evidence", COMMON_JSON_RULES)
        self.assertIn("certainty='confirmed'", COMMON_JSON_RULES)
        self.assertIn("certainty='potential'", COMMON_JSON_RULES)
        for severity in ("info", "low", "medium", "high", "critical"):
            self.assertIn(severity, COMMON_JSON_RULES)
        self.assertIn("empty findings list", COMMON_JSON_RULES)

    def test_every_agent_system_prompt_contains_shared_json_rules(self) -> None:
        prompts = {
            "change-understanding": CHANGE_UNDERSTANDING_SYSTEM,
            "security": security_system_prompt(),
            "error-handling": error_handling_system_prompt(),
            "test-coverage": test_coverage_system_prompt(),
            "final-review": final_review_system_prompt(),
        }
        for name, text in prompts.items():
            with self.subTest(agent=name):
                self.assertIn("ONE JSON object only", text)
                self.assertIn("DO NOT", text.upper())
                self.assertIn("NEVER", text.upper())
                self.assertIn("JSON", text)

    def test_change_understanding_prompt_describes_response_shape(self) -> None:
        for key in ('"purpose"', '"file_summaries"', '"important_changes"', '"risk_findings"', '"change_type"'):
            self.assertIn(key, CHANGE_UNDERSTANDING_SYSTEM)
        self.assertIn("Change Understanding Agent", CHANGE_UNDERSTANDING_SYSTEM)
        self.assertIn(COMMON_JSON_RULES, CHANGE_UNDERSTANDING_SYSTEM)

    def test_specialist_prompts_name_their_category_and_focus(self) -> None:
        security = security_system_prompt()
        self.assertIn("Security Review Agent", security)
        self.assertIn('category "Security"', security)
        self.assertIn(COMMON_JSON_RULES, security)
        for keyword in ("injection", "secrets", "authentication", "unsafe input"):
            self.assertIn(keyword, security.lower())
        self.assertIn('"findings"', security)
        self.assertIn('"recommended_fix"', security)

        error = error_handling_system_prompt()
        self.assertIn("Error Handling Review Agent", error)
        self.assertIn('category "Error Handling"', error)
        self.assertIn(COMMON_JSON_RULES, error)
        for keyword in ("exception handling", "resource cleanup", "division by zero", "validation"):
            self.assertIn(keyword, error.lower())

        coverage = test_coverage_system_prompt()
        self.assertIn("Test Coverage Agent", coverage)
        self.assertIn('category "Missing Tests"', coverage)
        self.assertIn(COMMON_JSON_RULES, coverage)
        self.assertIn("MUST inspect the provided test file contents", coverage)
        self.assertIn("Never claim that a test does not exist", coverage)
        self.assertIn("could NOT be inspected", coverage)

    def test_final_review_prompt_forbids_new_findings_and_upgrades(self) -> None:
        final = final_review_system_prompt()
        self.assertIn("Final Review Agent", final)
        self.assertIn("Do NOT invent new findings", final)
        self.assertIn("NEVER upgrade", final)
        self.assertIn("INCOMPLETE", final)
        for key in ('"summary"', '"key_risks"', '"recommendations"', '"assessments"', '"finding_id"'):
            self.assertIn(key, final)


class SharedRenderingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.context = build_review_context(make_comparison())

    def test_annotated_diff_legend(self) -> None:
        self.assertIn("base (old)", ANNOTATED_DIFF_LEGEND)
        self.assertIn("target (new)", ANNOTATED_DIFF_LEGEND)
        self.assertIn("'+' means the line was added", ANNOTATED_DIFF_LEGEND)
        self.assertIn("'-' means the line was removed", ANNOTATED_DIFF_LEGEND)

    def test_comparison_header_lists_commits_and_counts(self) -> None:
        header = render_comparison_header(self.context)
        self.assertIn("Base commit: aaaaaaa - Base commit", header)
        self.assertIn("Target commit: bbbbbbb - Target commit", header)
        self.assertIn("Changed files: 4", header)
        self.assertIn("app.py, helpers.py, new_module.py, old_notes.txt", header)
        self.assertNotIn("has been truncated", header)

        truncated = build_review_context(make_comparison(), max_diff_chars=200)
        self.assertTrue(truncated.diff_truncated)
        self.assertIn("has been truncated", render_comparison_header(truncated))

    def test_diff_section_contains_legend_and_numbered_lines(self) -> None:
        section = render_diff_section(self.context)
        self.assertIn(ANNOTATED_DIFF_LEGEND, section)
        self.assertIn("ANNOTATED DIFF:", section)
        self.assertIn("base:   - target:   7 | +     return os.system(command)", section)
        self.assertIn("base:   5 target:   - | -     os.system(command)", section)

    def test_understanding_rendering_with_and_without_summary(self) -> None:
        missing = render_understanding(self.context, None)
        self.assertIn("CHANGE UNDERSTANDING: not available", missing)

        rendered = render_understanding(self.context, make_understanding())
        self.assertIn("CHANGE UNDERSTANDING FROM THE PREVIOUS AGENT:", rendered)
        self.assertIn("Purpose: Validate input before running a shell command.", rendered)
        self.assertIn("Important changes:", rendered)
        self.assertIn("- Input validation added", rendered)
        self.assertIn("- app.py (modified): Validates the user input.", rendered)
        self.assertIn("- helpers.py (renamed): Adds divide().", rendered)

    def test_understanding_without_optional_lists(self) -> None:
        rendered = render_understanding(self.context, ChangeUnderstanding(purpose="Only a purpose."))
        self.assertIn("Purpose: Only a purpose.", rendered)
        self.assertNotIn("Important changes:", rendered)
        self.assertNotIn("File summaries:", rendered)


class TestInspectionRenderingTests(unittest.TestCase):
    def test_incomplete_inspection_warns_not_to_claim_missing_tests(self) -> None:
        inspection = TestInspection(
            complete=False,
            limitations=("No repository file reader was available.",),
        )
        rendered = render_test_inspection(inspection, None)  # type: ignore[arg-type]
        self.assertIn("could NOT be inspected", rendered)
        self.assertIn("Do NOT claim that tests are missing", rendered)
        self.assertIn("certainty='potential'", rendered)
        self.assertIn("Limitation: No repository file reader was available.", rendered)

    def test_complete_inspection_lists_files_content_and_line_numbers(self) -> None:
        inspection = TestInspection(
            complete=True,
            repository_file_count=12,
            inspected_files=(
                TestFileContext(
                    path="tests/test_app.py",
                    content="def test_run():\n    assert run('x') == 0\n",
                    line_count=2,
                    truncated=False,
                    reason="related to app.py",
                ),
                TestFileContext(
                    path="tests/test_long.py",
                    content="def test_a():\n    pass\n",
                    line_count=500,
                    truncated=True,
                    reason="changed in this diff",
                ),
            ),
            changed_test_files=("tests/test_long.py",),
            source_test_map=(("app.py", ("tests/test_app.py",)), ("helpers.py", ())),
            limitations=("Test file 'tests/test_long.py' was truncated.",),
        )
        rendered = render_test_inspection(inspection, None)  # type: ignore[arg-type]
        self.assertIn("Repository files listed at target commit: 12", rendered)
        self.assertIn("Test files changed in this diff: tests/test_long.py", rendered)
        self.assertIn("- app.py: tests/test_app.py", rendered)
        self.assertIn("- helpers.py: no matching test file found", rendered)
        self.assertIn("Limitation: Test file 'tests/test_long.py' was truncated.", rendered)
        self.assertIn("=== tests/test_app.py (2 lines) ===  reason: related to app.py", rendered)
        self.assertIn("   1: def test_run():", rendered)
        self.assertIn("   2:     assert run('x') == 0", rendered)
        self.assertIn("=== tests/test_long.py (500 lines) (truncated) ===  reason: changed in this diff", rendered)

    def test_complete_inspection_without_test_files(self) -> None:
        inspection = TestInspection(
            complete=True,
            repository_file_count=3,
            source_test_map=(("app.py", ()),),
        )
        rendered = render_test_inspection(inspection, None)  # type: ignore[arg-type]
        self.assertIn("Test files changed in this diff: none", rendered)
        self.assertIn("No matching test file was found", rendered)
        self.assertNotIn("could NOT be inspected", rendered)


class FindingsRenderingTests(unittest.TestCase):
    def test_no_findings_message(self) -> None:
        self.assertEqual(render_findings_for_final_review([]), "CANDIDATE FINDINGS: none.\n")

    def test_findings_rendering_contains_all_fields(self) -> None:
        finding = make_finding(
            id="F-03",
            category="Error Handling",
            severity="medium",
            confidence=0.6,
            certainty="potential",
            title="Unchecked division",
            description="divide() does not check for a zero denominator.",
            file_path="helpers.py",
            line=6,
            target_line=6,
            code_evidence="return a / b",
            recommended_fix="Validate the denominator.",
            source_agent="error-handling-review",
        )
        rendered = render_findings_for_final_review([finding])
        self.assertIn("CANDIDATE FINDINGS (these are the only findings that exist):", rendered)
        self.assertIn(
            "- F-03 | Error Handling | severity=medium | confidence=0.60 | certainty=potential | "
            "helpers.py:6 (target side) | base_line=None target_line=6 | from error-handling-review",
            rendered,
        )
        self.assertIn("  Title: Unchecked division", rendered)
        self.assertIn("  Description: divide() does not check for a zero denominator.", rendered)
        self.assertIn("  Code evidence: return a / b", rendered)
        self.assertIn("  Recommended fix: Validate the denominator.", rendered)


class PromptBuilderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.context = build_review_context(make_comparison())

    def test_change_understanding_prompt(self) -> None:
        prompt = build_change_understanding_prompt(self.context)
        self.assertIn("Base commit: aaaaaaa", prompt)
        self.assertIn("ANNOTATED DIFF:", prompt)
        self.assertIn("=== FILE 1/4: app.py", prompt)
        self.assertIn("Target commit: bbbbbbb", prompt)

    def test_finding_prompt_without_test_inspection(self) -> None:
        prompt = build_finding_prompt(self.context, make_understanding())
        self.assertIn("CHANGE UNDERSTANDING FROM THE PREVIOUS AGENT:", prompt)
        self.assertIn("Validate input before running a shell command.", prompt)
        self.assertIn("ANNOTATED DIFF:", prompt)
        self.assertNotIn("TEST INSPECTION", prompt)
        self.assertLess(prompt.index("CHANGE UNDERSTANDING"), prompt.index("ANNOTATED DIFF:"))

    def test_finding_prompt_with_test_inspection_places_it_before_the_diff(self) -> None:
        inspection = TestInspection(
            complete=True,
            repository_file_count=5,
            inspected_files=(
                TestFileContext(
                    path="tests/test_app.py",
                    content="def test_run():\n    pass\n",
                    line_count=2,
                    reason="related to app.py",
                ),
            ),
            source_test_map=(("app.py", ("tests/test_app.py",)),),
        )
        context = self.context.with_test_inspection(inspection)
        prompt = build_finding_prompt(context, None, include_test_inspection=True)
        self.assertIn("TEST INSPECTION (existing tests in the target commit):", prompt)
        self.assertIn("tests/test_app.py", prompt)
        self.assertIn("CHANGE UNDERSTANDING: not available", prompt)
        self.assertLess(prompt.index("TEST INSPECTION"), prompt.index("ANNOTATED DIFF:"))

    def test_final_review_prompt_with_findings_and_failures(self) -> None:
        finding = make_finding(id="F-01")
        prompt = build_final_review_prompt(
            self.context,
            make_understanding(),
            [finding],
            failed_agents=["security-review"],
            skipped_agents=["final-review"],
            rejected_findings=2,
            duplicates_removed=1,
            test_inspection_complete=False,
            test_files=("tests/test_app.py",),
        )
        self.assertIn("CHANGE SUMMARY:", prompt)
        self.assertIn("- [modified] app.py (+4/-2)", prompt)
        self.assertIn("- [renamed] utils.py -> helpers.py (+2/-0)", prompt)
        self.assertIn("CHANGE UNDERSTANDING FROM THE PREVIOUS AGENT:", prompt)
        self.assertIn("TEST INSPECTION: incomplete | inspected test files: tests/test_app.py", prompt)
        self.assertIn("VALIDATION: 2 candidate finding(s) were rejected", prompt)
        self.assertIn("1 duplicate finding(s) were removed", prompt)
        self.assertIn("FAILED AGENTS: security-review", prompt)
        self.assertIn("SKIPPED AGENTS: final-review", prompt)
        self.assertIn("- F-01 | Security | severity=high", prompt)
        self.assertIn("Assess every listed finding ID and do not add new findings.", prompt)

    def test_final_review_prompt_defaults_when_nothing_failed(self) -> None:
        prompt = build_final_review_prompt(
            self.context,
            None,
            [],
            failed_agents=[],
            skipped_agents=[],
            rejected_findings=0,
            duplicates_removed=0,
            test_inspection_complete=True,
            test_files=(),
        )
        self.assertIn("FAILED AGENTS: none", prompt)
        self.assertIn("SKIPPED AGENTS: none", prompt)
        self.assertIn("TEST INSPECTION: complete | inspected test files: none", prompt)
        self.assertIn("CANDIDATE FINDINGS: none.", prompt)
        self.assertIn("CHANGE UNDERSTANDING: not available", prompt)


if __name__ == "__main__":
    unittest.main()
