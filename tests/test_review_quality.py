"""Phase 5 deterministic review-quality tests.

Covers evidence validation, changed-line vs unchanged-context handling,
confidence thresholds, Security preservation, certainty/severity calibration,
incomplete test inspection, duplicate/overlap suppression, maximum finding
counts, quality-decision explanations/chunk attribution and single-chunk,
multi-chunk and legacy ``max_diff_chars`` integration.

All model calls are scripted fakes; no live Ollama server is used.
"""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from reviewguard.agents.context import TestInspection, build_review_context
from reviewguard.agents.dedup import (
    deduplicate_entries_detailed,
    deduplicate_findings_detailed,
    priority_sort_key,
    sort_findings,
)
from reviewguard.agents.graph import run_review
from reviewguard.agents.quality import (
    CRITICAL_MIN_CONFIDENCE,
    INCOMPLETE_TEST_INSPECTION_CONFIDENCE_CAP,
    UNCHANGED_CONTEXT_CONFIDENCE_CAP,
    apply_max_findings,
    duplicate_decision,
    evaluate_finding,
    format_quality_snapshot,
)
from reviewguard.agents.schemas import (
    Certainty,
    FindingCandidate,
    FindingCategory,
    LineSide,
    QualityAction,
    Severity,
)
from reviewguard.config import Settings
from tests.agent_test_helpers import (
    ScriptedStructuredLLM,
    finding_dict,
    findings_response,
    make_comparison,
    understanding_response,
)

BASE_SETTINGS = Settings(
    app_env="testing",
    log_level="INFO",
    log_dir=Path(tempfile.gettempdir()) / "reviewguard-test-logs",
    ollama_host="http://localhost:11434",
    ollama_model="test-model",
    ollama_timeout=5.0,
)


def quality_settings(**overrides) -> Settings:
    return replace(BASE_SETTINGS, **overrides)


class CompleteReader:
    """Read-only in-memory repository with a test file for every source file."""

    def __init__(self, paths: tuple[str, ...] = ("app.py", "helpers.py", "new_module.py")) -> None:
        self.files: dict[str, str] = {
            "app.py": "import os\n\ndef run(user_input):\n    return os.system(command)\n",
            "helpers.py": "def add(a, b):\n    return a + b\n\ndef divide(a, b):\n    return a / b\n",
            "new_module.py": 'API_KEY = "secret"\nprint(API_KEY)\n',
        }
        for path in paths:
            stem = path.replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0]
            self.files[f"tests/test_{stem}.py"] = f"def test_{stem}():\n    assert True\n"

    def list_files(self, ref: str) -> list[str]:
        return list(self.files)

    def read_file(self, path: str, ref: str) -> str | None:
        return self.files.get(path)


def candidate(**overrides) -> FindingCandidate:
    data = {
        "category": FindingCategory.ERROR_HANDLING,
        "title": "Failure path is not handled",
        "description": "The changed error path can fail without being handled.",
        "file_path": "app.py",
        "line": 7,
        "side": LineSide.TARGET,
        "base_line": None,
        "target_line": 7,
        "severity": Severity.MEDIUM,
        "confidence": 0.7,
        "certainty": Certainty.POTENTIAL,
        "code_evidence": "return os.system(command)",
        "recommended_fix": "Handle the failure explicitly.",
        "source_agent": "error-handling-review",
    }
    data.update(overrides)
    return FindingCandidate.model_validate(data)


def context_with_inspection(*, complete: bool = True, limitations: tuple[str, ...] = ()):
    context = build_review_context(make_comparison())
    inspection = TestInspection(complete=complete, limitations=limitations)
    return context.with_test_inspection(inspection)


class EvidenceValidationQualityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.context = context_with_inspection(complete=True)

    def test_valid_changed_line_is_accepted_with_audit_decision(self) -> None:
        finding = candidate()
        result = evaluate_finding(finding, self.context, chunk_index=2, min_confidence=0.35)

        self.assertTrue(result.accepted)
        self.assertIsNone(result.rejection)
        assert result.finding is not None
        self.assertEqual(result.finding.severity, Severity.MEDIUM)
        self.assertEqual(result.finding.confidence, 0.7)
        self.assertEqual(result.finding.certainty, Certainty.POTENTIAL)
        accepted = result.decisions[-1]
        self.assertEqual(accepted.action, QualityAction.ACCEPTED)
        self.assertEqual(accepted.stage, "quality-review")
        self.assertEqual(accepted.chunk_index, 2)
        snapshot = format_quality_snapshot(finding)
        self.assertEqual(accepted.original_value, snapshot)
        self.assertEqual(accepted.adjusted_value, snapshot)
        self.assertIn("evidence matches changed line 7", accepted.explanation)
        self.assertIn("meets the minimum 0.35", accepted.explanation)

    def test_prefixed_path_and_diff_marker_are_canonicalised(self) -> None:
        finding = candidate(
            file_path="b/app.py",
            code_evidence="+     return os.system(command)",
        )
        result = evaluate_finding(finding, self.context, chunk_index=1, min_confidence=0.35)
        self.assertTrue(result.accepted)
        assert result.finding is not None
        self.assertEqual(result.finding.file_path, "app.py")
        self.assertEqual(result.finding.code_evidence, "return os.system(command)")

    def test_unknown_file_is_rejected_with_explanation(self) -> None:
        finding = candidate(file_path="ghost.py", line=1, code_evidence="eval(x)")
        result = evaluate_finding(finding, self.context, chunk_index=3, min_confidence=0.35)

        self.assertFalse(result.accepted)
        self.assertIsNone(result.finding)
        assert result.rejection is not None
        self.assertEqual(result.rejection.stage, "evidence-validation")
        self.assertEqual(result.rejection.chunk_index, 3)
        self.assertEqual(result.rejection.source_agent, "error-handling-review")
        self.assertIn("not one of the changed files", result.rejection.reason)
        decision = result.decisions[-1]
        self.assertEqual(decision.action, QualityAction.REJECTED)
        self.assertEqual(decision.chunk_index, 3)
        self.assertEqual(decision.stage, "evidence-validation")
        self.assertEqual(decision.explanation, result.rejection.reason)
        self.assertEqual(decision.adjusted_value, "rejected")
        self.assertIn("ghost.py", decision.explanation)

    def test_unknown_line_is_rejected_with_explanation(self) -> None:
        finding = candidate(line=999, target_line=999, code_evidence="return os.system(command)")
        result = evaluate_finding(finding, self.context, chunk_index=1, min_confidence=0.35)

        self.assertFalse(result.accepted)
        assert result.rejection is not None
        self.assertEqual(result.rejection.stage, "evidence-validation")
        self.assertIn("Line 999", result.rejection.reason)
        self.assertIn("not part of the diff", result.rejection.reason)
        self.assertEqual(result.decisions[-1].action, QualityAction.REJECTED)

    def test_mismatched_code_evidence_is_rejected_with_explanation(self) -> None:
        finding = candidate(
            line=7,
            target_line=7,
            code_evidence="eval(user_input)",
            title="Invented eval call",
        )
        result = evaluate_finding(finding, self.context, chunk_index=1, min_confidence=0.35)

        self.assertFalse(result.accepted)
        assert result.rejection is not None
        self.assertEqual(result.rejection.stage, "evidence-validation")
        self.assertIn("does not match", result.rejection.reason)
        self.assertIn("eval(user_input)", result.rejection.reason)
        self.assertIn("return os.system(command)", result.rejection.reason)
        decision = result.decisions[-1]
        self.assertEqual(decision.action, QualityAction.REJECTED)
        self.assertIn("unsupported by the diff", decision.explanation)

    def test_low_confidence_security_with_unsupported_evidence_is_still_rejected(self) -> None:
        finding = candidate(
            category=FindingCategory.SECURITY,
            severity=Severity.HIGH,
            confidence=0.05,
            code_evidence="os.system('rm -rf /')",
            title="Invented command execution",
        )
        result = evaluate_finding(finding, self.context, chunk_index=1, min_confidence=0.9)

        self.assertFalse(result.accepted)
        assert result.rejection is not None
        self.assertEqual(result.rejection.stage, "evidence-validation")
        self.assertIn("does not match", result.rejection.reason)


class ContextLineQualityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.context = context_with_inspection(complete=True)

    def test_unchanged_context_line_is_downgraded_not_rejected(self) -> None:
        finding = candidate(
            line=3,
            base_line=3,
            target_line=3,
            code_evidence="def run(user_input):",
            title="Vague function name",
            category=FindingCategory.GENERAL_SUGGESTIONS,
            severity=Severity.HIGH,
            confidence=0.7,
            certainty=Certainty.CONFIRMED,
            source_agent="change-understanding",
        )
        result = evaluate_finding(finding, self.context, chunk_index=1, min_confidence=0.35)

        self.assertTrue(result.accepted)
        assert result.finding is not None
        self.assertEqual(result.finding.certainty, Certainty.POTENTIAL)
        self.assertEqual(result.finding.confidence, UNCHANGED_CONTEXT_CONFIDENCE_CAP)
        self.assertEqual(result.finding.severity, Severity.MEDIUM)
        adjusted = [
            decision for decision in result.decisions if decision.action == QualityAction.ADJUSTED
        ]
        self.assertEqual(len(adjusted), 1)
        self.assertEqual(adjusted[0].stage, "evidence-validation")
        self.assertEqual(
            adjusted[0].original_value,
            "severity=high; confidence=0.70; certainty=confirmed",
        )
        self.assertEqual(
            adjusted[0].adjusted_value,
            "severity=medium; confidence=0.40; certainty=potential",
        )
        self.assertIn("unchanged context line 3", adjusted[0].explanation)
        self.assertIn("not a changed line", adjusted[0].explanation)
        self.assertIn("confidence capped at 0.40", adjusted[0].explanation)

    def test_downgraded_context_line_can_be_rejected_by_threshold(self) -> None:
        finding = candidate(
            line=3,
            base_line=3,
            target_line=3,
            code_evidence="def run(user_input):",
            severity=Severity.HIGH,
            confidence=0.8,
            certainty=Certainty.CONFIRMED,
        )
        result = evaluate_finding(finding, self.context, chunk_index=1, min_confidence=0.45)

        self.assertFalse(result.accepted)
        assert result.rejection is not None
        self.assertEqual(result.rejection.stage, "confidence-threshold")
        self.assertIn("0.40", result.rejection.reason)
        self.assertIn("0.45", result.rejection.reason)
        actions = [decision.action for decision in result.decisions]
        self.assertEqual(actions, [QualityAction.ADJUSTED, QualityAction.REJECTED])

    def test_context_line_security_is_adjusted_for_evidence_and_preserved_at_threshold(self) -> None:
        finding = candidate(
            line=3,
            base_line=3,
            target_line=3,
            code_evidence="def run(user_input):",
            category=FindingCategory.SECURITY,
            severity=Severity.HIGH,
            confidence=0.8,
            certainty=Certainty.CONFIRMED,
        )
        result = evaluate_finding(finding, self.context, chunk_index=1, min_confidence=0.9)

        self.assertTrue(result.accepted)
        assert result.finding is not None
        self.assertEqual(result.finding.certainty, Certainty.POTENTIAL)
        self.assertEqual(result.finding.confidence, UNCHANGED_CONTEXT_CONFIDENCE_CAP)
        self.assertEqual(result.finding.severity, Severity.MEDIUM)
        self.assertEqual(
            [decision.action for decision in result.decisions],
            [QualityAction.ADJUSTED, QualityAction.PRESERVED],
        )
        preserved = result.decisions[-1]
        self.assertEqual(preserved.stage, "confidence-threshold")
        self.assertIn("Security finding preserved", preserved.explanation)
        self.assertIn("never suppressed or downgraded solely for low confidence", preserved.explanation)


class CalibrationQualityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.context = context_with_inspection(complete=True)

    def test_confirmed_finding_with_low_confidence_becomes_potential(self) -> None:
        finding = candidate(
            certainty=Certainty.CONFIRMED,
            confidence=0.4,
            severity=Severity.MEDIUM,
        )
        result = evaluate_finding(finding, self.context, chunk_index=1, min_confidence=0.35)

        self.assertTrue(result.accepted)
        assert result.finding is not None
        self.assertEqual(result.finding.certainty, Certainty.POTENTIAL)
        self.assertEqual(result.finding.confidence, 0.4)
        self.assertEqual(result.finding.severity, Severity.MEDIUM)
        adjusted = [
            decision for decision in result.decisions if decision.action == QualityAction.ADJUSTED
        ]
        self.assertEqual(len(adjusted), 1)
        self.assertEqual(adjusted[0].stage, "confidence-calibration")
        self.assertEqual(adjusted[0].field, "certainty")
        self.assertIn("downgraded from confirmed to potential", adjusted[0].explanation)

    def test_critical_requires_confirmed_certainty_and_high_confidence(self) -> None:
        high = evaluate_finding(
            candidate(severity=Severity.CRITICAL, confidence=0.9, certainty=Certainty.POTENTIAL),
            self.context,
            chunk_index=1,
            min_confidence=0.35,
        )
        assert high.finding is not None
        self.assertEqual(high.finding.severity, Severity.HIGH)
        decision = next(
            item for item in high.decisions if item.stage == "severity-calibration"
        )
        self.assertEqual(decision.action, QualityAction.ADJUSTED)
        self.assertEqual(decision.original_value, "severity=critical; confidence=0.90; certainty=potential")
        self.assertEqual(decision.adjusted_value, "severity=high; confidence=0.90; certainty=potential")
        self.assertIn("critical severity requires confirmed certainty", decision.explanation)
        self.assertIn("Certainty is never increased", decision.explanation)

        low_confidence = evaluate_finding(
            candidate(
                severity=Severity.CRITICAL,
                confidence=CRITICAL_MIN_CONFIDENCE - 0.01,
                certainty=Certainty.CONFIRMED,
            ),
            self.context,
            chunk_index=1,
            min_confidence=0.35,
        )
        assert low_confidence.finding is not None
        self.assertEqual(low_confidence.finding.severity, Severity.HIGH)
        self.assertEqual(low_confidence.finding.certainty, Certainty.CONFIRMED)

    def test_high_potential_with_low_confidence_becomes_medium(self) -> None:
        result = evaluate_finding(
            candidate(severity=Severity.HIGH, confidence=0.45, certainty=Certainty.POTENTIAL),
            self.context,
            chunk_index=1,
            min_confidence=0.35,
        )
        self.assertTrue(result.accepted)
        assert result.finding is not None
        self.assertEqual(result.finding.severity, Severity.MEDIUM)
        self.assertEqual(result.finding.confidence, 0.45)
        self.assertEqual(result.finding.certainty, Certainty.POTENTIAL)
        adjusted = [
            decision for decision in result.decisions if decision.stage == "severity-calibration"
        ]
        self.assertEqual(len(adjusted), 1)
        self.assertIn("high severity on a potential finding", adjusted[0].explanation)

    def test_supported_critical_is_kept_and_severity_is_never_raised(self) -> None:
        critical = evaluate_finding(
            candidate(severity=Severity.CRITICAL, confidence=0.8, certainty=Certainty.CONFIRMED),
            self.context,
            chunk_index=1,
            min_confidence=0.35,
        )
        assert critical.finding is not None
        self.assertEqual(critical.finding.severity, Severity.CRITICAL)
        self.assertEqual(
            [decision.action for decision in critical.decisions],
            [QualityAction.ACCEPTED],
        )

        low_severity = evaluate_finding(
            candidate(severity=Severity.LOW, confidence=0.9, certainty=Certainty.CONFIRMED),
            self.context,
            chunk_index=1,
            min_confidence=0.0,
        )
        assert low_severity.finding is not None
        self.assertEqual(low_severity.finding.severity, Severity.LOW)
        info = evaluate_finding(
            candidate(severity=Severity.INFO, confidence=0.9, certainty=Certainty.CONFIRMED),
            self.context,
            chunk_index=1,
            min_confidence=0.0,
        )
        assert info.finding is not None
        self.assertEqual(info.finding.severity, Severity.INFO)

    def test_security_is_never_downgraded_solely_for_low_confidence(self) -> None:
        for certainty in (Certainty.POTENTIAL, Certainty.CONFIRMED):
            with self.subTest(certainty=certainty.value):
                finding = candidate(
                    category=FindingCategory.SECURITY,
                    severity=Severity.CRITICAL,
                    confidence=0.05,
                    certainty=certainty,
                    title="Low-confidence security issue",
                )
                result = evaluate_finding(finding, self.context, chunk_index=1, min_confidence=0.9)

                self.assertTrue(result.accepted)
                assert result.finding is not None
                self.assertEqual(result.finding.severity, Severity.CRITICAL)
                self.assertEqual(result.finding.confidence, 0.05)
                self.assertEqual(result.finding.certainty, certainty)
                self.assertEqual(
                    [decision.action for decision in result.decisions],
                    [QualityAction.PRESERVED],
                )
                preserved = result.decisions[0]
                self.assertEqual(preserved.stage, "confidence-threshold")
                self.assertEqual(
                    preserved.original_value,
                    "severity=critical; confidence=0.05; certainty=" + certainty.value,
                )
                self.assertIn("Security finding preserved", preserved.explanation)
                self.assertIn("low confidence", preserved.explanation)

    def test_non_security_below_threshold_is_rejected_and_explained(self) -> None:
        finding = candidate(confidence=0.2, severity=Severity.MEDIUM)
        result = evaluate_finding(finding, self.context, chunk_index=1, min_confidence=0.35)

        self.assertFalse(result.accepted)
        assert result.rejection is not None
        self.assertEqual(result.rejection.stage, "confidence-threshold")
        self.assertIn("Confidence 0.20 is below", result.rejection.reason)
        self.assertIn("0.35", result.rejection.reason)
        self.assertIn("Error Handling", result.rejection.reason)
        decision = result.decisions[-1]
        self.assertEqual(decision.action, QualityAction.REJECTED)
        self.assertEqual(decision.stage, "confidence-threshold")
        self.assertEqual(decision.explanation, result.rejection.reason)
        self.assertEqual(decision.adjusted_value, "rejected")

    def test_threshold_is_inclusive(self) -> None:
        result = evaluate_finding(
            candidate(confidence=0.35, certainty=Certainty.POTENTIAL),
            self.context,
            chunk_index=1,
            min_confidence=0.35,
        )
        self.assertTrue(result.accepted)


class MissingTestsQualityTests(unittest.TestCase):
    def missing_tests_candidate(self, **overrides):
        data = {
            "file_path": "new_module.py",
            "line": 1,
            "target_line": 1,
            "code_evidence": 'API_KEY = "secret"',
            "category": FindingCategory.MISSING_TESTS,
            "severity": Severity.LOW,
            "confidence": 0.9,
            "certainty": Certainty.CONFIRMED,
            "title": "No test covers the new module constant",
            "recommended_fix": "Add a test that imports new_module.",
            "source_agent": "test-coverage-review",
        }
        data.update(overrides)
        return candidate(**data)

    def test_incomplete_test_inspection_caps_and_never_confirms_missing_tests(self) -> None:
        context = context_with_inspection(
            complete=False,
            limitations=(
                "No repository file reader was available, so existing test files could not be inspected.",
            ),
        )
        result = evaluate_finding(
            self.missing_tests_candidate(),
            context,
            chunk_index=1,
            min_confidence=0.35,
        )

        self.assertTrue(result.accepted)
        assert result.finding is not None
        self.assertEqual(result.finding.certainty, Certainty.POTENTIAL)
        self.assertEqual(result.finding.confidence, INCOMPLETE_TEST_INSPECTION_CONFIDENCE_CAP)
        self.assertEqual(result.finding.severity, Severity.LOW)
        decision = next(item for item in result.decisions if item.stage == "test-inspection")
        self.assertEqual(decision.action, QualityAction.ADJUSTED)
        self.assertEqual(decision.original_value, "severity=low; confidence=0.90; certainty=confirmed")
        self.assertEqual(decision.adjusted_value, "severity=low; confidence=0.50; certainty=potential")
        self.assertIn("cannot be confirmed while test file inspection is incomplete", decision.explanation)
        self.assertIn("No repository file reader was available", decision.explanation)
        self.assertIn("capped at 0.50", decision.explanation)

    def test_incomplete_inspection_missing_tests_can_be_rejected_at_high_threshold(self) -> None:
        context = context_with_inspection(complete=False)
        result = evaluate_finding(
            self.missing_tests_candidate(),
            context,
            chunk_index=1,
            min_confidence=0.6,
        )
        self.assertFalse(result.accepted)
        assert result.rejection is not None
        self.assertEqual(result.rejection.stage, "confidence-threshold")
        self.assertIn("0.50", result.rejection.reason)

    def test_complete_test_inspection_allows_confirmed_missing_tests(self) -> None:
        context = context_with_inspection(complete=True)
        result = evaluate_finding(
            self.missing_tests_candidate(),
            context,
            chunk_index=1,
            min_confidence=0.35,
        )
        self.assertTrue(result.accepted)
        assert result.finding is not None
        self.assertEqual(result.finding.certainty, Certainty.CONFIRMED)
        self.assertEqual(result.finding.confidence, 0.9)
        self.assertFalse(any(item.stage == "test-inspection" for item in result.decisions))
        self.assertEqual(result.decisions[-1].action, QualityAction.ACCEPTED)


class DuplicateOverlapAndCapTests(unittest.TestCase):
    def test_max_findings_prioritizes_severity_then_confidence(self) -> None:
        entries = [
            (1, candidate(severity=Severity.HIGH, confidence=0.6, title="High 0.6")),
            (2, candidate(severity=Severity.CRITICAL, confidence=0.4, title="Critical 0.4")),
            (3, candidate(severity=Severity.HIGH, confidence=0.9, title="High 0.9")),
            (4, candidate(severity=Severity.MEDIUM, confidence=0.99, title="Medium 0.99")),
        ]
        kept, trimmed = apply_max_findings(entries, 2)

        self.assertEqual([source for source, _ in kept], [2, 3])
        self.assertEqual([finding.title for _, finding in kept], ["Critical 0.4", "High 0.9"])
        self.assertEqual(len(trimmed), 2)
        self.assertEqual([decision.chunk_index for decision in trimmed], [1, 4])
        self.assertEqual([decision.title for decision in trimmed], ["High 0.6", "Medium 0.99"])
        for decision in trimmed:
            self.assertEqual(decision.action, QualityAction.TRIMMED)
            self.assertEqual(decision.stage, "max-findings")
            self.assertEqual(decision.adjusted_value, "removed (maximum finding count reached)")
            self.assertIn("configured maximum of 2 finding(s)", decision.explanation)
            self.assertIn("higher severity/confidence findings were kept first", decision.explanation)
            self.assertIn("severity=", decision.original_value)
            self.assertIn("confidence=", decision.original_value)

    def test_max_findings_zero_trims_everything(self) -> None:
        entries = [
            (1, candidate(title="One")),
            (2, candidate(title="Two")),
        ]
        kept, trimmed = apply_max_findings(entries, 0)
        self.assertEqual(kept, [])
        self.assertEqual([decision.chunk_index for decision in trimmed], [1, 2])

    def test_duplicate_decision_records_removal_kept_finding_and_chunks(self) -> None:
        original = candidate(title="Unsafe shell command", severity=Severity.MEDIUM, confidence=0.6)
        clearer = candidate(
            title="Unsafe shell command",
            severity=Severity.HIGH,
            confidence=0.9,
            source_agent="security-review",
        )
        kept, removals = deduplicate_entries_detailed([(1, original), (2, clearer)])
        self.assertEqual([source for source, _ in kept], [2])
        self.assertEqual(len(removals), 1)
        removal = removals[0]
        self.assertIs(removal.finding, original)
        self.assertIs(removal.kept, clearer)
        decision = duplicate_decision(removal)
        self.assertEqual(decision.action, QualityAction.DUPLICATE)
        self.assertEqual(decision.stage, "duplicate-detection")
        self.assertEqual(decision.chunk_index, 1)
        self.assertEqual(decision.title, "Unsafe shell command")
        self.assertEqual(decision.kept_location, "app.py:7")
        self.assertIn("severity=medium; confidence=0.60; certainty=potential", decision.original_value)
        self.assertIn("severity=high; confidence=0.90; certainty=potential", decision.adjusted_value)
        self.assertIn("Removed duplicate/overlap", decision.explanation)
        self.assertIn("chunk 1", decision.explanation)
        self.assertIn("chunk 2", decision.explanation)

    def test_overlapping_adjacent_findings_in_same_category_are_removed(self) -> None:
        first = candidate(
            line=6,
            target_line=6,
            code_evidence='command = "ls " + user_input',
            title="Unsafe call with user input",
            description="User input reaches the call without validation.",
            severity=Severity.MEDIUM,
            confidence=0.8,
        )
        second = candidate(
            line=7,
            target_line=7,
            code_evidence="return os.system(command)",
            title="Unsafe call with user input",
            description="User input reaches the call without validation.",
            severity=Severity.HIGH,
            confidence=0.7,
        )
        kept, removals = deduplicate_findings_detailed([first, second])
        self.assertEqual(len(removals), 1)
        self.assertEqual(len(kept), 1)
        self.assertIs(kept[0], second)
        self.assertEqual(removals[0].finding, first)
        self.assertEqual(removals[0].kept, second)
        self.assertIn("overlapping adjacent lines 6 and 7", removals[0].reason)
        self.assertIn("similar wording", removals[0].reason)

    def test_identical_evidence_on_adjacent_lines_is_an_overlap(self) -> None:
        first = candidate(
            line=6,
            target_line=6,
            code_evidence="same_call()",
            title="First title about one thing",
            description="First distinct description text.",
        )
        second = candidate(
            line=7,
            target_line=7,
            code_evidence="same_call()",
            title="Totally unrelated wording",
            description="Another distinct description text.",
        )
        kept, removals = deduplicate_findings_detailed([first, second])
        self.assertEqual(len(kept), 1)
        self.assertEqual(len(removals), 1)
        self.assertIn("matching code evidence", removals[0].reason)

    def test_adjacent_dissimilar_or_different_category_findings_are_kept(self) -> None:
        first = candidate(
            line=6,
            target_line=6,
            code_evidence="parse_user_input()",
            title="Unrelated database migration",
            description="A schema column is missing a default value.",
        )
        second = candidate(
            line=7,
            target_line=7,
            code_evidence="return os.system(command)",
            title="Return value is ignored",
            description="A failure status from the call is discarded silently.",
        )
        kept, removals = deduplicate_findings_detailed([first, second])
        self.assertEqual(len(kept), 2)
        self.assertEqual(removals, [])

        other_category = candidate(
            line=7,
            target_line=7,
            code_evidence="return os.system(command)",
            category=FindingCategory.BUGS,
            title="A different issue on the same line",
            description="An unrelated explanation that shares no meaningful wording.",
        )
        kept, removals = deduplicate_findings_detailed([second, other_category])
        self.assertEqual(len(kept), 2)
        self.assertEqual(removals, [])

    def test_same_line_similar_wording_across_categories_is_duplicate(self) -> None:
        security = candidate(
            category=FindingCategory.SECURITY,
            title="Command injection in shell call",
            description="User input is concatenated into a shell command.",
        )
        error = candidate(
            category=FindingCategory.ERROR_HANDLING,
            title="Command injection in shell call",
            description="A completely different explanation of the same line.",
        )
        kept, removals = deduplicate_findings_detailed([security, error])
        self.assertEqual(len(kept), 1)
        self.assertEqual(len(removals), 1)
        self.assertIn("similar title wording", removals[0].reason)

    def test_far_apart_same_category_findings_are_not_overlaps(self) -> None:
        first = candidate(
            line=4,
            target_line=4,
            code_evidence="line four",
            title="Same title",
            description="Same description.",
        )
        second = candidate(
            line=7,
            target_line=7,
            code_evidence="line seven",
            title="Same title",
            description="Same description.",
        )
        kept, removals = deduplicate_findings_detailed([first, second])
        self.assertEqual(len(kept), 2)
        self.assertEqual(removals, [])

    def test_cross_chunk_overlap_removal_preserves_both_chunk_indices(self) -> None:
        chunk_one = candidate(
            line=6,
            target_line=6,
            code_evidence="one",
            title="Unsafe call with user input",
            description="User input reaches the call without validation.",
            severity=Severity.MEDIUM,
        )
        chunk_two = candidate(
            line=7,
            target_line=7,
            code_evidence="two",
            title="Unsafe call with user input",
            description="User input reaches the call without validation.",
            severity=Severity.HIGH,
        )
        kept, removals = deduplicate_entries_detailed([(1, chunk_one), (2, chunk_two)])
        self.assertEqual([source for source, _ in kept], [2])
        self.assertEqual(len(removals), 1)
        self.assertEqual(removals[0].source, 1)
        self.assertEqual(removals[0].kept_source, 2)
        decision = duplicate_decision(removals[0])
        self.assertEqual(decision.chunk_index, 1)
        self.assertIn("chunk 1", decision.explanation)
        self.assertIn("chunk 2", decision.explanation)

    def test_priority_sort_uses_confidence_within_same_severity(self) -> None:
        lower_conf = candidate(severity=Severity.HIGH, confidence=0.6, title="Lower confidence")
        higher_conf = candidate(severity=Severity.HIGH, confidence=0.9, title="Higher confidence")
        critical = candidate(severity=Severity.CRITICAL, confidence=0.2, title="Critical")
        ordered = sort_findings([lower_conf, higher_conf, critical])
        self.assertEqual(
            [finding.title for finding in ordered],
            ["Critical", "Higher confidence", "Lower confidence"],
        )
        self.assertLess(
            priority_sort_key(higher_conf),
            priority_sort_key(lower_conf),
        )


class QualityPipelineIntegrationTests(unittest.TestCase):
    def script(self, *, security=None, error=None, tests=None, summary="Summary", risks=None, recommendations=None):
        return [
            understanding_response(),
            findings_response(*(security or [])),
            findings_response(*(error or [])),
            findings_response(*(tests or [])),
            {
                "summary": summary,
                "key_risks": risks or [],
                "recommendations": recommendations or [],
                "assessments": [],
            },
        ]

    def test_single_chunk_low_confidence_rejection_and_security_preservation(self) -> None:
        security = finding_dict(
            file_path="app.py",
            side="target",
            line=7,
            code_evidence="return os.system(command)",
            category="Security",
            severity="high",
            confidence=0.2,
            certainty="potential",
            title="Low-confidence security risk",
        )
        error = finding_dict(
            file_path="helpers.py",
            side="target",
            line=6,
            code_evidence="return a / b",
            category="Error Handling",
            severity="high",
            confidence=0.4,
            certainty="potential",
            title="Low-confidence division error",
        )
        llm = ScriptedStructuredLLM(self.script(security=[security], error=[error]))
        review = run_review(
            make_comparison(),
            settings=quality_settings(review_min_confidence=0.6),
            llm=llm,
            source=CompleteReader(),
            model="fake-model",
        )

        self.assertTrue(review.complete)
        self.assertEqual(review.finding_count, 1)
        kept = review.findings[0]
        self.assertEqual(kept.title, "Low-confidence security risk")
        self.assertEqual(kept.severity, Severity.HIGH)
        self.assertEqual(kept.confidence, 0.2)
        self.assertEqual(kept.certainty, Certainty.POTENTIAL)
        self.assertEqual(kept.source_chunk, 1)

        self.assertEqual(review.rejected_findings, 1)
        self.assertEqual(review.quality_rejected_findings, 1)
        self.assertEqual(review.trimmed_findings, 0)
        self.assertEqual(review.duplicates_removed, 0)
        self.assertEqual(len(review.rejected_details), 1)
        rejection = review.rejected_details[0]
        self.assertEqual(rejection.title, "Low-confidence division error")
        self.assertEqual(rejection.category, "Error Handling")
        self.assertEqual(rejection.stage, "confidence-threshold")
        self.assertEqual(rejection.chunk_index, 1)
        self.assertEqual(rejection.source_agent, "error-handling-review")
        self.assertIn("Confidence 0.40 is below", rejection.reason)
        self.assertIn("0.60", rejection.reason)

        security_decisions = [
            decision for decision in review.quality_decisions
            if decision.title == "Low-confidence security risk"
        ]
        self.assertEqual(len(security_decisions), 1)
        self.assertEqual(security_decisions[0].action, QualityAction.PRESERVED)
        self.assertEqual(security_decisions[0].stage, "confidence-threshold")
        self.assertEqual(security_decisions[0].chunk_index, 1)
        self.assertIn("Security finding preserved", security_decisions[0].explanation)

        error_decisions = [
            decision for decision in review.quality_decisions
            if decision.title == "Low-confidence division error"
        ]
        self.assertEqual(
            [decision.action for decision in error_decisions],
            [QualityAction.ADJUSTED, QualityAction.REJECTED],
        )
        self.assertEqual(error_decisions[0].stage, "severity-calibration")
        self.assertEqual(error_decisions[0].original_value, "severity=high; confidence=0.40; certainty=potential")
        self.assertEqual(error_decisions[0].adjusted_value, "severity=medium; confidence=0.40; certainty=potential")
        self.assertEqual(error_decisions[1].action, QualityAction.REJECTED)
        self.assertEqual(error_decisions[1].adjusted_value, "rejected")
        self.assertEqual(error_decisions[1].chunk_index, 1)
        self.assertIn("Confidence 0.40 is below", error_decisions[1].explanation)
        self.assertTrue(
            any(
                "1 finding(s) were rejected by deterministic quality validation" in item
                for item in review.limitations
            )
        )

    def test_unchanged_context_line_integration_downgrades_and_records_decision(self) -> None:
        context_finding = finding_dict(
            file_path="app.py",
            side="target",
            line=3,
            code_evidence="def run(user_input):",
            category="Security",
            severity="info",
            confidence=0.8,
            certainty="confirmed",
            title="Vague function name",
        )
        llm = ScriptedStructuredLLM(self.script(security=[context_finding]))
        review = run_review(
            make_comparison(),
            settings=quality_settings(),
            llm=llm,
            source=CompleteReader(),
            model="fake-model",
        )

        self.assertTrue(review.complete)
        self.assertEqual(review.rejected_findings, 0)
        self.assertEqual(review.finding_count, 1)
        finding = review.findings[0]
        self.assertEqual(finding.certainty, Certainty.POTENTIAL)
        self.assertEqual(finding.confidence, UNCHANGED_CONTEXT_CONFIDENCE_CAP)
        self.assertEqual(finding.severity, Severity.INFO)
        self.assertEqual(finding.source_chunk, 1)
        adjusted = [
            decision for decision in review.quality_decisions
            if decision.action == QualityAction.ADJUSTED
        ]
        self.assertEqual(len(adjusted), 1)
        self.assertEqual(adjusted[0].stage, "evidence-validation")
        self.assertEqual(adjusted[0].title, "Vague function name")
        self.assertEqual(adjusted[0].chunk_index, 1)
        self.assertIn("unchanged context line 3", adjusted[0].explanation)
        self.assertEqual(review.limitations, [])

    def test_incomplete_test_inspection_caps_missing_tests_in_interactive_pipeline(self) -> None:
        tests = finding_dict(
            file_path="new_module.py",
            side="target",
            line=1,
            code_evidence='API_KEY = "secret"',
            category="Missing Tests",
            severity="low",
            confidence=0.9,
            certainty="confirmed",
            title="No test covers the new module constant",
        )
        llm = ScriptedStructuredLLM(self.script(tests=[tests]))
        review = run_review(
            make_comparison(),
            settings=quality_settings(),
            llm=llm,
            source=None,
            model="fake-model",
        )

        self.assertTrue(review.complete)
        self.assertFalse(review.test_inspection_complete)
        self.assertEqual(review.rejected_findings, 0)
        finding = review.findings[0]
        self.assertEqual(finding.certainty, Certainty.POTENTIAL)
        self.assertEqual(finding.confidence, INCOMPLETE_TEST_INSPECTION_CONFIDENCE_CAP)
        self.assertEqual(finding.severity, Severity.LOW)
        self.assertEqual(finding.source_chunk, 1)
        decision = next(
            item for item in review.quality_decisions if item.stage == "test-inspection"
        )
        self.assertEqual(decision.action, QualityAction.ADJUSTED)
        # The Test Coverage Agent already downgraded certainty to potential from
        # the model's confirmed claim; the quality layer caps confidence too.
        self.assertEqual(decision.original_value, "severity=low; confidence=0.90; certainty=potential")
        self.assertEqual(decision.adjusted_value, "severity=low; confidence=0.50; certainty=potential")
        self.assertIn("inspection is incomplete", decision.explanation)
        self.assertTrue(any("Test file inspection was incomplete" in item for item in review.limitations))

    def test_max_findings_cap_trims_lowest_priority_finding_and_records_decision(self) -> None:
        error = finding_dict(
            file_path="helpers.py",
            side="target",
            line=6,
            code_evidence="return a / b",
            category="Error Handling",
            severity="high",
            confidence=0.99,
            certainty="potential",
            title="Division error is unhandled",
        )
        security = finding_dict(
            file_path="app.py",
            side="target",
            line=7,
            code_evidence="return os.system(command)",
            category="Security",
            severity="medium",
            confidence=0.8,
            certainty="potential",
            title="Shell call uses user input",
        )
        llm = ScriptedStructuredLLM(self.script(security=[security], error=[error]))
        review = run_review(
            make_comparison(),
            settings=quality_settings(review_max_findings=1),
            llm=llm,
            source=CompleteReader(),
            model="fake-model",
        )

        self.assertTrue(review.complete)
        self.assertEqual(review.finding_count, 1)
        self.assertEqual(review.findings[0].title, "Division error is unhandled")
        self.assertEqual(review.findings[0].id, "F-01")
        self.assertEqual(review.rejected_findings, 0)
        self.assertEqual(review.trimmed_findings, 1)
        self.assertEqual(review.chunks[0].finding_count, 1)
        self.assertEqual(review.chunks[0].trimmed_findings, 1)
        trimmed = [
            decision for decision in review.quality_decisions
            if decision.action == QualityAction.TRIMMED
        ]
        self.assertEqual(len(trimmed), 1)
        self.assertEqual(trimmed[0].title, "Shell call uses user input")
        self.assertEqual(trimmed[0].chunk_index, 1)
        self.assertEqual(trimmed[0].stage, "max-findings")
        self.assertIn("configured maximum of 1 finding(s)", trimmed[0].explanation)
        self.assertTrue(
            any("configured maximum of 1 finding(s) was reached" in item for item in review.limitations)
        )

    def test_legacy_max_diff_chars_path_applies_quality_layer(self) -> None:
        security = finding_dict(
            file_path="app.py",
            side="target",
            line=7,
            code_evidence="return os.system(command)",
            category="Security",
            severity="high",
            confidence=0.9,
            certainty="potential",
            title="Shell call uses user input",
        )
        llm = ScriptedStructuredLLM(self.script(security=[security]))
        review = run_review(
            make_comparison(),
            settings=quality_settings(),
            llm=llm,
            source=CompleteReader(),
            model="fake-model",
            max_diff_chars=50000,
        )

        self.assertTrue(review.complete)
        self.assertFalse(review.empty_diff)
        self.assertEqual(review.finding_count, 1)
        finding = review.findings[0]
        self.assertEqual(finding.source_chunk, 1)
        self.assertEqual(finding.severity, Severity.HIGH)
        self.assertEqual(review.rejected_findings, 0)
        self.assertEqual(review.chunks[0].index, 1)
        accepted = [
            decision for decision in review.quality_decisions
            if decision.action == QualityAction.ACCEPTED
        ]
        self.assertEqual(len(accepted), 1)
        self.assertEqual(accepted[0].chunk_index, 1)
        self.assertEqual(accepted[0].title, "Shell call uses user input")

    def test_multi_chunk_quality_rejection_and_acceptance_keep_chunk_attribution(self) -> None:
        from tests.test_chunked_review import added_file_diff, line_content

        paths = ["a.py", "b.py"]
        comparison = make_comparison("".join(added_file_diff(path, 8) for path in paths))
        low_error = finding_dict(
            file_path="a.py",
            side="target",
            line=3,
            code_evidence=line_content(3, "a.py"),
            category="Error Handling",
            severity="medium",
            confidence=0.2,
            certainty="potential",
            title="Low-confidence error in chunk one",
        )
        good_security = finding_dict(
            file_path="b.py",
            side="target",
            line=4,
            code_evidence=line_content(4, "b.py"),
            category="Security",
            severity="high",
            confidence=0.8,
            certainty="potential",
            title="Accepted security issue in chunk two",
        )
        responses: list = []
        for path in paths:
            responses.extend(
                [
                    understanding_response(
                        purpose=f"Review {path} changes.",
                        file_summaries=[
                            {"file_path": path, "change_type": "added", "summary": f"Adds {path}."}
                        ],
                    ),
                    findings_response(*( [good_security] if path == "b.py" else [] )),
                    findings_response(*( [low_error] if path == "a.py" else [] )),
                    findings_response(),
                    {
                        "summary": f"Reviewed {path}.",
                        "key_risks": [],
                        "recommendations": [],
                        "assessments": [],
                    },
                ]
            )
        llm = ScriptedStructuredLLM(responses)
        review = run_review(
            comparison,
            settings=quality_settings(
                review_chunk_chars=600,
                review_chunk_overlap_chars=60,
                review_chunk_max_retries=0,
                review_min_confidence=0.5,
            ),
            llm=llm,
            source=CompleteReader(("a.py", "b.py")),
            model="fake-model",
        )

        self.assertTrue(review.complete)
        self.assertEqual(len(review.chunks), 2)
        self.assertEqual(review.finding_count, 1)
        self.assertEqual(review.findings[0].title, "Accepted security issue in chunk two")
        self.assertEqual(review.findings[0].source_chunk, 2)
        self.assertEqual(review.rejected_findings, 1)
        self.assertEqual(review.quality_rejected_findings, 1)
        self.assertEqual(review.chunks[0].finding_count, 0)
        self.assertEqual(review.chunks[0].rejected_findings, 1)
        self.assertEqual(review.chunks[0].quality_rejected_findings, 1)
        self.assertEqual(review.chunks[0].trimmed_findings, 0)
        self.assertEqual(review.chunks[1].finding_count, 1)
        self.assertEqual(review.chunks[1].rejected_findings, 0)
        self.assertEqual(review.chunks[1].quality_rejected_findings, 0)
        self.assertEqual(len(review.rejected_details), 1)
        rejection = review.rejected_details[0]
        self.assertEqual(rejection.title, "Low-confidence error in chunk one")
        self.assertEqual(rejection.chunk_index, 1)
        self.assertEqual(rejection.stage, "confidence-threshold")
        self.assertIn("Confidence 0.20 is below", rejection.reason)
        rejected_decisions = [
            decision for decision in review.quality_decisions
            if decision.action == QualityAction.REJECTED
        ]
        self.assertEqual(len(rejected_decisions), 1)
        self.assertEqual(rejected_decisions[0].chunk_index, 1)
        accepted_decisions = [
            decision for decision in review.quality_decisions
            if decision.action == QualityAction.ACCEPTED
        ]
        self.assertEqual(len(accepted_decisions), 1)
        self.assertEqual(accepted_decisions[0].chunk_index, 2)
        self.assertIn(
            "1 finding(s) were rejected by deterministic quality validation",
            " ".join(review.limitations),
        )

    def test_cross_chunk_overlapping_findings_are_removed_with_attribution(self) -> None:
        from tests.test_chunked_review import added_file_diff, line_content

        comparison = make_comparison(added_file_diff("dup.py", 8))
        first = finding_dict(
            file_path="dup.py",
            side="target",
            line=4,
            code_evidence=line_content(4, "dup.py"),
            category="Error Handling",
            severity="medium",
            confidence=0.8,
            certainty="potential",
            title="Parsed value is used without validation",
            description="The parsed value is passed on without checking whether it is present.",
            recommended_fix="Validate the parsed value before use.",
        )
        second = finding_dict(
            file_path="dup.py",
            side="target",
            line=5,
            code_evidence=line_content(5, "dup.py"),
            category="Error Handling",
            severity="high",
            confidence=0.7,
            certainty="potential",
            title="Parsed value is used without validation",
            description="The parsed value is passed on without checking whether it is present.",
            recommended_fix="Validate the parsed value before use.",
        )
        responses: list = []
        for chunk_number in range(1, 6):
            chunk_findings: list[dict] = []
            if chunk_number == 1:
                chunk_findings = [first]
            elif chunk_number == 2:
                chunk_findings = [second]
            responses.extend(
                [
                    understanding_response(
                        purpose=f"Chunk {chunk_number} understanding.",
                        file_summaries=[
                            {"file_path": "dup.py", "change_type": "added", "summary": f"Chunk {chunk_number}."}
                        ],
                    ),
                    findings_response(),
                    findings_response(*chunk_findings),
                    findings_response(),
                    {
                        "summary": f"Summary {chunk_number}.",
                        "key_risks": [],
                        "recommendations": [],
                        "assessments": [],
                    },
                ]
            )
        llm = ScriptedStructuredLLM(responses)
        review = run_review(
            comparison,
            settings=quality_settings(
                review_chunk_chars=300,
                review_chunk_overlap_chars=100,
                review_chunk_max_retries=0,
                review_min_confidence=0.35,
            ),
            llm=llm,
            source=CompleteReader(("dup.py",)),
            model="fake-model",
        )

        self.assertTrue(review.complete)
        self.assertEqual(len(review.chunks), 5)
        self.assertEqual(review.finding_count, 1)
        finding = review.findings[0]
        self.assertEqual(finding.target_line, 5)
        self.assertEqual(finding.severity, Severity.HIGH)
        self.assertEqual(finding.source_chunk, 2)
        self.assertEqual(review.duplicates_removed, 1)
        self.assertEqual(review.rejected_findings, 0)
        self.assertEqual(review.chunks[0].duplicates_removed, 1)
        self.assertEqual(review.chunks[1].duplicates_removed, 0)
        self.assertEqual(review.chunks[1].finding_count, 1)
        duplicate = next(
            decision for decision in review.quality_decisions
            if decision.action == QualityAction.DUPLICATE
        )
        self.assertEqual(duplicate.chunk_index, 1)
        self.assertEqual(duplicate.stage, "duplicate-detection")
        self.assertEqual(duplicate.original_value.split(" at ")[0], "severity=medium; confidence=0.80; certainty=potential")
        self.assertIn("overlapping adjacent lines 4 and 5", duplicate.explanation)
        self.assertIn("chunk 1", duplicate.explanation)
        self.assertIn("chunk 2", duplicate.explanation)

    def test_diff_validation_rejections_survive_quality_layer_with_chunk_attribution(self) -> None:
        from tests.test_chunked_review import added_file_diff, line_content

        paths = ["a.py", "b.py"]
        comparison = make_comparison("".join(added_file_diff(path, 8) for path in paths))
        invented = finding_dict(
            file_path="a.py",
            side="target",
            line=2,
            code_evidence="this code is not in the diff",
            category="Error Handling",
            severity="medium",
            confidence=0.8,
            certainty="potential",
            title="Invented error claim",
        )
        valid = finding_dict(
            file_path="b.py",
            side="target",
            line=5,
            code_evidence=line_content(5, "b.py"),
            category="Security",
            severity="high",
            confidence=0.8,
            certainty="potential",
            title="Real security issue",
        )
        responses: list = []
        for path in paths:
            responses.extend(
                [
                    understanding_response(
                        purpose=f"Review {path}.",
                        file_summaries=[
                            {"file_path": path, "change_type": "added", "summary": f"Adds {path}."}
                        ],
                    ),
                    findings_response(*( [valid] if path == "b.py" else [] )),
                    findings_response(*( [invented] if path == "a.py" else [] )),
                    findings_response(),
                    {
                        "summary": f"Reviewed {path}.",
                        "key_risks": [],
                        "recommendations": [],
                        "assessments": [],
                    },
                ]
            )
        llm = ScriptedStructuredLLM(responses)
        with self.assertLogs("reviewguard.agents.base", level="WARNING"):
            review = run_review(
                comparison,
                settings=quality_settings(review_chunk_chars=600, review_chunk_overlap_chars=60),
                llm=llm,
                source=CompleteReader(("a.py", "b.py")),
                model="fake-model",
            )

        self.assertTrue(review.complete)
        self.assertEqual(review.finding_count, 1)
        self.assertEqual(review.findings[0].title, "Real security issue")
        self.assertEqual(review.findings[0].source_chunk, 2)
        self.assertEqual(review.rejected_findings, 1)
        self.assertEqual(review.quality_rejected_findings, 0)
        self.assertEqual(review.chunks[0].rejected_findings, 1)
        self.assertEqual(review.chunks[0].quality_rejected_findings, 0)
        self.assertEqual(review.chunks[1].rejected_findings, 0)
        self.assertEqual(len(review.rejected_details), 1)
        detail = review.rejected_details[0]
        self.assertEqual(detail.stage, "diff-validation")
        self.assertEqual(detail.chunk_index, 1)
        self.assertEqual(detail.title, "Invented error claim")
        self.assertEqual(detail.source_agent, "error-handling-review")
        self.assertIn("does not match line 2", detail.reason)


if __name__ == "__main__":
    unittest.main()
