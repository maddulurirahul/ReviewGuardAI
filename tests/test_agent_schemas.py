"""Tests for the Pydantic models used by the Phase 3 review agents."""

from __future__ import annotations

import unittest

from pydantic import ValidationError

from reviewguard.agents.schemas import (
    CATEGORY_ORDER,
    SEVERITY_RANK,
    AgentRun,
    AgentStatus,
    Certainty,
    ChangeUnderstandingDraft,
    ChunkRun,
    ChunkStatus,
    FileSummary,
    FinalAssessment,
    FinalReview,
    FinalReviewDraft,
    FindingCandidate,
    FindingCategory,
    FindingDraft,
    FindingsDraft,
    LineSide,
    QualityAction,
    QualityDecision,
    RejectedFinding,
    ReviewFinding,
    Severity,
)
from tests.agent_test_helpers import finding_dict


class FindingDraftTests(unittest.TestCase):
    def test_valid_draft_is_accepted(self) -> None:
        draft = FindingDraft.model_validate(finding_dict())
        self.assertEqual(draft.title, "Problem title")
        self.assertEqual(draft.severity, Severity.HIGH)
        self.assertEqual(draft.category, FindingCategory.SECURITY)
        self.assertEqual(draft.side, LineSide.TARGET)
        self.assertEqual(draft.certainty, Certainty.CONFIRMED)
        self.assertEqual(draft.line, 5)
        self.assertEqual(draft.confidence, 0.8)

    def test_aliases_are_normalised(self) -> None:
        cases = {
            "severity": ("Major", Severity.HIGH),
            "certainty": ("possible", Certainty.POTENTIAL),
            "side": ("new", LineSide.TARGET),
            "category": ("missing_tests", FindingCategory.MISSING_TESTS),
        }
        for field, (raw, expected) in cases.items():
            with self.subTest(field=field):
                draft = FindingDraft.model_validate(finding_dict(**{field: raw}))
                self.assertEqual(getattr(draft, field), expected)

        self.assertEqual(FindingDraft.model_validate(finding_dict(severity="minor")).severity, Severity.LOW)
        self.assertEqual(FindingDraft.model_validate(finding_dict(category="error-handling")).category, FindingCategory.ERROR_HANDLING)
        self.assertEqual(FindingDraft.model_validate(finding_dict(category="general")).category, FindingCategory.GENERAL_SUGGESTIONS)
        self.assertEqual(FindingDraft.model_validate(finding_dict(certainty="definite")).certainty, Certainty.CONFIRMED)
        self.assertEqual(FindingDraft.model_validate(finding_dict(side="old")).side, LineSide.BASE)

    def test_numeric_string_line_is_coerced(self) -> None:
        draft = FindingDraft.model_validate(finding_dict(line="14"))
        self.assertEqual(draft.line, 14)
        self.assertIsInstance(draft.line, int)

    def test_invalid_line_values_are_rejected(self) -> None:
        for bad in (0, -1, "14-15", "abc", None):
            with self.subTest(line=bad):
                with self.assertRaises(ValidationError):
                    FindingDraft.model_validate(finding_dict(line=bad))

    def test_confidence_must_be_between_zero_and_one(self) -> None:
        for bad in (-0.01, 1.01, "high"):
            with self.subTest(confidence=bad):
                with self.assertRaises(ValidationError):
                    FindingDraft.model_validate(finding_dict(confidence=bad))
        for good in (0, 0.0, 1, 1.0, "0.5"):
            with self.subTest(confidence=good):
                self.assertIn(FindingDraft.model_validate(finding_dict(confidence=good)).confidence, (0.0, 0.5, 1.0))

    def test_invalid_enum_words_are_rejected(self) -> None:
        for field, bad in (("severity", "catastrophic"), ("category", "performance"), ("certainty", "maybe"), ("side", "middle")):
            with self.subTest(field=field):
                with self.assertRaises(ValidationError):
                    FindingDraft.model_validate(finding_dict(**{field: bad}))

    def test_blank_required_text_is_rejected(self) -> None:
        for field in ("title", "description", "file_path", "code_evidence", "recommended_fix"):
            with self.subTest(field=field):
                with self.assertRaises(ValidationError):
                    FindingDraft.model_validate(finding_dict(**{field: "   "}))

    def test_unknown_extra_fields_are_ignored(self) -> None:
        draft = FindingDraft.model_validate(finding_dict(unknown_field="ignored", another=123))
        self.assertFalse(hasattr(draft, "unknown_field"))

    def test_missing_required_fields_are_rejected(self) -> None:
        for field in ("title", "description", "file_path", "line", "code_evidence", "recommended_fix"):
            with self.subTest(field=field):
                data = finding_dict()
                data.pop(field)
                with self.assertRaises(ValidationError):
                    FindingDraft.model_validate(data)

    def test_surrounding_whitespace_is_stripped(self) -> None:
        draft = FindingDraft.model_validate(finding_dict(title="  Trim me  ", file_path="  app.py  "))
        self.assertEqual(draft.title, "Trim me")
        self.assertEqual(draft.file_path, "app.py")


class CompositeDraftTests(unittest.TestCase):
    def test_findings_draft_defaults_to_empty_list(self) -> None:
        draft = FindingsDraft.model_validate({})
        self.assertEqual(draft.findings, [])
        self.assertEqual(draft.notes, "")

    def test_validation_error_exposes_all_bad_findings(self) -> None:
        payload = {
            "findings": [
                finding_dict(),
                finding_dict(severity="extreme"),
                finding_dict(line=0),
            ]
        }
        with self.assertRaises(ValidationError) as ctx:
            FindingsDraft.model_validate(payload)
        self.assertEqual(len(ctx.exception.errors()), 2)

    def test_change_understanding_draft_validates_and_cleans_lists(self) -> None:
        draft = ChangeUnderstandingDraft.model_validate(
            {
                "purpose": "  Improve validation.  ",
                "file_summaries": [{"file_path": "app.py", "change_type": "modified", "summary": "Better input checks."}],
                "important_changes": "  one change  ",
                "risk_findings": [finding_dict()],
            }
        )
        self.assertEqual(draft.purpose, "Improve validation.")
        self.assertEqual(draft.important_changes, ["one change"])
        self.assertEqual(len(draft.risk_findings), 1)
        self.assertEqual(draft.file_summaries[0].file_path, "app.py")

    def test_change_understanding_requires_purpose(self) -> None:
        with self.assertRaises(ValidationError):
            ChangeUnderstandingDraft.model_validate({"file_summaries": []})

    def test_final_review_draft_normalises_assessments(self) -> None:
        draft = FinalReviewDraft.model_validate(
            {
                "summary": "Looks fine.",
                "key_risks": ["risk one", " ", "risk two"],
                "recommendations": "do this",
                "assessments": [
                    {"finding_id": "F-01", "severity": "Major", "confidence": 0.9, "certainty": "possible"},
                    {"finding_id": "F-02", "severity": "low", "confidence": 0.4, "certainty": ""},
                ],
            }
        )
        self.assertEqual(draft.key_risks, ["risk one", "risk two"])
        self.assertEqual(draft.recommendations, ["do this"])
        self.assertEqual(draft.assessments[0].severity, Severity.HIGH)
        self.assertEqual(draft.assessments[0].certainty, Certainty.POTENTIAL)
        self.assertIsNone(draft.assessments[1].certainty)
        self.assertEqual(draft.assessments[1].severity, Severity.LOW)
        parsed = FinalAssessment.model_validate({"finding_id": "F-03", "severity": "low", "confidence": 0})
        self.assertEqual(parsed.confidence, 0.0)

    def test_final_review_draft_rejects_bad_assessment(self) -> None:
        with self.assertRaises(ValidationError):
            FinalReviewDraft.model_validate(
                {"summary": "x", "assessments": [{"finding_id": "F-01", "severity": "low", "confidence": 2}]}
            )


class FinalModelTests(unittest.TestCase):
    def test_enum_orders_are_complete(self) -> None:
        self.assertEqual(
            [category.value for category in CATEGORY_ORDER],
            ["Bugs", "Security", "Error Handling", "Missing Tests", "General Suggestions"],
        )
        self.assertEqual(len(SEVERITY_RANK), len(Severity))
        self.assertLess(SEVERITY_RANK[Severity.LOW], SEVERITY_RANK[Severity.CRITICAL])

    def test_review_finding_has_id_location_and_line_fields(self) -> None:
        candidate = FindingCandidate.model_validate(
            {
                **finding_dict(),
                "category": "Security",
                "side": "target",
                "line": 5,
                "base_line": None,
                "target_line": 5,
                "source_agent": "security-review",
            }
        )
        finding = ReviewFinding(id="F-01", **candidate.model_dump())
        self.assertEqual(finding.id, "F-01")
        self.assertEqual(finding.location, "app.py:5")
        self.assertEqual(finding.target_line, 5)
        self.assertIsNone(finding.base_line)
        self.assertEqual(finding.source_agent, "security-review")

    def test_final_review_properties_and_category_filtering(self) -> None:
        def make_finding(identifier: str, category: str, certainty: str) -> ReviewFinding:
            return ReviewFinding.model_validate(
                {
                    **finding_dict(category=category, certainty=certainty),
                    "line": 5,
                    "base_line": None,
                    "target_line": 5,
                    "source_agent": "test",
                    "id": identifier,
                }
            )

        review = FinalReview(
            summary="Summary",
            findings=[
                make_finding("F-01", "Security", "confirmed"),
                make_finding("F-02", "Security", "potential"),
                make_finding("F-03", "Missing Tests", "potential"),
            ],
            agent_runs=[AgentRun(agent="security-review", status=AgentStatus.COMPLETED, duration_seconds=1.2)],
        )
        self.assertEqual(review.finding_count, 3)
        self.assertEqual([f.id for f in review.confirmed_findings], ["F-01"])
        self.assertEqual([f.id for f in review.potential_findings], ["F-02", "F-03"])
        self.assertEqual([f.id for f in review.findings_in_category(FindingCategory.SECURITY)], ["F-01", "F-02"])
        self.assertTrue(review.complete)
        self.assertFalse(review.empty_diff)

    def test_file_summary_requires_fields(self) -> None:
        summary = FileSummary(file_path="app.py", change_type="modified", summary="Changed.")
        self.assertEqual(summary.file_path, "app.py")
        with self.assertRaises(ValidationError):
            FileSummary.model_validate({"file_path": "app.py"})

    def test_phase5_quality_models_have_audit_fields_and_defaults(self) -> None:
        decision = QualityDecision(
            title="Unsafe call",
            file_path="app.py",
            line=5,
            category="Security",
            source_agent="security-review",
            chunk_index=2,
            stage="confidence-threshold",
            action=QualityAction.PRESERVED,
            original_value="severity=high; confidence=0.20; certainty=potential",
            adjusted_value="severity=high; confidence=0.20; certainty=potential",
            explanation="Security finding preserved.",
            field="finding",
        )
        self.assertEqual(decision.action, QualityAction.PRESERVED)
        self.assertEqual(decision.chunk_index, 2)
        self.assertEqual(decision.source_agent, "security-review")
        self.assertEqual(decision.original_value, decision.adjusted_value)

        rejection = RejectedFinding(
            title="Invented",
            file_path="ghost.py",
            line=1,
            category="Security",
            stage="evidence-validation",
            reason="Not in the diff.",
            source_agent="security-review",
            chunk_index=3,
        )
        self.assertEqual(rejection.chunk_index, 3)
        self.assertEqual(rejection.source_agent, "security-review")

        review = FinalReview(summary="Summary")
        self.assertEqual(review.quality_decisions, [])
        self.assertEqual(review.quality_rejected_findings, 0)
        self.assertEqual(review.trimmed_findings, 0)

        chunk = ChunkRun(index=1, status=ChunkStatus.COMPLETED, attempts=1)
        self.assertEqual(chunk.quality_rejected_findings, 0)
        self.assertEqual(chunk.trimmed_findings, 0)

    def test_review_finding_chunk_attribution_labels(self) -> None:
        candidate = FindingCandidate.model_validate(finding_dict(source_agent="security-review"))
        with_chunk = ReviewFinding(id="F-01", source_chunk=2, **candidate.model_dump())
        without_chunk = ReviewFinding(id="F-02", **candidate.model_dump())
        self.assertEqual(with_chunk.source_chunk, 2)
        self.assertEqual(with_chunk.chunk_label, "chunk 2")
        self.assertIsNone(without_chunk.source_chunk)
        self.assertEqual(without_chunk.chunk_label, "chunk unknown")


if __name__ == "__main__":
    unittest.main()
