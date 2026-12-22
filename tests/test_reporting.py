"""Phase 7 reporting tests: structured builders, JSON, Markdown and HTML output."""

from __future__ import annotations

import json
import re
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from reviewguard import __version__
from reviewguard.agents.schemas import (
    AgentError,
    FinalReview,
    QualityAction,
    QualityDecision,
    RejectedFinding,
    ReviewFinding,
    ReviewStatus,
)
from reviewguard.benchmarking.models import (
    BenchmarkCaseResult,
    BenchmarkCaseStatus,
    BenchmarkMetrics,
    BenchmarkRun,
    BenchmarkRunStatus,
    MatchDecision,
    MatchingResult,
)
from reviewguard.reporting import (
    FILE_EXTENSIONS,
    MIME_TYPES,
    ReportDocument,
    ReportParseError,
    build_benchmark_report,
    build_html_report,
    build_json_report,
    build_markdown_report,
    build_report,
    build_review_report,
    parse_json_report,
    render_html,
    render_json,
    render_markdown,
    report_formats,
)
from reviewguard.reporting.report_builder import grouping_helper_severity_order
from reviewguard.storage import Database, ReviewRepository
from tests.test_storage import (
    make_benchmark_run,
    make_case,
    make_finding,
    make_review,
    make_settings,
)

XSS_SCRIPT = "<script>alert('xss')</script>"
XSS_IMG = '<img src=x onerror="alert(1)">'
XSS_SVG = '"><svg/onload=alert(2)>'


def _xss_review_final() -> FinalReview:
    finding = make_finding("F-01", title=f"High {XSS_SCRIPT}", severity="high")
    finding = finding.model_copy(
        update={
            "description": f"Description {XSS_IMG}",
            "code_evidence": f'eval("{XSS_SCRIPT}")',
            "recommended_fix": f"Fix {XSS_SVG}",
            "file_path": "src/<b>odd</b>.py",
        }
    )
    low = make_finding("F-02", title="Low severity note", severity="low", category="General Suggestions")
    rejected = RejectedFinding(
        title=f"Rejected {XSS_SCRIPT}",
        file_path="app.py",
        line=3,
        category="Security",
        stage="evidence-validation",
        reason=f"Reason {XSS_IMG}",
        source_agent="security-review",
        chunk_index=1,
    )
    decision = QualityDecision(
        title=f"Decision {XSS_SCRIPT}",
        file_path="app.py",
        line=5,
        category="Security",
        source_agent="security-review",
        chunk_index=1,
        stage="quality",
        action=QualityAction.ACCEPTED,
        original_value=f"orig {XSS_IMG}",
        adjusted_value=f"adj {XSS_SVG}",
        explanation=f"Explanation {XSS_SCRIPT}",
        field="confidence",
        kept_location="app.py:5",
    )
    return make_review(findings=[low, finding], summary=f"Summary {XSS_SCRIPT} {XSS_IMG}").model_copy(
        update={
            "rejected_details": [rejected],
            "quality_decisions": [decision],
            "key_risks": [f"Risk {XSS_SCRIPT}"],
            "recommendations": [f"Recommendation {XSS_IMG}"],
            "limitations": [f"Limitation {XSS_SCRIPT}"],
            "errors": [AgentError(agent="security-review", error_type="Err", message=f"Message {XSS_SVG}")],
            "model": "model-<script>",
        }
    )


def _xss_benchmark_run() -> BenchmarkRun:
    case = make_case("case-xss")
    matching = MatchingResult(
        matches=[
            MatchDecision(
                matched=True,
                ground_truth_index=0,
                predicted_id="F-01",
                predicted_file="mod.py",
                predicted_line=2,
                predicted_category="Error Handling",
                ground_truth_file="mod.py",
                ground_truth_line_start=2,
                ground_truth_line_end=2,
                ground_truth_category="Error Handling",
                reason=f"matched {XSS_SCRIPT}",
            )
        ],
        unmatched_predictions=[
            MatchDecision(
                matched=False,
                predicted_id="F-02",
                predicted_file="other.py",
                predicted_line=9,
                predicted_category="Security",
                reason=f"False positive {XSS_IMG}",
            )
        ],
        unmatched_ground_truth=[
            MatchDecision(
                matched=False,
                ground_truth_index=1,
                ground_truth_file="missed.py",
                ground_truth_line_start=4,
                ground_truth_line_end=4,
                ground_truth_category="Bugs",
                reason=f"False negative {XSS_SCRIPT}",
            )
        ],
    )
    case = case.model_copy(
        update={
            "matching": matching,
            "findings": [{"id": "F-01", "title": f"Bench finding {XSS_SCRIPT}", "severity": "high"}],
            "review_summary": f"Review summary {XSS_IMG}",
            "description": f"Case description {XSS_SVG}",
            "rejected_details": [
                RejectedFinding(
                    title=f"Bench rejected {XSS_SCRIPT}",
                    file_path="mod.py",
                    line=2,
                    stage="quality",
                    reason=f"Bench reason {XSS_IMG}",
                )
            ],
        }
    )
    failed_case = make_case("case-failed").model_copy(
        update={
            "status": BenchmarkCaseStatus.FAILED,
            "complete": False,
            "metrics": BenchmarkMetrics(),
            "findings": [],
            "error_message": f"Failure {XSS_SCRIPT}",
        }
    )
    run = make_benchmark_run("bench-xss", cases=[case, failed_case])
    run = run.model_copy(
        update={
            "dataset_name": f"Dataset {XSS_IMG}",
            "model": f"model-{XSS_SCRIPT}",
            "complete": False,
            "status": BenchmarkRunStatus.INCOMPLETE,
            "errors": [f"Benchmark error {XSS_SCRIPT}"],
            "limitations": [f"Benchmark limitation {XSS_SVG}"],
            "config": {"model": f"model-{XSS_SCRIPT}", "nested": {"note": XSS_IMG}},
        }
    )
    return run


def _tag_attributes(html_text: str) -> list[tuple[str, dict[str, str]]]:
    tags = []
    for match in re.finditer(r"<([a-zA-Z][a-zA-Z0-9]*)\b([^>]*)>", html_text):
        attrs: dict[str, str] = {}
        for attr in re.finditer(r"([a-zA-Z_:][-a-zA-Z0-9_:.]*)\s*=\s*(\"[^\"]*\"|'[^']*'|[^\s>]+)", match.group(2)):
            attrs[attr.group(1).lower()] = attr.group(2)
        tags.append((match.group(1).lower(), attrs))
    return tags


class ReviewReportTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.settings = make_settings(self.tmp)
        self.settings_with_token = replace(self.settings, github_token="ghp_SUPERSECRETTOKEN123")
        self.database = Database(self.settings.database_path)
        self.addCleanup(self.database.close)
        self.repo = ReviewRepository(self.database)
        from tests.agent_test_helpers import make_comparison

        self.comparison = make_comparison()
        self.record = self.repo.save_review(
            self.comparison,
            _xss_review_final(),
            settings=self.settings_with_token,
            source=type(
                "Source",
                (),
                {"root": self.tmp / f"repo-{XSS_SCRIPT}"},
            )(),
            started_at="2026-12-19T10:00:00+00:00",
            completed_at="2026-12-19T10:00:05+00:00",
        )

    def test_build_review_report_contains_all_required_sections_and_no_secrets(self) -> None:
        report = build_review_report(self.record, generated_at="2026-12-19T12:00:00+00:00")
        self.assertIsInstance(report, ReportDocument)
        self.assertEqual(report.report_type, "review")
        self.assertEqual(report.status, "complete")
        self.assertEqual(report.metadata["app_version"], __version__)
        self.assertEqual(report.metadata["review_id"], self.record.review_id)
        self.assertEqual(report.metadata["generated_at"], "2026-12-19T12:00:00+00:00")
        self.assertTrue(report.complete)
        self.assertEqual(report.model, "model-<script>")
        self.assertEqual(report.repository["name"], self.record.repository_name)
        self.assertEqual(report.commits["base"]["sha"], self.comparison.base.sha)
        self.assertEqual(report.commits["target"]["sha"], self.comparison.target.sha)
        self.assertIn("ollama_model", report.config)
        self.assertEqual(len(report.findings), 2)
        self.assertEqual(len(report.rejected_findings), 1)
        self.assertEqual(len(report.quality_decisions), 1)
        self.assertEqual(len(report.agent_runs), 2)
        self.assertEqual(len(report.chunks), 1)
        self.assertEqual(report.metrics["finding_count"], 2)
        self.assertEqual(report.metrics["severity_counts"]["high"], 1)
        self.assertEqual(report.metrics["severity_counts"]["low"], 1)
        self.assertIsNotNone(report.understanding)
        self.assertEqual(len(report.errors), 1)
        self.assertEqual(report.limitations, ["Limitation <script>alert('xss')</script>"])
        self.assertEqual(report.metadata["report_type"], "review")

        self.assertEqual(build_report(self.record).report_type, "review")
        self.assertEqual(build_report(self.record).findings, report.findings)
        self.assertEqual(build_report(self.record.model_dump(mode="json")).report_type, "review")
        self.assertEqual(build_report(report).model_dump(), report.model_dump())

        formats = report_formats(self.record)
        self.assertEqual(set(formats), {"json", "markdown", "html"})
        for payload in formats.values():
            self.assertIsInstance(payload, str)
            self.assertNotIn("ghp_SUPERSECRETTOKEN123", payload)
            self.assertNotIn("github_token", payload)

    def test_json_round_trip_and_invalid_json_errors(self) -> None:
        report = build_review_report(self.record, generated_at="2026-12-19T12:00:00+00:00")
        payload = render_json(report)
        parsed_raw = json.loads(payload)
        self.assertEqual(parsed_raw["report_type"], "review")
        self.assertEqual(parsed_raw["metadata"]["review_id"], self.record.review_id)
        self.assertEqual(parsed_raw["findings"][0]["title"], "Low severity note")
        self.assertEqual(parsed_raw["false_positives"], [])
        self.assertEqual(parsed_raw["false_negatives"], [])
        self.assertEqual(parsed_raw["benchmark"], {})

        restored = parse_json_report(payload)
        self.assertEqual(restored.model_dump(mode="json"), report.model_dump(mode="json"))
        self.assertEqual(render_json(restored), payload)

        with self.assertRaises(ReportParseError):
            parse_json_report("{not-json")
        with self.assertRaises(ReportParseError):
            parse_json_report("[]")
        with self.assertRaises(ReportParseError):
            parse_json_report('{"status": "complete"}')
        with self.assertRaises(ReportParseError):
            parse_json_report(None)  # type: ignore[arg-type]

    def test_markdown_sections_are_readable_and_status_distinct(self) -> None:
        markdown = render_markdown(build_review_report(self.record))
        for section in (
            "# Review Report",
            "## Executive summary",
            "## Repository and commits",
            "## Findings by severity",
            "### High (1)",
            "### Low (1)",
            "## Rejected findings",
            "## Quality decisions",
            "## Agent and chunk status",
            "### Agent runs",
            "### Review chunks",
            "## Configuration",
            "## Errors",
            "## Limitations",
            "**Code evidence:**",
        ):
            self.assertIn(section, markdown, section)
        self.assertIn("| Status | **COMPLETE** |", markdown)
        self.assertLess(markdown.index("### High (1)"), markdown.index("### Low (1)"))
        self.assertIn("Reason &lt;img src=x onerror=\"alert(1)\"&gt;", markdown)
        self.assertIn("| accepted |", markdown)
        self.assertIn("Explanation &lt;script&gt;alert('xss')&lt;/script&gt;", markdown)
        self.assertIn("security-review", markdown)
        self.assertIn("Limitation &lt;script&gt;alert('xss')&lt;/script&gt;", markdown)
        # Raw script tags are escaped in Markdown text; inside a fenced code
        # block evidence stays verbatim and is not markup.
        markdown_text = re.sub(r"```.*?```", "", markdown, flags=re.DOTALL)
        self.assertNotIn(XSS_SCRIPT, markdown_text)
        self.assertNotIn(XSS_IMG, markdown_text)
        self.assertIn("```text", markdown)

        partial = build_review_report(
            self.record.model_copy(
                update={
                    "status": ReviewStatus.PARTIAL,
                    "complete": False,
                    "findings": [],
                    "rejected_details": [],
                    "quality_decisions": [],
                    "agent_runs": [],
                    "chunks": [],
                    "understanding": None,
                    "errors": [],
                    "limitations": [],
                    "settings": {},
                }
            )
        )
        partial_md = render_markdown(partial)
        self.assertIn("PARTIAL", partial_md)
        self.assertIn("not all agents/chunks completed", partial_md)
        self.assertIn("No accepted findings were recorded", partial_md)
        self.assertIn("No rejected findings were recorded", partial_md)
        self.assertIn("No configuration metadata was recorded", partial_md)

        failed_md = render_markdown(
            build_review_report(
                self.record.model_copy(update={"status": ReviewStatus.FAILED, "complete": False})
            )
        )
        self.assertIn("| Status | **FAILED** |", failed_md)
        self.assertNotIn("**PARTIAL**", failed_md)

        empty_md = render_markdown(
            build_review_report(
                self.record.model_copy(
                    update={
                        "status": ReviewStatus.EMPTY,
                        "empty_diff": True,
                        "findings": [],
                    }
                )
            )
        )
        self.assertIn("EMPTY (no changes)", empty_md)

        with self.assertRaises(TypeError):
            build_report(object())
        with self.assertRaises((TypeError, ValueError)):
            build_review_report({"not": "a review"})

    def test_html_is_self_contained_printable_and_xss_safe(self) -> None:
        html_text = render_html(build_review_report(self.record))
        self.assertTrue(html_text.startswith("<!DOCTYPE html>"))
        self.assertIn('<html lang="en">', html_text)
        self.assertIn("<style>", html_text)
        self.assertIn("@media print", html_text)
        self.assertIn("page-break-inside: avoid", html_text)
        self.assertIn('name="viewport"', html_text)
        self.assertIn("Review Report - ", html_text)
        self.assertIn("Executive summary", html_text)
        self.assertIn("Repository and commits", html_text)
        self.assertIn("Findings by severity", html_text)
        self.assertIn("Rejected findings", html_text)
        self.assertIn("Quality decisions", html_text)
        self.assertIn("Agent and chunk status", html_text)
        self.assertIn("Configuration", html_text)
        self.assertIn("Errors", html_text)
        self.assertIn("Limitations", html_text)
        self.assertIn("COMPLETE", html_text)

        # No scripts, event handlers or external resources.
        tags = _tag_attributes(html_text)
        self.assertFalse(any(name == "script" for name, _ in tags))
        self.assertFalse(any(name == "link" for name, _ in tags))
        self.assertFalse(any(name == "iframe" for name, _ in tags))
        for name, attrs in tags:
            self.assertFalse(
                any(attr.startswith("on") for attr in attrs),
                f"event handler found on <{name}>: {attrs}",
            )
            for attr in ("src", "href", "srcset", "action"):
                if attr in attrs:
                    self.assertFalse(
                        attrs[attr].strip("\"'").lower().startswith(("http://", "https://", "//", "javascript:")),
                        f"external/script URL in <{name} {attr}={attrs[attr]}>",
                    )
        lowered = html_text.lower()
        self.assertNotIn("http://", lowered)
        self.assertNotIn("https://", lowered)
        self.assertNotIn("@import", lowered)
        self.assertNotIn("url(", lowered)
        # Untrusted values are escaped and never appear as raw markup.
        for payload in (XSS_SCRIPT, XSS_IMG, XSS_SVG):
            self.assertNotIn(payload, html_text)
        self.assertIn("&lt;script&gt;alert(&#x27;xss&#x27;)&lt;/script&gt;", html_text)
        self.assertIn("&lt;img src=x onerror=&quot;alert(1)&quot;&gt;", html_text)
        self.assertIn("&lt;b&gt;odd&lt;/b&gt;.py", html_text)
        # Escaped payloads survive JSON round-trip unchanged.
        restored = parse_json_report(report_formats(self.record)["json"])
        self.assertEqual(restored.findings[1]["title"], f"High {XSS_SCRIPT}")

    def test_html_distinguishes_partial_failed_empty_and_complete(self) -> None:
        base = build_review_report(self.record)
        complete_html = render_html(base)
        self.assertIn('class="badge badge-complete"', complete_html)
        self.assertIn('class="badge badge-complete">COMPLETE</span>', complete_html)
        self.assertIn("<td>COMPLETE</td>", complete_html)

        partial_html = render_html(
            base.model_copy(update={"status": "partial", "complete": False, "status_label": "PARTIAL"})
        )
        self.assertIn('class="badge badge-partial"', partial_html)
        self.assertIn("not a complete review", partial_html)

        failed_html = render_html(
            base.model_copy(update={"status": "failed", "complete": False, "status_label": "FAILED"})
        )
        self.assertIn('class="badge badge-failed"', failed_html)
        self.assertIn("FAILED", failed_html)

        empty_html = render_html(
            base.model_copy(update={"status": "empty", "complete": True, "status_label": "EMPTY"})
        )
        self.assertIn('class="badge badge-empty"', empty_html)
        self.assertIn("EMPTY", empty_html)

    def test_missing_optional_fields_render_placeholders_in_all_formats(self) -> None:
        minimal = ReportDocument.model_validate({"report_type": "review", "status": "complete"})
        formats = {
            "json": render_json(minimal),
            "markdown": render_markdown(minimal),
            "html": render_html(minimal),
        }
        self.assertEqual(json.loads(formats["json"])["findings"], [])
        self.assertEqual(json.loads(formats["json"])["limitations"], [])
        self.assertIn("No summary was recorded.", formats["markdown"])
        self.assertIn("No accepted findings were recorded", formats["markdown"])
        self.assertIn("No errors were recorded", formats["markdown"])
        self.assertIn("No limitations were recorded", formats["markdown"])

        restored = parse_json_report(formats["json"])
        self.assertEqual(restored.report_type, "review")
        self.assertFalse(restored.complete)
        self.assertIn("No summary was recorded.", formats["html"])
        self.assertNotIn("None", formats["html"])

        benchmark_min = ReportDocument.model_validate({"report_type": "benchmark", "status": "incomplete"})
        bench_md = render_markdown(benchmark_min)
        self.assertIn("No summary recorded.", bench_md)
        self.assertIn("No false positives were recorded.", bench_md)
        self.assertIn("No benchmark case details were recorded.", bench_md)
        bench_html = render_html(benchmark_min)
        self.assertIn("Benchmark Report", bench_html)
        self.assertIn("INCOMPLETE", bench_html)

    def test_helpers_and_format_constants(self) -> None:
        self.assertEqual(
            grouping_helper_severity_order(), ("critical", "high", "medium", "low", "info")
        )
        self.assertEqual(FILE_EXTENSIONS, {"json": ".json", "markdown": ".md", "html": ".html"})
        self.assertEqual(MIME_TYPES["json"], "application/json")
        self.assertEqual(MIME_TYPES["markdown"], "text/markdown")
        self.assertEqual(MIME_TYPES["html"], "text/html")
        self.assertTrue(build_json_report(self.record).startswith("{"))
        self.assertTrue(build_markdown_report(self.record).startswith("# Review Report"))
        self.assertTrue(build_html_report(self.record).startswith("<!DOCTYPE html>"))
        self.assertEqual(build_report(self.record, generated_at="2026-01-01T00:00:00+00:00").metadata["generated_at"], "2026-01-01T00:00:00+00:00")
        self.assertIn("unknown-setting", render_markdown(ReportDocument(report_type="review", config={"unknown-setting": "value", "nested": {"a": 1}})))


class BenchmarkReportTests(unittest.TestCase):
    def setUp(self) -> None:
        self.run = _xss_benchmark_run()
        self.report = build_benchmark_report(self.run, generated_at="2026-12-19T12:00:00+00:00")

    def test_benchmark_report_fields_metrics_fp_fn_errors_limitations(self) -> None:
        report = self.report
        self.assertEqual(report.report_type, "benchmark")
        self.assertEqual(report.status, "incomplete")
        self.assertFalse(report.complete)
        self.assertEqual(report.metadata["run_id"], "bench-xss")
        self.assertEqual(report.metadata["dataset_id"], "ds")
        self.assertEqual(report.metrics["tp"], 1)
        self.assertEqual(report.metrics["false_positive_count"], 1)
        self.assertEqual(report.metrics["false_negative_count"], 1)
        self.assertEqual(len(report.findings), 1)
        self.assertEqual(len(report.rejected_findings), 1)
        self.assertEqual(len(report.false_positives), 1)
        self.assertEqual(len(report.false_negatives), 1)
        self.assertEqual(report.false_positives[0]["case_id"], "case-xss")
        self.assertIn("other.py:9", report.false_positives[0]["location"])
        self.assertEqual(report.false_negatives[0]["ground_truth_location"], "missed.py:4-4")
        self.assertEqual(report.counts["completed_cases"], 1)
        self.assertEqual(report.counts["total_cases"], 2)
        self.assertEqual(report.counts["failed_cases"], 1)
        self.assertEqual(report.benchmark["dataset_name"], f"Dataset {XSS_IMG}")
        self.assertEqual(len(report.benchmark["cases"]), 2)
        self.assertEqual(len(report.errors), 1)
        self.assertEqual(len(report.limitations), 1)
        self.assertEqual(report.config["nested"]["note"], XSS_IMG)

        self.assertEqual(build_report(self.run).report_type, "benchmark")
        self.assertEqual(build_report(self.run.model_dump(mode="json")).report_type, "benchmark")

    def test_benchmark_markdown_and_html_outputs(self) -> None:
        markdown = render_markdown(self.report)
        for section in (
            "# Benchmark Report",
            "## Executive summary",
            "## Dataset and configuration",
            "### Reproducibility",
            "## Benchmark metrics",
            "### False positives",
            "### False negatives",
            "## Cases",
            "## Errors",
            "## Limitations",
            "INCOMPLETE",
            "| Precision | 1.0000 |",
        ):
            if section == "### Reproducibility":
                # The synthetic run has reproducibility metadata.
                self.assertIn(section, markdown)
            else:
                self.assertIn(section, markdown, section)
        self.assertNotIn(XSS_SCRIPT, markdown)
        self.assertNotIn(XSS_IMG, markdown)

        html_text = render_html(self.report)
        self.assertTrue(html_text.startswith("<!DOCTYPE html>"))
        self.assertIn("Benchmark Report", html_text)
        self.assertIn("INCOMPLETE", html_text)
        self.assertIn("Benchmark metrics", html_text)
        self.assertIn("False positives", html_text)
        self.assertIn("False negatives", html_text)
        self.assertIn("Reproducibility", html_text)
        self.assertIn("Benchmark limitation", html_text)
        tags = _tag_attributes(html_text)
        self.assertFalse(any(name == "script" for name, _ in tags))
        for name, attrs in tags:
            self.assertFalse(any(attr.startswith("on") for attr in attrs))
        for payload in (XSS_SCRIPT, XSS_IMG, XSS_SVG):
            self.assertNotIn(payload, html_text)
        self.assertNotIn("http://", html_text.lower())
        self.assertNotIn("https://", html_text.lower())

        formats = report_formats(self.run)
        self.assertEqual(set(formats), {"json", "markdown", "html"})
        restored = parse_json_report(formats["json"])
        self.assertEqual(restored.report_type, "benchmark")
        self.assertEqual(restored.findings, self.report.findings)
        self.assertEqual(render_json(restored), formats["json"])

    def test_failed_and_complete_benchmark_statuses_render_differently(self) -> None:
        complete_run = make_benchmark_run("bench-complete", cases=[make_case()])
        complete = build_benchmark_report(complete_run)
        self.assertEqual(complete.status, "complete")
        self.assertTrue(complete.complete)
        self.assertIn('class="badge badge-complete"', render_html(complete))
        self.assertIn("| Status | **COMPLETE** |", render_markdown(complete))

        failed_run = make_benchmark_run(
            "bench-failed", complete=False, cases=[make_case("only").model_copy(update={"status": BenchmarkCaseStatus.FAILED, "complete": False})]
        ).model_copy(update={"status": BenchmarkRunStatus.FAILED, "errors": ["fatal"]})
        failed = build_benchmark_report(failed_run)
        self.assertEqual(failed.status, "failed")
        self.assertFalse(failed.complete)
        failed_html = render_html(failed)
        self.assertIn('class="badge badge-failed"', failed_html)
        self.assertIn("not complete", failed_html)
        self.assertIn("| Status | **FAILED** |", render_markdown(failed))

        incomplete_html = render_html(self.report)
        self.assertNotIn('class="badge badge-complete"', incomplete_html)
        self.assertIn('class="badge badge-incomplete">INCOMPLETE', incomplete_html)
        self.assertNotEqual(render_markdown(failed), render_markdown(self.report))


if __name__ == "__main__":
    unittest.main()
