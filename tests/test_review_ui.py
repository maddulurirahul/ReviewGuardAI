"""UI tests for the Phase 3 AI review panel using Streamlit's AppTest (no live model).

These tests never call Ollama: ``reviewguard.ui.review.run_review`` is replaced
with a scripted fake (or, in the integration test, the real pipeline with a
mocked LLM). They are meant to be run one test per process on low-RAM machines.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from reviewguard.ui.review import _code, _md
from tests.test_git_manager import GIT_EXE, build_sample_history, init_repo

# ---------------------------------------------------------------------------
# Standalone AI review panel (fake review engine)
# ---------------------------------------------------------------------------
PANEL_SCRIPT = r'''
import tempfile
from pathlib import Path

import streamlit as st

import reviewguard.ui.review as review_ui
from reviewguard.agents.schemas import (
    AgentError,
    AgentRun,
    AgentStatus,
    ChangeUnderstanding,
    FileSummary,
    FinalReview,
    ReviewFinding,
)
from reviewguard.analysis.diff_analyzer import analyze_diff
from reviewguard.config import Settings
from reviewguard.integrations.repository import CommitComparison, CommitInfo

DIFF = """diff --git a/app.py b/app.py
--- a/app.py
+++ b/app.py
@@ -1,2 +1,3 @@
 import os
-x = 1
+return os.system(cmd)
"""


def build_comparison():
    base = CommitInfo(sha="a" * 40, title="Base", author="T", date="2026-01-01T00:00:00+00:00", message="Base")
    target = CommitInfo(sha="b" * 40, title="Target", author="T", date="2026-01-02T00:00:00+00:00", message="Target")
    return CommitComparison(base=base, target=target, raw_diff=DIFF, analysis=analyze_diff(DIFF))


def make_finding(
    fid,
    category,
    title,
    *,
    severity="high",
    confidence=0.85,
    certainty="confirmed",
    side="target",
    line=3,
    base_line=None,
    target_line=3,
    file_path="app.py",
    evidence="return os.system(cmd)",
    fix="Use subprocess.run with shell=False.",
    source="security-review",
    description="User input reaches the shell.",
):
    return ReviewFinding(
        id=fid,
        category=category,
        title=title,
        description=description,
        file_path=file_path,
        line=line,
        side=side,
        base_line=base_line,
        target_line=target_line,
        severity=severity,
        confidence=confidence,
        certainty=certainty,
        code_evidence=evidence,
        recommended_fix=fix,
        source_agent=source,
    )


def make_review(model):
    security = make_finding("F-01", "Security", "User input reaches os.system")
    error = make_finding(
        "F-02",
        "Error Handling",
        "divide() does not handle b == 0",
        severity="medium",
        confidence=0.6,
        certainty="potential",
        side="base",
        line=2,
        base_line=2,
        target_line=None,
        file_path="gone.py",
        evidence="old_call()",
        fix="Validate the denominator.",
        source="error-handling-review",
        description="Division by zero is possible.",
    )
    understanding = ChangeUnderstanding(
        purpose="Run shell commands from user input.",
        file_summaries=[FileSummary(file_path="app.py", change_type="modified", summary="Runs os.system.")],
        important_changes=["Command execution added"],
    )
    return FinalReview(
        summary="The change introduces a shell command risk.",
        findings=[security, error],
        understanding=understanding,
        category_counts={"Bugs": 0, "Security": 1, "Error Handling": 1, "Missing Tests": 0, "General Suggestions": 0},
        key_risks=["Shell command uses untrusted input"],
        recommendations=["Use subprocess with a list of arguments"],
        duplicates_removed=1,
        rejected_findings=2,
        inspected_test_files=["tests/test_app.py"],
        test_inspection_complete=True,
        limitations=[],
        agent_runs=[
            AgentRun(agent="change-understanding", status=AgentStatus.COMPLETED, duration_seconds=0.5),
            AgentRun(agent="security-review", status=AgentStatus.COMPLETED, duration_seconds=1.5, detail="1 finding"),
            AgentRun(agent="error-handling-review", status=AgentStatus.COMPLETED, duration_seconds=1.0),
            AgentRun(agent="test-coverage-review", status=AgentStatus.COMPLETED, duration_seconds=1.2),
            AgentRun(agent="final-review", status=AgentStatus.COMPLETED, duration_seconds=0.8),
        ],
        errors=[],
        failed_agents=[],
        skipped_agents=[],
        complete=True,
        empty_diff=False,
        model=model,
        base_sha="a" * 40,
        target_sha="b" * 40,
        duration_seconds=5.0,
    )


def make_incomplete_review(model):
    base = make_review(model)
    return base.model_copy(
        update={
            "summary": "INCOMPLETE REVIEW - these agent(s) failed or were skipped: security-review.\nPartial summary.",
            "complete": False,
            "failed_agents": ["security-review"],
            "skipped_agents": ["final-review"],
            "findings": [],
            "category_counts": {},
            "key_risks": [],
            "recommendations": [],
            "test_inspection_complete": False,
            "inspected_test_files": [],
            "limitations": [
                "Review is incomplete: AgentError in security-review.",
                "Test file inspection was incomplete, so missing-test findings were downgraded.",
            ],
            "agent_runs": [
                AgentRun(agent="change-understanding", status=AgentStatus.COMPLETED, duration_seconds=0.5),
                AgentRun(
                    agent="security-review",
                    status=AgentStatus.FAILED,
                    duration_seconds=0.2,
                    detail="LLMResponseError: invalid JSON",
                ),
                AgentRun(
                    agent="final-review",
                    status=AgentStatus.SKIPPED,
                    duration_seconds=0.0,
                    detail="Skipped because Ollama was unreachable.",
                ),
            ],
            "errors": [AgentError(agent="security-review", error_type="LLMResponseError", message="invalid JSON")],
        }
    )


def make_empty_review(model):
    return FinalReview(
        summary="No changes were found between the selected commits, so there is nothing to review.",
        empty_diff=True,
        complete=True,
        model=model,
        base_sha="a" * 40,
        target_sha="a" * 40,
        agent_runs=[AgentRun(agent="change-understanding", status=AgentStatus.SKIPPED, detail="The diff is empty.")],
    )


def make_no_findings_review(model):
    base = make_review(model)
    return base.model_copy(
        update={
            "summary": "Only harmless formatting changes were found.",
            "findings": [],
            "category_counts": {},
            "key_risks": [],
            "recommendations": [],
            "duplicates_removed": 0,
            "rejected_findings": 0,
            "limitations": [],
            "understanding": None,
        }
    )


comparison = st.session_state.setdefault("test_comparison", build_comparison())
settings = Settings(
    app_env="testing",
    log_level="INFO",
    log_dir=Path(tempfile.gettempdir()) / "rg-ui-review-test",
    ollama_host="http://localhost:11434",
    ollama_model="llama3.2:1b",
    ollama_timeout=5.0,
    ollama_review_timeout=180.0,
)


def fake_run_review(comparison, *, settings, model, source, **kwargs):
    calls = st.session_state.setdefault("fake_calls", [])
    calls.append(
        {
            "model": model,
            "source_is_object": source is not None,
            "timeout": settings.ollama_review_timeout,
            "kwargs": sorted(kwargs),
        }
    )
    mode = st.session_state.get("test_mode", "complete")
    if mode == "raise":
        raise RuntimeError("engine exploded")
    if mode == "incomplete":
        return make_incomplete_review(model)
    if mode == "empty":
        return make_empty_review(model)
    if mode == "no-findings":
        return make_no_findings_review(model)
    return make_review(model)


review_ui.run_review = fake_run_review
review_ui.render_review_panel(comparison, source=object(), settings=settings)
'''

# ---------------------------------------------------------------------------
# Full Repository page with the real pipeline + mocked LLM
# ---------------------------------------------------------------------------
INTEGRATION_SCRIPT = r'''
import tempfile
from pathlib import Path

import streamlit as st

import reviewguard.ui.review as review_ui
from reviewguard.agents.graph import run_review
from reviewguard.config import Settings
from reviewguard.ui.repository import render_repository_page
from tests.agent_test_helpers import ScriptedStructuredLLM, finding_dict

DIVIDE_FINDING = finding_dict(
    file_path="helpers.py",
    side="target",
    line=15,
    code_evidence="return a / b",
    category="Error Handling",
    severity="medium",
    confidence=0.6,
    certainty="potential",
    title="divide() does not handle b == 0",
    description="divide() divides by b without checking for zero.",
    recommended_fix="Check b == 0 and raise a clear ValueError.",
)


def make_llm():
    return ScriptedStructuredLLM(
        [
            {
                "purpose": "Rename utils to helpers and add divide().",
                "file_summaries": [
                    {"file_path": "helpers.py", "change_type": "renamed", "summary": "Adds divide()."},
                ],
                "important_changes": ["divide() helper added"],
                "risk_findings": [],
            },
            {"findings": [], "notes": ""},
            {"findings": [DIVIDE_FINDING], "notes": ""},
            {"findings": [], "notes": ""},
            {
                "summary": "Adds divide() without validating the denominator.",
                "key_risks": ["divide() does not handle b == 0"],
                "recommendations": ["Validate b before dividing."],
                "assessments": [],
            },
        ]
    )


def fake_run_review(comparison, *, settings, model, source, **kwargs):
    calls = st.session_state.setdefault("fake_calls", [])
    calls.append(
        {
            "model": model,
            "base": comparison.base.sha,
            "target": comparison.target.sha,
            "source_type": type(source).__name__,
            "has_list_files": hasattr(source, "list_files"),
        }
    )
    return run_review(comparison, settings=settings, model=model, source=source, llm=make_llm())


review_ui.run_review = fake_run_review
settings = Settings(
    app_env="testing",
    log_level="INFO",
    log_dir=Path(tempfile.gettempdir()) / "rg-ui-review-test",
    ollama_host="http://localhost:11434",
    ollama_model="llama3.2:1b",
    ollama_timeout=5.0,
    ollama_review_timeout=180.0,
)
render_repository_page(settings)
'''


def markdown_text(app: AppTest) -> str:
    return "\n".join(block.value for block in app.markdown)


def texts(elements) -> list[str]:
    return [element.value for element in elements]


class MarkdownEscapingTests(unittest.TestCase):
    def test_markdown_special_characters_are_escaped(self) -> None:
        self.assertEqual(_md("*bold* _x_ [link](url)"), r"\*bold\* \_x\_ \[link\]\(url\)")
        self.assertEqual(_md("plain text 123"), "plain text 123")

    def test_code_span_replaces_backticks(self) -> None:
        self.assertEqual(_code("app.py"), "`app.py`")
        self.assertEqual(_code("a`b"), "`a'b`")


class ReviewPanelTests(unittest.TestCase):
    def _new_app(self, mode: str = "complete") -> AppTest:
        app = AppTest.from_string(PANEL_SCRIPT, default_timeout=60)
        app.session_state["test_mode"] = mode
        app.run()
        return app

    def _metrics(self, app: AppTest) -> dict[str, str]:
        return {metric.label: metric.value for metric in app.metric}

    def _run(self, app: AppTest, model: str | None = None) -> AppTest:
        if model is not None:
            app.text_input(key="repo_review_model").set_value(model)
        app.button(key="repo_review_run_button").click().run()
        return app

    def test_initial_panel_shows_controls_and_no_result(self) -> None:
        app = self._new_app()

        self.assertEqual(len(app.exception), 0)
        self.assertEqual(texts(app.error), [])
        self.assertEqual(texts(app.success), [])
        page = markdown_text(app)
        self.assertIn("### AI Review (Phase 3)", page)
        self.assertNotIn("AI review result", page)
        self.assertIn(
            "Change Understanding, Security Review, Error Handling Review, Test Coverage Review and Final Review",
            "\n".join(texts(app.caption)),
        )

        model_input = app.text_input(key="repo_review_model")
        self.assertEqual(model_input.label, "Ollama model for this review")
        self.assertEqual(model_input.value, "llama3.2:1b")
        button = app.button(key="repo_review_run_button")
        self.assertEqual(button.label, "Run AI review")

        captions = "\n".join(texts(app.caption))
        self.assertIn("Ollama host: `http://localhost:11434`", captions)
        self.assertIn("review timeout: 180 s per agent call", captions)
        self.assertEqual(self._metrics(app), {})
        self.assertNotIn("fake_calls", app.session_state)

    def test_clicking_run_shows_complete_structured_review(self) -> None:
        app = self._new_app()
        self._run(app)

        self.assertEqual(len(app.exception), 0)
        self.assertEqual(texts(app.error), [])
        self.assertEqual(texts(app.warning), [])
        calls = app.session_state["fake_calls"]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["model"], "llama3.2:1b")
        self.assertTrue(calls[0]["source_is_object"])
        self.assertEqual(calls[0]["timeout"], 180.0)

        self.assertEqual(
            texts(app.success),
            ["Review complete: all five agents finished. Model: `llama3.2:1b`."],
        )
        self.assertEqual(
            self._metrics(app),
            {"Findings": "2", "Confirmed": "1", "Potential risks": "1", "Duration": "5.0 s"},
        )
        page = markdown_text(app)
        self.assertIn("#### AI review result", page)
        self.assertIn("#### Summary", page)
        self.assertIn(r"The change introduces a shell command risk\.", page)
        self.assertIn("#### Key risks", page)
        self.assertIn("- Shell command uses untrusted input", page)
        self.assertIn("#### Recommendations", page)
        self.assertIn("- Use subprocess with a list of arguments", page)

        # Agent run list with durations and details (Markdown specials are escaped).
        self.assertIn("#### Agent runs", page)
        self.assertIn(r"- **change\-understanding**: completed (0.5 s)", page)
        self.assertIn(r"- **security\-review**: completed (1.5 s) - 1 finding", page)
        self.assertIn(r"- **final\-review**: completed (0.8 s)", page)

        # Findings are grouped by category and show location, certainty and fix.
        self.assertIn("#### Findings", page)
        self.assertIn("##### Security (1)", page)
        self.assertIn("##### Error Handling (1)", page)
        self.assertNotIn("##### Bugs", page)
        self.assertNotIn("##### Missing Tests", page)
        self.assertLess(page.index("##### Security (1)"), page.index("##### Error Handling (1)"))
        self.assertIn(r"**F\-01 - User input reaches os\.system**", page)
        self.assertIn(r"**F\-02 - divide\(\) does not handle b == 0**", page)
        self.assertIn("Location: `app.py:3` (target side; target line 3)", page)
        self.assertIn("Location: `gone.py:2` (base side; base line 2)", page)
        self.assertIn(r"User input reaches the shell\.", page)
        self.assertIn(r"Division by zero is possible\.", page)
        self.assertIn(r"**Recommended fix:** Use subprocess\.run with shell=False\.", page)
        self.assertIn(r"**Recommended fix:** Validate the denominator\.", page)

        captions = texts(app.caption)
        joined = "\n".join(captions)
        self.assertIn("Severity: high | Confidence: 85% | Confirmed | Source: security-review", joined)
        self.assertIn("Severity: medium | Confidence: 60% | Potential risk | Source: error-handling-review", joined)
        self.assertEqual(joined.count("Code evidence (verified against the diff)"), 2)
        self.assertIn(
            "Model: `llama3.2:1b` | base `aaaaaaa` -> target `bbbbbbb` | 1 duplicate(s) removed | "
            "2 invalid finding(s) rejected",
            joined,
        )
        self.assertIn("Test files inspected: tests/test_app.py (inspection complete).", joined)

        self.assertEqual(texts(app.code), ["return os.system(cmd)", "old_call()"])

        # Change understanding is available in an expander.
        expanders = {expander.label: expander for expander in app.expander}
        self.assertIn("Change understanding", expanders)
        understanding_text = "\n".join(texts(expanders["Change understanding"].markdown))
        self.assertIn(r"Run shell commands from user input\.", understanding_text)
        self.assertIn("- Command execution added", understanding_text)
        self.assertIn(r"- `app.py` (modified): Runs os\.system\.", understanding_text)

    def test_changed_model_input_is_trimmed_and_passed_to_engine(self) -> None:
        app = self._new_app()
        self._run(app, model="  qwen2.5:1.5b  ")

        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.session_state["fake_calls"][0]["model"], "qwen2.5:1.5b")
        self.assertIn("Model: `qwen2.5:1.5b`", "\n".join(texts(app.caption)))
        self.assertEqual(
            texts(app.success),
            ["Review complete: all five agents finished. Model: `qwen2.5:1.5b`."],
        )

    def test_blank_model_shows_error_and_does_not_run_the_engine(self) -> None:
        app = self._new_app()
        self._run(app, model="   ")

        self.assertEqual(len(app.exception), 0)
        self.assertEqual(
            texts(app.error),
            ["Please enter an Ollama model name, for example llama3.2:1b."],
        )
        self.assertNotIn("fake_calls", app.session_state)
        self.assertNotIn("AI review result", markdown_text(app))
        self.assertEqual(self._metrics(app), {})

    def test_incomplete_review_shows_error_banner_limitations_and_errors(self) -> None:
        app = self._new_app(mode="incomplete")
        self._run(app)

        self.assertEqual(len(app.exception), 0)
        errors = texts(app.error)
        self.assertEqual(len(errors), 1)
        self.assertIn("INCOMPLETE REVIEW", errors[0])
        self.assertIn("security-review", errors[0])
        self.assertIn("final-review", errors[0])
        self.assertIn("Do not treat this result as a complete review.", errors[0])
        self.assertEqual(texts(app.success), [])

        warnings = texts(app.warning)
        self.assertEqual(len(warnings), 1)
        self.assertIn("Limitations:", warnings[0])
        self.assertIn("Review is incomplete: AgentError in security-review.", warnings[0])
        self.assertIn("Test file inspection was incomplete", warnings[0])

        page = markdown_text(app)
        self.assertIn("#### AI review result", page)
        self.assertIn(r"- **security\-review**: failed (0.2 s) - LLMResponseError: invalid JSON", page)
        self.assertIn(r"- **final\-review**: skipped (0.0 s) - Skipped because Ollama was unreachable\.", page)
        self.assertEqual(
            texts(app.info),
            ["No findings were reported by the agents for this comparison."],
        )
        self.assertNotIn("##### Security", page)

        self.assertEqual(self._metrics(app), {"Findings": "0", "Confirmed": "0", "Potential risks": "0", "Duration": "5.0 s"})
        self.assertIn("Test files inspected: none (inspection incomplete).", "\n".join(texts(app.caption)))

        expanders = {expander.label: expander for expander in app.expander}
        self.assertIn("Agent errors", expanders)
        error_text = "\n".join(texts(expanders["Agent errors"].markdown))
        self.assertIn(r"**security\-review** (LLMResponseError): invalid JSON", error_text)
        # The Change Understanding Agent completed, so its summary is still shown.
        self.assertIn("Change understanding", expanders)

    def test_empty_diff_review_shows_only_an_info_message(self) -> None:
        app = self._new_app(mode="empty")
        self._run(app)

        self.assertEqual(len(app.exception), 0)
        self.assertEqual(texts(app.error), [])
        self.assertEqual(texts(app.success), [])
        self.assertEqual(
            texts(app.info),
            ["No changes were found between the selected commits, so there is nothing to review."],
        )
        page = markdown_text(app)
        self.assertIn("#### AI review result", page)
        self.assertNotIn("#### Summary", page)
        self.assertNotIn("#### Findings", page)
        self.assertNotIn("#### Agent runs", page)
        self.assertEqual(self._metrics(app), {})

    def test_review_without_findings_shows_info_and_hides_understanding(self) -> None:
        app = self._new_app(mode="no-findings")
        self._run(app)

        self.assertEqual(len(app.exception), 0)
        self.assertEqual(texts(app.warning), [])
        self.assertEqual(
            texts(app.info),
            ["No findings were reported by the agents for this comparison."],
        )
        page = markdown_text(app)
        self.assertIn(r"Only harmless formatting changes were found\.", page)
        self.assertIn("0 duplicate(s) removed | 0 invalid finding(s) rejected", "\n".join(texts(app.caption)))
        expanders = {expander.label for expander in app.expander}
        self.assertNotIn("Change understanding", expanders)
        self.assertNotIn("Agent errors", expanders)
        self.assertEqual(self._metrics(app)["Findings"], "0")

    def test_engine_exception_shows_error_and_no_result(self) -> None:
        app = self._new_app(mode="raise")
        with self.assertLogs("reviewguard.ui.review", level="ERROR"):
            self._run(app)

        self.assertEqual(len(app.exception), 0)
        self.assertEqual(texts(app.error), ["The AI review could not run: engine exploded"])
        self.assertNotIn("AI review result", markdown_text(app))
        self.assertEqual(self._metrics(app), {})
        self.assertEqual(len(app.session_state["fake_calls"]), 1)

    def test_result_persists_across_reruns_without_rerunning_the_engine(self) -> None:
        app = self._new_app()
        self._run(app)
        self.assertIn("AI review result", markdown_text(app))

        app.run()  # plain rerun, no button click

        self.assertEqual(len(app.exception), 0)
        self.assertIn("AI review result", markdown_text(app))
        self.assertEqual(texts(app.success), ["Review complete: all five agents finished. Model: `llama3.2:1b`."])
        self.assertEqual(len(app.session_state["fake_calls"]), 1)

    def test_running_again_replaces_the_previous_result(self) -> None:
        app = self._new_app()
        self._run(app)
        self.assertEqual(len(app.session_state["fake_calls"]), 1)

        app.session_state["test_mode"] = "incomplete"
        self._run(app)

        self.assertEqual(len(app.session_state["fake_calls"]), 2)
        self.assertEqual(len(texts(app.error)), 1)
        self.assertIn("INCOMPLETE REVIEW", texts(app.error)[0])
        self.assertNotIn("##### Security", markdown_text(app))


@unittest.skipUnless(GIT_EXE, "git must be installed to run these tests")
class RepositoryPageReviewIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.repo_path = Path(self._tmp.name) / "demo-repo"
        init_repo(self.repo_path)
        self.shas = build_sample_history(self.repo_path)

    def _new_app(self) -> AppTest:
        app = AppTest.from_string(INTEGRATION_SCRIPT, default_timeout=120)
        app.run()
        self.assertEqual(len(app.exception), 0)
        return app

    def _load_repo(self, app: AppTest) -> AppTest:
        app.text_input(key="repo_local_path").set_value(str(self.repo_path))
        app.button(key="repo_load_local_button").click().run()
        return app

    def test_review_panel_appears_only_after_comparison(self) -> None:
        app = self._new_app()
        self.assertNotIn("AI Review (Phase 3)", markdown_text(app))
        self.assertEqual([b.key for b in app.button if b.key == "repo_review_run_button"], [])

        self._load_repo(app)
        self.assertNotIn("AI Review (Phase 3)", markdown_text(app))
        self.assertEqual([b.key for b in app.button if b.key == "repo_review_run_button"], [])

        app.button(key="repo_compare_button").click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(texts(app.error), [])
        self.assertIn("### AI Review (Phase 3)", markdown_text(app))
        self.assertEqual(app.text_input(key="repo_review_model").value, "llama3.2:1b")
        self.assertEqual(app.button(key="repo_review_run_button").label, "Run AI review")
        self.assertNotIn("AI review result", markdown_text(app))
        self.assertNotIn("fake_calls", app.session_state)

    def test_full_mocked_review_runs_from_the_repository_page(self) -> None:
        app = self._load_repo(self._new_app())
        app.button(key="repo_compare_button").click().run()
        self.assertEqual(len(app.exception), 0)

        app.button(key="repo_review_run_button").click().run()

        self.assertEqual(len(app.exception), 0)
        self.assertEqual(texts(app.error), [])
        calls = app.session_state["fake_calls"]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["model"], "llama3.2:1b")
        self.assertEqual(calls[0]["base"], self.shas["c2"])
        self.assertEqual(calls[0]["target"], self.shas["c3"])
        self.assertEqual(calls[0]["source_type"], "LocalGitRepository")
        self.assertTrue(calls[0]["has_list_files"])

        # Comparison result and AI review result are both shown.
        self.assertEqual(
            texts(app.success),
            ["Review complete: all five agents finished. Model: `llama3.2:1b`."],
        )
        metrics = {metric.label: metric.value for metric in app.metric}
        self.assertEqual(metrics["Files changed"], "4")
        self.assertEqual(metrics["Findings"], "1")
        self.assertEqual(metrics["Confirmed"], "0")
        self.assertEqual(metrics["Potential risks"], "1")

        page = markdown_text(app)
        self.assertIn("#### AI review result", page)
        self.assertIn(r"Adds divide\(\) without validating the denominator\.", page)
        self.assertIn("##### Error Handling (1)", page)
        self.assertIn(r"**F\-01 - divide\(\) does not handle b == 0**", page)
        self.assertIn("Location: `helpers.py:15` (target side; target line 15)", page)
        for agent in (
            "change-understanding",
            "security-review",
            "error-handling-review",
            "test-coverage-review",
            "final-review",
        ):
            self.assertIn(rf"- **{agent.replace('-', chr(92) + '-')}**: completed", page)

        captions = "\n".join(texts(app.caption))
        self.assertIn("Severity: medium | Confidence: 60% | Potential risk | Source: error-handling-review", captions)
        self.assertIn("Test files inspected: none (inspection complete).", captions)
        self.assertTrue(any("return a / b" in block for block in texts(app.code)))

        expander_labels = [expander.label for expander in app.expander]
        self.assertIn("Change understanding", expander_labels)
        understanding = next(e for e in app.expander if e.label == "Change understanding")
        understanding_text = "\n".join(texts(understanding.markdown))
        self.assertIn(r"Rename utils to helpers and add divide\(\)\.", understanding_text)
        self.assertIn(r"- `helpers.py` (renamed): Adds divide\(\)\.", understanding_text)

        # Existing diff expanders are still present.
        self.assertTrue(any("Renamed" in label and "helpers.py" in label for label in expander_labels))

    def test_review_result_is_dropped_when_the_comparison_changes(self) -> None:
        app = self._load_repo(self._new_app())
        app.button(key="repo_compare_button").click().run()
        app.button(key="repo_review_run_button").click().run()
        self.assertIn("AI review result", markdown_text(app))

        app.selectbox(key="repo_base_select").set_value(self.shas["c1"]).run()
        app.selectbox(key="repo_target_select").set_value(self.shas["c2"]).run()
        app.button(key="repo_compare_button").click().run()

        self.assertEqual(len(app.exception), 0)
        self.assertEqual(texts(app.error), [])
        self.assertIn("### AI Review (Phase 3)", markdown_text(app))
        self.assertNotIn("AI review result", markdown_text(app))
        self.assertNotIn("Findings", {metric.label for metric in app.metric})
        self.assertEqual(len(app.session_state["fake_calls"]), 1)  # engine was not called again
        self.assertEqual({metric.label: metric.value for metric in app.metric}["Files changed"], "3")


if __name__ == "__main__":
    unittest.main()
