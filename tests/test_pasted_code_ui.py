"""Phase 8 UI tests for the Pasted Code Review page (AppTest, no live model).

The engine entry point is replaced with a scripted fake that still runs the
real input validation and synthetic comparison builder; no code is executed
and no Ollama request is made.
"""

from __future__ import annotations

import logging
import tempfile
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from tests.phase7_ui_helpers import settings_script_expr

CODE = (
    "import os\n"
    "\n"
    "def run(user_input):\n"
    "    command = 'ls ' + user_input\n"
    "    return os.system(command)\n"
)

SCRIPT_BODY = r'''
import streamlit as st

import reviewguard.ui.pasted_code as page
from reviewguard.agents.schemas import AgentRun, AgentStatus, FinalReview, ReviewFinding
from reviewguard.analysis.code_loader import build_pasted_code_comparison, validate_pasted_code
from reviewguard.pasted_review import PastedReviewResult

calls = []


def fake_run(code, *, language="text", file_name=None, settings=None, model=None, **kwargs):
    validate_pasted_code(code, language=language, file_name=file_name)
    calls.append({"code": code, "language": language, "file_name": file_name, "model": model})
    mode = st.session_state.get("test_mode", "ok")
    if mode == "boom":
        raise RuntimeError("simulated engine failure")
    change, comparison = build_pasted_code_comparison(code, language=language, file_name=file_name)
    finding = ReviewFinding(
        id="F-01",
        category="Security",
        title="User input reaches shell",
        description="The pasted code passes user input to a shell command.",
        file_path=change.file_path,
        line=5,
        side="target",
        target_line=5,
        severity="high",
        confidence=0.9,
        certainty="confirmed",
        code_evidence="return os.system(command)",
        recommended_fix="Use subprocess.run with shell=False",
        source_agent="security-review",
    )
    review = FinalReview(
        summary="Pasted review summary looks good enough to check",
        findings=[finding],
        category_counts={"Security": 1},
        key_risks=["Shell command uses user input"],
        recommendations=["Use subprocess.run with shell=False"],
        complete=True,
        model=model or "fake-model",
        base_sha=comparison.base.sha,
        target_sha=comparison.target.sha,
        persistence_id="pasted-review-123" if mode != "persist-fail" else "",
        persistence_error="Database unavailable" if mode == "persist-fail" else "",
        agent_runs=[AgentRun(agent="security-review", status=AgentStatus.COMPLETED, duration_seconds=0.2)],
    )
    return PastedReviewResult(change=change, comparison=comparison, review=review)


page.run_pasted_code_review = fake_run
st.session_state["fake_calls"] = calls
page.render_pasted_code_page(settings)
'''


def _texts(elements) -> list[str]:
    return [str(element.value) for element in elements]


def _all_text(app: AppTest) -> str:
    values: list[str] = []
    for collection in (
        app.markdown,
        app.caption,
        app.code,
        app.success,
        app.warning,
        app.error,
        app.info,
        app.metric,
    ):
        values.extend(_texts(collection))
    return "\n".join(values)


class PastedCodePageTests(unittest.TestCase):
    def _new_app(self, *, mode: str = "ok") -> AppTest:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            script = settings_script_expr(tmp) + SCRIPT_BODY
            app = AppTest.from_string(script, default_timeout=120)
            app.session_state["test_mode"] = mode
            app.run()
        return app

    def _assert_no_exceptions(self, app: AppTest) -> None:
        self.assertEqual(len(app.exception), 0, [str(exc.value) for exc in app.exception])

    def test_initial_page_shows_controls_limits_and_labels(self) -> None:
        app = self._new_app()
        self._assert_no_exceptions(app)

        page_text = "\n".join(_texts(app.markdown))
        self.assertIn("Pasted Code Review", page_text)
        self.assertNotIn("Pasted-code review result", page_text)
        captions = "\n".join(_texts(app.caption))
        self.assertIn("pasted-code review", captions)
        self.assertIn("not a Git or GitHub repository review", captions)
        self.assertIn("never executed", captions)
        self.assertIn("100,000 characters", captions)
        self.assertIn("5,000 lines", captions)

        language = app.selectbox(key="pasted_code_language")
        self.assertEqual(language.label, "Language")
        self.assertEqual(language.value, "text")
        self.assertIn("Python", language.options)
        self.assertIn("Plain text", language.options)
        self.assertEqual(app.text_input(key="pasted_code_file_name").value, "")
        self.assertEqual(app.text_input(key="pasted_code_model").value, "test-model")
        self.assertEqual(app.text_area(key="pasted_code_input").value, "")
        self.assertEqual(app.button(key="pasted_code_run_button").label, "Run pasted-code review")
        self.assertEqual(_texts(app.error), [])
        self.assertEqual(_texts(app.success), [])
        self.assertEqual(app.session_state["fake_calls"], [])
        self.assertNotIn("Review complete", _all_text(app))

    def test_empty_input_shows_validation_error_without_running_engine(self) -> None:
        app = self._new_app()
        app.button(key="pasted_code_run_button").click().run()
        self._assert_no_exceptions(app)

        errors = _texts(app.error)
        self.assertEqual(len(errors), 1)
        self.assertIn("Pasted-code input error", errors[0])
        self.assertIn("empty", errors[0].lower())
        self.assertEqual(app.session_state["fake_calls"], [])
        self.assertNotIn("Pasted-code review result", "\n".join(_texts(app.markdown)))

    def test_oversized_input_shows_validation_error_without_running_engine(self) -> None:
        app = self._new_app()
        app.text_area(key="pasted_code_input").set_value("x" * 100_001)
        app.button(key="pasted_code_run_button").click().run()
        self._assert_no_exceptions(app)

        errors = _texts(app.error)
        self.assertEqual(len(errors), 1)
        self.assertIn("Pasted-code input error", errors[0])
        self.assertIn("too large", errors[0])
        self.assertIn("characters", errors[0])
        self.assertEqual(app.session_state["fake_calls"], [])
        self.assertNotIn("Pasted-code review result", "\n".join(_texts(app.markdown)))

    def test_path_traversal_file_name_is_rejected_by_validation(self) -> None:
        app = self._new_app()
        app.text_area(key="pasted_code_input").set_value("print(1)\n")
        app.text_input(key="pasted_code_file_name").set_value("../escape.py")
        app.button(key="pasted_code_run_button").click().run()
        self._assert_no_exceptions(app)

        errors = _texts(app.error)
        self.assertEqual(len(errors), 1)
        self.assertIn("Pasted-code input error", errors[0])
        self.assertIn("..", errors[0])
        self.assertEqual(app.session_state["fake_calls"], [])

    def test_blank_model_is_rejected_before_engine_runs(self) -> None:
        app = self._new_app()
        app.text_area(key="pasted_code_input").set_value(CODE)
        app.text_input(key="pasted_code_model").set_value("   ")
        app.button(key="pasted_code_run_button").click().run()
        self._assert_no_exceptions(app)

        errors = _texts(app.error)
        self.assertEqual(len(errors), 1)
        self.assertIn("Please enter an Ollama model name", errors[0])
        self.assertEqual(app.session_state["fake_calls"], [])

    def test_mocked_pasted_review_renders_labelled_result(self) -> None:
        app = self._new_app()
        app.text_area(key="pasted_code_input").set_value(CODE)
        app.selectbox(key="pasted_code_language").set_value("python")
        app.text_input(key="pasted_code_file_name").set_value("demo")
        app.button(key="pasted_code_run_button").click().run()
        self._assert_no_exceptions(app)

        self.assertEqual(_texts(app.error), [])
        calls = app.session_state["fake_calls"]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["model"], "test-model")
        self.assertEqual(calls[0]["language"], "python")
        self.assertEqual(calls[0]["file_name"], "demo")
        self.assertEqual(calls[0]["code"], CODE)

        page = "\n".join(_texts(app.markdown))
        self.assertIn("Pasted-code review result", page)
        self.assertIn("#### Summary", page)
        self.assertIn("Pasted review summary looks good enough to check", page)
        self.assertIn("##### Security (1)", page)
        self.assertIn("Location: `demo.py:5`", page)
        self.assertTrue(any("Review complete: all five agents finished" in text for text in _texts(app.success)))

        info = "\n".join(_texts(app.info))
        self.assertIn("Review type: **Pasted code** (not a Git repository review)", info)
        self.assertIn("File: `demo.py`", info)
        self.assertIn("Language: Python", info)
        self.assertIn("Lines reviewed: 5", info)
        self.assertIn("synthetic base/target hashes", info)

        captions = "\n".join(_texts(app.caption))
        self.assertIn("Saved to Review History as review ID `pasted-review-123`", captions)
        self.assertIn("return os.system(command)", "\n".join(_texts(app.code)))
        self.assertEqual({m.label: m.value for m in app.metric}["Findings"], "1")

    def test_engine_error_is_shown_without_result(self) -> None:
        app = self._new_app(mode="boom")
        app.text_area(key="pasted_code_input").set_value(CODE)
        app.button(key="pasted_code_run_button").click().run()
        self._assert_no_exceptions(app)

        errors = _texts(app.error)
        self.assertEqual(len(errors), 1)
        self.assertIn("The pasted-code review could not run", errors[0])
        self.assertIn("RuntimeError: simulated engine failure", errors[0])
        self.assertNotIn("Pasted-code review result", "\n".join(_texts(app.markdown)))
        self.assertNotIn("Review complete", _all_text(app))

    def test_persistence_failure_is_shown_as_warning_but_review_stays_visible(self) -> None:
        app = self._new_app(mode="persist-fail")
        app.text_area(key="pasted_code_input").set_value(CODE)
        app.button(key="pasted_code_run_button").click().run()
        self._assert_no_exceptions(app)

        warnings = _texts(app.warning)
        self.assertEqual(len(warnings), 1)
        self.assertIn("was not saved to Review History", warnings[0])
        self.assertIn("Database unavailable", warnings[0])
        self.assertIn("Pasted-code review result", "\n".join(_texts(app.markdown)))
        self.assertTrue(any("Review complete" in text for text in _texts(app.success)))
        captions = "\n".join(_texts(app.caption))
        self.assertNotIn("Saved to Review History", captions)


if __name__ == "__main__":
    unittest.main()
