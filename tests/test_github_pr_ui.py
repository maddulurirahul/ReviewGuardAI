"""Phase 8 UI tests for the GitHub Pull Request Review page (AppTest).

All GitHub HTTP calls use a fake session (no network) and the review pipeline
runs with a scripted LLM (no Ollama). Publication is only ever sent to the fake
session after the explicit confirmation checkbox is ticked.
"""

from __future__ import annotations

import logging
import tempfile
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from tests.phase7_ui_helpers import UI_SECRET_TOKEN, settings_script_expr

SCRIPT_BODY = r'''
import streamlit as st

import reviewguard.ui.github_pr as page
from reviewguard.integrations.github_client import GitHubClient as RealGitHubClient
from reviewguard.pr_review import run_pull_request_review as real_run_pr
from tests.test_pr_review import FakeResponse, FakeSession, PR_FILES, PR_JSON
from tests.test_pr_review import pr_llm

if "pr_sessions" not in st.session_state:
    st.session_state["pr_sessions"] = []
if "pr_run_calls" not in st.session_state:
    st.session_state["pr_run_calls"] = []
sessions = st.session_state["pr_sessions"]
run_calls = st.session_state["pr_run_calls"]


def make_fake_client(repo_url, token=None, **kwargs):
    mode = st.session_state.get("test_load_mode", "ok")
    post_mode = st.session_state.get("test_post_mode", "ok")
    if mode == "auth-401":
        get_responses = [FakeResponse({"message": "Bad credentials"}, status_code=401)]
    elif mode == "not-found":
        get_responses = [FakeResponse({"message": "Not Found"}, status_code=404)]
    else:
        get_responses = [FakeResponse(PR_JSON), FakeResponse(PR_FILES)]
    if post_mode == "fail":
        post_responses = [
            FakeResponse(
                {"message": "Forbidden for " + (token or "no-token")},
                status_code=403,
                headers={"X-RateLimit-Remaining": "9"},
            )
        ]
    else:
        post_responses = [
            FakeResponse(
                {"id": 77, "html_url": "https://github.com/octocat/Hello-World/pull/7#pullrequestreview-77", "state": "commented"}
            )
        ]
    session = FakeSession(get_responses, post_responses)
    client = RealGitHubClient(repo_url, token=token, timeout=5.0, session=session)
    sessions.append(session)
    return client


def fake_run_pr(client, number, *, settings=None, model=None, pull_request=None, comparison=None, **kwargs):
    if st.session_state.get("test_run_mode") == "boom":
        raise RuntimeError("simulated review engine failure")
    run_calls.append(
        {"number": number, "model": model, "repository": getattr(client, "slug", ""), "include_test_inspection": kwargs.get("include_test_inspection", True)}
    )
    return real_run_pr(
        client,
        number,
        settings=settings,
        model=model,
        llm=pr_llm(),
        include_test_inspection=False,
        pull_request=pull_request,
        comparison=comparison,
    )


page.GitHubClient = make_fake_client
page.run_pull_request_review = fake_run_pr
page.render_github_pr_page(settings)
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
        app.button,
    ):
        if collection is app.button:
            values.extend(str(button.label) for button in collection)
        else:
            values.extend(_texts(collection))
    for frame in app.dataframe:
        values.append(frame.value.to_string())
    return "\n".join(values)


class GitHubPrPageTests(unittest.TestCase):
    def _new_app(self, *, token: bool = False, binary: bool = False, **state) -> AppTest:
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        tmp = Path(tmpdir.name)
        script = settings_script_expr(tmp, name="phase8-pr-ui.db", include_token=token) + SCRIPT_BODY
        if binary:
            script = script.replace(
                "FakeResponse(PR_FILES)",
                "FakeResponse(PR_FILES + [{'filename': 'logo.png', 'status': 'modified'}])",
            )
        app = AppTest.from_string(script, default_timeout=120)
        for key, value in state.items():
            app.session_state[key] = value
        app.run()
        return app

    def _assert_no_exceptions(self, app: AppTest) -> None:
        self.assertEqual(len(app.exception), 0, [str(exc.value) for exc in app.exception])

    def _load(self, app: AppTest, repo: str = "https://github.com/octocat/Hello-World", number: int = 7) -> None:
        app.text_input(key="pr_repo_url").set_value(repo)
        app.number_input(key="pr_number").set_value(number)
        app.button(key="pr_load_button").click().run()

    def _run_review(self, app: AppTest) -> None:
        app.button(key="pr_run_button").click().run()

    def _load_and_run(self, app: AppTest) -> None:
        self._load(app)
        self._assert_no_exceptions(app)
        self.assertEqual(_texts(app.error), [])
        self._run_review(app)
        self._assert_no_exceptions(app)
        self.assertEqual(_texts(app.error), [])

    def test_initial_page_shows_controls_and_never_posts(self) -> None:
        app = self._new_app()
        self._assert_no_exceptions(app)

        page_text = "\n".join(_texts(app.markdown))
        self.assertIn("GitHub Pull Request Review", page_text)
        self.assertNotIn("GitHub submission preview", page_text)
        captions = "\n".join(_texts(app.caption))
        self.assertIn("preview is always shown first", captions)
        self.assertIn("nothing is posted to GitHub unless you explicitly confirm", captions)
        self.assertIn("GitHub token: not configured", captions)
        self.assertIn("public repositories work", captions)

        self.assertEqual(app.text_input(key="pr_repo_url").value, "")
        self.assertEqual(app.number_input(key="pr_number").value, 1)
        self.assertEqual(app.button(key="pr_load_button").label, "Load pull request")
        info = "\n".join(_texts(app.info))
        self.assertIn("load the pull request", info)
        self.assertEqual(_texts(app.error), [])
        self.assertEqual([b.key for b in app.button if b.key == "pr_publish_button"], [])
        self.assertEqual(app.session_state["pr_sessions"], [])
        self.assertEqual(app.session_state["pr_run_calls"], [])

    def test_invalid_repository_url_shows_clear_error_without_network(self) -> None:
        app = self._new_app()
        self._load(app, repo="not a github url")
        self._assert_no_exceptions(app)

        errors = _texts(app.error)
        self.assertEqual(len(errors), 1)
        self.assertIn("Pull request could not be loaded", errors[0])
        self.assertIn("InvalidRepositoryError", errors[0])
        self.assertEqual(app.session_state["pr_sessions"], [])
        self.assertNotIn("GitHub submission preview", "\n".join(_texts(app.markdown)))

    def test_auth_failure_shows_private_repo_guidance_without_leaking_token(self) -> None:
        app = self._new_app(token=True, test_load_mode="auth-401")
        self._load(app)
        self._assert_no_exceptions(app)

        errors = _texts(app.error)
        self.assertEqual(len(errors), 1)
        self.assertIn("Pull request could not be loaded", errors[0])
        self.assertIn("HTTP 401", errors[0])
        self.assertIn("GITHUB_TOKEN is invalid or has expired", errors[0])
        self.assertIn("private repositories", errors[0].lower())
        sessions = app.session_state["pr_sessions"]
        self.assertEqual(len(sessions), 1)
        self.assertEqual(sessions[0].post_count, 0)
        captions = "\n".join(_texts(app.caption))
        self.assertIn("GitHub token: configured (value is never displayed)", captions)
        self.assertIn("private repositories require a valid GITHUB_TOKEN", captions)
        self.assertNotIn(UI_SECRET_TOKEN, _all_text(app))

    def test_not_found_repository_shows_clear_error(self) -> None:
        app = self._new_app(test_load_mode="not-found")
        self._load(app)
        self._assert_no_exceptions(app)

        errors = _texts(app.error)
        self.assertEqual(len(errors), 1)
        self.assertIn("GitHubNotFoundError", errors[0])
        self.assertIn("not found", errors[0])
        self.assertIn("Private repositories require a GITHUB_TOKEN", errors[0])
        self.assertEqual(app.session_state["pr_sessions"][0].post_count, 0)
        self.assertNotIn("pr_run_button", [b.key for b in app.button])

    def test_loading_pr_shows_metadata_and_changed_files(self) -> None:
        app = self._new_app()
        self._load(app)
        self._assert_no_exceptions(app)

        self.assertEqual(_texts(app.error), [])
        sessions = app.session_state["pr_sessions"]
        self.assertEqual(len(sessions), 1)
        self.assertEqual([c["method"] for c in sessions[0].calls], ["GET", "GET"])
        self.assertEqual(sessions[0].post_count, 0)
        page_text = "\n".join(_texts(app.markdown))
        self.assertIn("Pull request #7 - Add shell runner", page_text)
        self.assertNotIn("GitHub submission preview", page_text)
        captions = "\n".join(_texts(app.caption))
        self.assertIn("Review type: GitHub pull request review", captions)
        self.assertIn("Repository: `octocat/Hello-World`", captions)
        self.assertIn("Author: `alice`", captions)
        self.assertIn("Changed files: 1", captions)
        self.assertIn("Added lines: +2", captions)
        self.assertIn("Removed lines: -1", captions)
        self.assertIn("GitHub URL: `https://github.com/octocat/Hello-World/pull/7`", captions)
        self.assertEqual(app.button(key="pr_run_button").label, "Run AI review for this pull request")
        self.assertEqual([b.key for b in app.button if b.key == "pr_publish_button"], [])
        self.assertEqual([c.key for c in app.checkbox if c.key == "pr_confirm_publish"], [])
        self.assertEqual(app.session_state["pr_run_calls"], [])

    def test_mocked_review_shows_local_preview_and_never_auto_posts(self) -> None:
        app = self._new_app()
        self._load_and_run(app)

        calls = app.session_state["pr_run_calls"]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["number"], 7)
        self.assertEqual(calls[0]["model"], "test-model")
        self.assertEqual(calls[0]["repository"], "octocat/Hello-World")
        sessions = app.session_state["pr_sessions"]
        self.assertEqual(len(sessions), 1)
        self.assertEqual(sessions[0].post_count, 0)
        self.assertEqual(sessions[0].post_calls, [])

        page_text = "\n".join(_texts(app.markdown))
        self.assertIn("GitHub pull request review result", page_text)
        self.assertIn("#### Summary", page_text)
        self.assertIn("##### Security (1)", page_text)
        self.assertIn("#### GitHub submission preview (not published)", page_text)
        self.assertTrue(any("Review complete: all five agents finished" in text for text in _texts(app.success)))
        info = "\n".join(_texts(app.info))
        self.assertIn("Review type: **GitHub pull request review** (PR #7)", info)
        self.assertIn("nothing has been published to GitHub", info)
        captions = "\n".join(_texts(app.caption))
        self.assertIn("This is a local preview only. Nothing has been sent to GitHub", captions)
        self.assertIn("Inline comments: 1", captions)
        self.assertIn("Findings in summary only: 0", captions)
        self.assertIn("Safe summary-only mode: no", captions)
        self.assertIn("Saved to Review History as review ID", captions)
        code_text = "\n".join(_texts(app.code))
        self.assertIn("## ReviewGuard AI review", code_text)
        self.assertIn("Add shell runner", code_text)
        self.assertIn("User input reaches os.system", code_text)
        self.assertIn("return os.system(cmd)", code_text)
        self.assertIn("app.py:3", page_text)

        checkbox = app.checkbox(key="pr_confirm_publish")
        self.assertFalse(checkbox.value)
        self.assertIn("#7", checkbox.label)
        self.assertEqual(app.button(key="pr_publish_button").label, "Publish review to GitHub")
        self.assertNotIn("Review published", _all_text(app))

    def test_publish_click_without_confirmation_is_blocked(self) -> None:
        app = self._new_app()
        self._load_and_run(app)
        app.button(key="pr_publish_button").click().run()
        self._assert_no_exceptions(app)

        errors = _texts(app.error)
        self.assertEqual(len(errors), 1)
        self.assertIn("Explicit confirmation is required before publishing", errors[0])
        self.assertIn("nothing was sent to GitHub", errors[0])
        session = app.session_state["pr_sessions"][0]
        self.assertEqual(session.post_count, 0)
        self.assertEqual(session.post_calls, [])
        self.assertNotIn("Review published", _all_text(app))

    def test_confirmed_publish_sends_one_post_after_explicit_checkbox(self) -> None:
        app = self._new_app(token=True)
        self._load_and_run(app)
        session = app.session_state["pr_sessions"][0]
        self.assertEqual(session.post_count, 0)

        app.checkbox(key="pr_confirm_publish").check().run()
        self._assert_no_exceptions(app)
        self.assertEqual(session.post_count, 0)
        self.assertTrue(app.checkbox(key="pr_confirm_publish").value)

        app.button(key="pr_publish_button").click().run()
        self._assert_no_exceptions(app)

        self.assertEqual(_texts(app.error), [])
        self.assertEqual(session.post_count, 1)
        self.assertEqual([c["method"] for c in session.calls], ["GET", "GET", "POST"])
        post = session.post_calls[0]
        self.assertEqual(post["url"], "https://api.github.com/repos/octocat/Hello-World/pulls/7/reviews")
        self.assertEqual(post["json"]["event"], "COMMENT")
        self.assertIn("ReviewGuard AI", post["json"]["body"])
        self.assertEqual(len(post["json"]["comments"]), 1)
        self.assertEqual(post["json"]["comments"][0]["path"], "app.py")
        self.assertEqual(post["json"]["comments"][0]["line"], 3)
        self.assertEqual(post["json"]["comments"][0]["side"], "RIGHT")
        success = "\n".join(_texts(app.success))
        self.assertIn("Review published to GitHub pull request #7", success)
        self.assertIn("#pullrequestreview-77", success)
        self.assertNotIn(UI_SECRET_TOKEN, _all_text(app))

        # Clicking publish again for the same preview never sends a duplicate review.
        app.button(key="pr_publish_button").click().run()
        self._assert_no_exceptions(app)
        self.assertEqual(session.post_count, 1)
        self.assertEqual(len([c for c in session.calls if c["method"] == "POST"]), 1)

    def test_failed_publish_shows_redacted_error(self) -> None:
        app = self._new_app(token=True, test_post_mode="fail")
        self._load_and_run(app)
        app.checkbox(key="pr_confirm_publish").check().run()
        app.button(key="pr_publish_button").click().run()
        self._assert_no_exceptions(app)

        errors = _texts(app.error)
        self.assertEqual(len(errors), 1)
        self.assertIn("The review was not published", errors[0])
        self.assertIn("HTTP 403", errors[0])
        self.assertIn("[REDACTED]", errors[0])
        self.assertNotIn(UI_SECRET_TOKEN, _all_text(app))
        self.assertEqual(app.session_state["pr_sessions"][0].post_count, 1)
        self.assertNotIn("Review published to GitHub", "\n".join(_texts(app.success)))

    def test_review_engine_failure_shows_error_without_preview(self) -> None:
        app = self._new_app(test_run_mode="boom")
        self._load(app)
        app.button(key="pr_run_button").click().run()
        self._assert_no_exceptions(app)

        errors = _texts(app.error)
        self.assertEqual(len(errors), 1)
        self.assertIn("The pull request review could not run", errors[0])
        self.assertIn("RuntimeError: simulated review engine failure", errors[0])
        self.assertNotIn("GitHub submission preview", "\n".join(_texts(app.markdown)))
        self.assertEqual(app.session_state["pr_sessions"][0].post_count, 0)
        self.assertEqual([b.key for b in app.button if b.key == "pr_publish_button"], [])

    def test_binary_file_in_pr_shows_safe_summary_only_preview(self) -> None:
        app = self._new_app(binary=True)
        self._load_and_run(app)

        warnings = "\n".join(_texts(app.warning))
        self.assertIn("no line-by-line diff", warnings)
        self.assertIn("logo.png", warnings)
        captions = "\n".join(_texts(app.caption))
        self.assertIn("Inline comments: 0", captions)
        self.assertIn("Safe summary-only mode: yes", captions)
        self.assertIn("No inline comments will be posted", captions)
        code_text = "\n".join(_texts(app.code))
        self.assertIn("### Findings (summary only)", code_text)
        self.assertIn("app.py:3", code_text)
        # Still nothing posted automatically.
        self.assertEqual(app.session_state["pr_sessions"][0].post_count, 0)


if __name__ == "__main__":
    unittest.main()
