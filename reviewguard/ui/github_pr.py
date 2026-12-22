"""Streamlit page for Phase 8 GitHub pull-request review.

Flow:
  1. Load an accessible PR (public repositories or private repositories when
     GITHUB_TOKEN has access) and inspect its changed files.
  2. Run the existing five-agent review pipeline locally.
  3. Preview the exact GitHub review body and inline comments locally.
  4. Publish ONLY after the user ticks the explicit confirmation checkbox and
     clicks the publish button. Nothing is posted automatically.
"""

from __future__ import annotations

import logging
from typing import Any

import streamlit as st

from reviewguard.agents.schemas import FinalReview
from reviewguard.config import Settings
from reviewguard.integrations.github_client import (
    GitHubClient,
    GitHubConfirmationError,
    GitHubError,
    PullRequestInfo,
    redact_secrets,
)
from reviewguard.integrations.repository import CommitComparison, RepositoryError
from reviewguard.pr_review import (
    GITHUB_PR_REVIEW_LABEL,
    PullRequestReviewPreview,
    PullRequestReviewResult,
    prepare_pull_request,
    publish_pr_review,
    run_pull_request_review,
)
from reviewguard.ui.review import _code, _md, _render_review

logger = logging.getLogger(__name__)

_STATE_LOADED = "pr_loaded"
_STATE_RESULT = "pr_review_result"
_STATE_PUBLISH = "pr_publish_result"
_STATE_PUBLISH_ERROR = "pr_publish_error"


def _safe_error(exc: BaseException, settings: Settings) -> str:
    """Format an error without ever including a configured token."""
    return redact_secrets(f"{exc.__class__.__name__}: {exc}", settings.github_token)


def _token_status(settings: Settings) -> str:
    if settings.github_token:
        return "configured (value is never displayed)"
    return "not configured (public repositories work; private repositories need GITHUB_TOKEN with 'repo' access)"


def _render_loaded_pull_request(loaded: dict[str, Any]) -> None:
    pr: PullRequestInfo = loaded["pull_request"]
    comparison: CommitComparison = loaded["comparison"]
    analysis = comparison.analysis
    with st.container(border=True):
        st.markdown(f"##### Pull request #{pr.number} - {_md(pr.title or '(no title)')}")
        st.caption(
            f"Review type: GitHub pull request review (not a local repository review) | "
            f"Repository: {_code(loaded.get('repository') or 'unknown')} | "
            f"Author: {_code(pr.author or 'unknown')} | State: {_md(pr.state or 'unknown')}"
            + (" | Draft" if pr.draft else "")
            + (" | Merged" if pr.merged else "")
        )
        st.caption(
            f"Base: {_code(pr.base_ref or pr.base_sha[:7])} {_code(pr.base_sha[:12])} -> "
            f"Head: {_code(pr.head_ref or pr.head_sha[:7])} {_code(pr.head_sha[:12])} | "
            f"Changed files: {len(analysis.files)} | Added lines: +{analysis.total_added_lines} | "
            f"Removed lines: -{analysis.total_removed_lines}"
        )
        if pr.html_url:
            st.caption(f"GitHub URL: {_code(pr.html_url)}")
        files_without = [file_diff.path for file_diff in analysis.files_without_line_details]
        if files_without:
            st.warning(
                "Some changed files have no line-by-line diff (binary or too large): "
                f"{', '.join(files_without)}. Inline comments will be disabled and the review will use "
                "a safe summary-only preview instead of inventing line locations."
            )
        if not analysis.files:
            st.info("This pull request has no changed files to review.")


def _render_preview(result: PullRequestReviewResult) -> None:
    preview: PullRequestReviewPreview = result.preview
    st.markdown("#### GitHub submission preview (not published)")
    st.caption(
        "This is a local preview only. Nothing has been sent to GitHub. Publishing requires the explicit "
        "confirmation checkbox and button below."
    )
    st.caption(
        f"Summary body: {len(preview.summary_body):,} characters | "
        f"Inline comments: {preview.inline_comment_count} | "
        f"Findings in summary only: {len(preview.unmapped_finding_ids)} | "
        f"Safe summary-only mode: {'yes' if preview.fallback_to_summary else 'no'}"
    )
    for warning in preview.warnings:
        st.warning(warning)
    with st.expander("Review summary body (Markdown)", expanded=True):
        st.code(preview.summary_body, language="markdown")

    if preview.inline_comments:
        with st.expander(f"Inline comments ({preview.inline_comment_count})", expanded=True):
            for index, comment in enumerate(preview.inline_comments, start=1):
                location = f"{comment.get('path')}:{comment.get('line')}"
                st.markdown(
                    f"**{index}. {_code(location)}** ({_md(str(comment.get('side') or 'RIGHT'))} side)"
                )
                st.code(str(comment.get("body") or ""), language="markdown")
    else:
        st.caption("No inline comments will be posted; every finding is included in the summary body.")


def render_github_pr_page(settings: Settings) -> None:
    """Render the GitHub Pull Request Review page."""
    st.markdown("## 🔀 GitHub Pull Request Review")
    st.caption(
        "Review the changes of an accessible GitHub pull request with the five-agent pipeline using your "
        "local Ollama model. Public repositories work without a token; private repositories require a valid "
        "GITHUB_TOKEN in .env with access to the repository. A preview is always shown first, and nothing "
        "is posted to GitHub unless you explicitly confirm publication."
    )

    with st.container(border=True):
        st.markdown("##### 1 · Load a pull request")
        col_repo, col_number = st.columns([4, 1], vertical_alignment="bottom")
        with col_repo:
            repo_url = st.text_input(
                "GitHub repository URL",
                placeholder="https://github.com/owner/repo",
                key="pr_repo_url",
                help="A github.com repository URL (public, or private with GITHUB_TOKEN access).",
            )
        with col_number:
            pr_number = int(
                st.number_input(
                    "Pull request number",
                    min_value=1,
                    max_value=1_000_000,
                    value=1,
                    step=1,
                    key="pr_number",
                )
            )
        load_clicked = st.button("Load pull request", key="pr_load_button", type="primary")
        st.caption(f"GitHub token: {_token_status(settings)}")

    if load_clicked:
        for key in (
            _STATE_LOADED,
            _STATE_RESULT,
            _STATE_PUBLISH,
            _STATE_PUBLISH_ERROR,
            "pr_confirm_publish",
        ):
            st.session_state.pop(key, None)
        try:
            client = GitHubClient(repo_url, token=settings.github_token or None)
            pull_request, comparison = prepare_pull_request(client, pr_number)
        except (RepositoryError, GitHubError) as exc:
            st.error(f"Pull request could not be loaded: {_safe_error(exc, settings)}")
        except Exception as exc:
            logger.exception("Unexpected error while loading a GitHub pull request")
            st.error(f"Pull request could not be loaded: {_safe_error(exc, settings)}")
        else:
            st.session_state[_STATE_LOADED] = {
                "client": client,
                "pull_request": pull_request,
                "comparison": comparison,
                "repository": getattr(client, "slug", "") or repo_url,
            }

    loaded = st.session_state.get(_STATE_LOADED)
    if not isinstance(loaded, dict):
        st.info(
            "Enter a GitHub repository URL and pull-request number above, then load the pull request to "
            "inspect its changed files and run a local AI review."
        )
        return

    pull_request = loaded.get("pull_request")
    comparison = loaded.get("comparison")
    client = loaded.get("client")
    if not isinstance(pull_request, PullRequestInfo) or not isinstance(comparison, CommitComparison):
        st.warning("The loaded pull request is no longer available. Please load it again.")
        return

    _render_loaded_pull_request(loaded)

    with st.container(border=True):
        st.markdown("##### 2 · Run the local AI review")
        col_model, col_run = st.columns([2, 1], vertical_alignment="bottom")
        with col_model:
            model_input = st.text_input(
                "Ollama model for this review",
                value=settings.ollama_model,
                key="pr_review_model",
                help="Any model installed in Ollama, for example llama3.2:1b.",
            )
        with col_run:
            run_clicked = st.button(
                "Run AI review for this pull request",
                key="pr_run_button",
                type="primary",
            )

    if run_clicked:
        st.session_state.pop(_STATE_RESULT, None)
        st.session_state.pop(_STATE_PUBLISH, None)
        st.session_state.pop(_STATE_PUBLISH_ERROR, None)
        # Require fresh explicit confirmation for every new preview/review.
        st.session_state.pop("pr_confirm_publish", None)
        chosen_model = (model_input or "").strip()
        if not chosen_model:
            st.error("Please enter an Ollama model name, for example llama3.2:1b.")
        else:
            try:
                with st.spinner(
                    f"Running the AI review with '{chosen_model}'. Local models can take a few minutes..."
                ):
                    result = run_pull_request_review(
                        client,
                        pull_request.number,
                        settings=settings,
                        model=chosen_model,
                        pull_request=pull_request,
                        comparison=comparison,
                    )
            except Exception as exc:
                logger.exception("The GitHub pull request review could not run")
                st.error(f"The pull request review could not run: {_safe_error(exc, settings)}")
            else:
                st.session_state[_STATE_RESULT] = result

    result = st.session_state.get(_STATE_RESULT)
    if not isinstance(result, PullRequestReviewResult):
        return
    if not isinstance(result.review, FinalReview) or not isinstance(result.preview, PullRequestReviewPreview):
        return

    st.markdown("#### GitHub pull request review result")
    st.info(
        f"Review type: **{GITHUB_PR_REVIEW_LABEL}** (PR #{result.pull_request.number}). "
        "The review ran locally; nothing has been published to GitHub."
    )
    _render_review(result.review)
    if result.review.persistence_id:
        st.caption(f"Saved to Review History as review ID {_code(result.review.persistence_id)}.")
    if result.review.persistence_error:
        st.warning(
            "This pull-request review finished but was not saved to Review History: "
            f"{result.review.persistence_error}"
        )

    _render_preview(result)

    with st.container(border=True):
        st.markdown("##### 3 · Explicit confirmation and publish")
        confirmed = st.checkbox(
            f"I reviewed the preview above and confirm publishing this review to GitHub pull request "
            f"#{result.pull_request.number}.",
            key="pr_confirm_publish",
        )
        publish_clicked = st.button("Publish review to GitHub", key="pr_publish_button")
        st.caption(
            "Publishing sends the summary body and inline comments to GitHub using your configured token. "
            "ReviewGuard AI never posts automatically."
        )

    if publish_clicked:
        st.session_state.pop(_STATE_PUBLISH_ERROR, None)
        if isinstance(st.session_state.get(_STATE_PUBLISH), dict):
            # This preview was already published; keep the success message and
            # never post the same review twice from one preview.
            pass
        elif not confirmed:
            st.session_state[_STATE_PUBLISH_ERROR] = (
                "Explicit confirmation is required before publishing; nothing was sent to GitHub."
            )
        else:
            try:
                published = publish_pr_review(client, result.preview, confirm=True)
            except (GitHubConfirmationError, GitHubError, RepositoryError) as exc:
                logger.warning("Publishing the pull-request review failed: %s", _safe_error(exc, settings))
                st.session_state[_STATE_PUBLISH_ERROR] = _safe_error(exc, settings)
            except Exception as exc:
                logger.exception("Unexpected error while publishing the pull-request review")
                st.session_state[_STATE_PUBLISH_ERROR] = _safe_error(exc, settings)
            else:
                st.session_state[_STATE_PUBLISH] = published

    publish_error = st.session_state.get(_STATE_PUBLISH_ERROR)
    publish_result = st.session_state.get(_STATE_PUBLISH)
    if publish_error:
        st.error(f"The review was not published: {publish_error}")
    elif isinstance(publish_result, dict):
        url = str(publish_result.get("html_url") or "")
        st.success(
            f"Review published to GitHub pull request #{result.pull_request.number}."
            + (f" URL: {_code(url)}" if url else "")
        )


__all__ = ["render_github_pr_page"]
