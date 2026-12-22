"""Streamlit page for Phase 8 pasted-code review.

Pasted source code is reviewed with the same five-agent pipeline as Git
reviews, but is clearly labelled as a **pasted-code review** (not a Git
repository review). Source code is never executed and no test files are
inspected. Empty or oversized input is rejected before any model is called.
"""

from __future__ import annotations

import logging

import streamlit as st

from reviewguard.analysis.code_loader import (
    LANGUAGE_SPECS,
    MAX_PASTED_CODE_CHARS,
    MAX_PASTED_CODE_LINES,
    PastedCodeError,
    language_label,
    normalize_language,
    supported_languages,
)
from reviewguard.config import Settings
from reviewguard.pasted_review import PastedReviewResult, run_pasted_code_review
from reviewguard.ui.review import _code, _render_review

logger = logging.getLogger(__name__)

_STATE_RESULT = "pasted_review_result"


def _language_label_safe(language: str) -> str:
    try:
        return language_label(language)
    except PastedCodeError:
        return str(language)


def render_pasted_code_page(settings: Settings) -> None:
    """Render the Pasted Code Review page."""
    st.markdown("## 📋 Pasted Code Review")
    st.caption(
        "Review source code that you paste directly here. This is a **pasted-code review** "
        "(not a Git or GitHub repository review): the source is never executed, no test files are "
        "inspected, and findings are checked against the exact pasted line numbers. "
        f"Input limits: {MAX_PASTED_CODE_CHARS:,} characters and {MAX_PASTED_CODE_LINES:,} lines."
    )

    languages = list(supported_languages())
    with st.container(border=True):
        col_language, col_file, col_model = st.columns([1, 1, 1])
        with col_language:
            language = st.selectbox(
                "Language",
                options=languages,
                key="pasted_code_language",
                format_func=lambda value: LANGUAGE_SPECS.get(value, (value, ""))[0],
                help="Choose the language of the pasted code so the file extension and prompts match.",
            )
        with col_file:
            file_name = st.text_input(
                "File name (optional)",
                key="pasted_code_file_name",
                placeholder=f"pasted_code{LANGUAGE_SPECS.get(language, ('', '.txt'))[1]}",
                help="Used only as a safe display path in findings and reports; folders and '..' are not allowed.",
            )
        with col_model:
            model_input = st.text_input(
                "Ollama model for this review",
                value=settings.ollama_model,
                key="pasted_code_model",
                help="Any model installed in Ollama, for example llama3.2:1b.",
            )

        code = st.text_area(
            "Source code",
            key="pasted_code_input",
            height=320,
            placeholder="Paste source code here (it is validated and reviewed locally; it is never executed).",
        )
        line_count = len(code.splitlines()) if code else 0
        st.caption(
            f"Pasted input: {len(code):,} / {MAX_PASTED_CODE_CHARS:,} characters, "
            f"{line_count:,} / {MAX_PASTED_CODE_LINES:,} lines."
        )
        run_clicked = st.button(
            "Run pasted-code review",
            key="pasted_code_run_button",
            type="primary",
        )

    if run_clicked:
        chosen_model = (model_input or "").strip()
        st.session_state.pop(_STATE_RESULT, None)
        if not chosen_model:
            st.error("Please enter an Ollama model name, for example llama3.2:1b.")
        else:
            try:
                with st.spinner(
                    f"Running the pasted-code review with '{chosen_model}'. "
                    "Local models can take a few minutes..."
                ):
                    result = run_pasted_code_review(
                        code,
                        language=language,
                        file_name=file_name.strip() or None,
                        settings=settings,
                        model=chosen_model,
                    )
            except PastedCodeError as exc:
                st.error(f"Pasted-code input error: {exc}")
            except Exception as exc:  # the review engine reports agent failures itself
                logger.exception("Unexpected error while running the pasted-code review")
                st.session_state.pop(_STATE_RESULT, None)
                st.error(f"The pasted-code review could not run: {exc.__class__.__name__}: {exc}")
            else:
                st.session_state[_STATE_RESULT] = result

    stored = st.session_state.get(_STATE_RESULT)
    if isinstance(stored, PastedReviewResult):
        st.markdown("#### Pasted-code review result")
        st.info(
            "Review type: **Pasted code** (not a Git repository review). "
            f"File: {_code(stored.change.file_path)} | "
            f"Language: {_language_label_safe(stored.change.language)} | "
            f"Lines reviewed: {stored.change.line_count}. "
            "The synthetic base/target hashes shown below are placeholders for pasted input."
        )
        _render_review(stored.review)
        if stored.review.persistence_id:
            st.caption(f"Saved to Review History as review ID {_code(stored.review.persistence_id)}.")
        if stored.review.persistence_error:
            st.warning(
                "This pasted-code review finished but was not saved to Review History: "
                f"{stored.review.persistence_error}"
            )


__all__ = ["render_pasted_code_page"]
