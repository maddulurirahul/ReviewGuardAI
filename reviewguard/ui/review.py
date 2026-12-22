"""Streamlit panel for the Phase 3 multi-agent AI review.

The panel is shown on the Repository page after two commits have been
compared. It runs ``reviewguard.agents.graph.run_review`` using the local
Ollama configuration and displays the structured ``FinalReview``:

* a completion banner that clearly says when a review is incomplete,
* summary, key risks, recommendations and limitations,
* the status of every agent that ran,
* findings grouped by category with severity, confidence, certainty,
  exact line numbers, code evidence and the recommended fix,
* an optional **Quality decisions** expander explaining every accepted,
  adjusted, preserved, rejected, duplicate or trimmed finding,
* the Change Understanding summary.

This module only displays results and handles Streamlit state; all review
logic lives in ``reviewguard.agents``.
"""

from __future__ import annotations

import logging
import re

import streamlit as st

from reviewguard.agents.graph import run_review
from reviewguard.agents.schemas import CATEGORY_ORDER, Certainty, FinalReview, ReviewFinding
from reviewguard.config import Settings
from reviewguard.integrations.repository import CommitComparison

logger = logging.getLogger(__name__)

_RESULT_KEY = "repo_review_result"

_MARKDOWN_SPECIAL = re.compile(r"([\\`*_{}\[\]<>()#+\-.!|~])")


def _md(text: str) -> str:
    """Escape Markdown special characters in model-generated text."""
    return _MARKDOWN_SPECIAL.sub(r"\\\1", str(text))


def _code(text: str) -> str:
    return "`" + str(text).replace("`", "'") + "`"


def _render_finding(finding: ReviewFinding) -> None:
    """Show one finding with its exact location, evidence and fix."""
    with st.container(border=True):
        st.markdown(f"**{_md(finding.id)} - {_md(finding.title)}**")
        certainty_label = "Confirmed" if finding.certainty == Certainty.CONFIRMED else "Potential risk"
        st.caption(
            f"Severity: {finding.severity.value} | Confidence: {finding.confidence:.0%} | "
            f"{certainty_label} | Source: {finding.source_agent}"
        )
        lines: list[str] = []
        if finding.base_line is not None:
            lines.append(f"base line {finding.base_line}")
        if finding.target_line is not None:
            lines.append(f"target line {finding.target_line}")
        line_detail = ", ".join(lines) if lines else f"{finding.side.value} line {finding.line}"
        st.markdown(
            f"Location: {_code(f'{finding.file_path}:{finding.line}')} ({finding.side.value} side; {line_detail})"
        )
        st.markdown(_md(finding.description))
        st.caption("Code evidence (verified against the diff)")
        st.code(finding.code_evidence or "(no code)", language=None)
        st.markdown(f"**Recommended fix:** {_md(finding.recommended_fix)}")


def _render_review(review: FinalReview) -> None:
    """Render a complete or explicitly incomplete ``FinalReview``."""
    if review.empty_diff:
        st.info(review.summary)
        return

    if review.complete:
        st.success(f"Review complete: all five agents finished. Model: {_code(review.model)}.")
    else:
        missing_agents = review.failed_agents + review.skipped_agents
        st.error(
            "INCOMPLETE REVIEW: these agents did not complete: "
            f"{', '.join(missing_agents) or 'unknown'}. Do not treat this result as a complete review."
        )

    metrics = st.columns(4)
    metrics[0].metric("Findings", len(review.findings))
    metrics[1].metric("Confirmed", len(review.confirmed_findings))
    metrics[2].metric("Potential risks", len(review.potential_findings))
    metrics[3].metric("Duration", f"{review.duration_seconds:.1f} s")
    st.caption(
        f"Model: {_code(review.model)} | base {_code(review.base_sha[:7])} -> target {_code(review.target_sha[:7])} | "
        f"{review.duplicates_removed} duplicate(s) removed | {review.rejected_findings} invalid finding(s) rejected"
    )

    st.markdown("#### Summary")
    st.markdown(_md(review.summary))

    if review.key_risks:
        st.markdown("#### Key risks")
        for risk in review.key_risks:
            st.markdown(f"- {_md(risk)}")

    if review.recommendations:
        st.markdown("#### Recommendations")
        for recommendation in review.recommendations:
            st.markdown(f"- {_md(recommendation)}")

    if review.limitations:
        st.warning("Limitations:\n" + "\n".join(f"- {item}" for item in review.limitations))

    st.markdown("#### Agent runs")
    for run in review.agent_runs:
        detail = f" - {_md(run.detail)}" if run.detail else ""
        st.markdown(
            f"- **{_md(run.agent)}**: {run.status.value} ({run.duration_seconds:.1f} s){detail}"
        )

    if review.errors:
        with st.expander("Agent errors"):
            for error in review.errors:
                st.markdown(f"- **{_md(error.agent)}** ({_md(error.error_type)}): {_md(error.message)}")

    st.markdown("#### Findings")
    if not review.findings:
        st.info("No findings were reported by the agents for this comparison.")
    for category in CATEGORY_ORDER:
        findings = review.findings_in_category(category)
        if not findings:
            continue
        st.markdown(f"##### {category.value} ({len(findings)})")
        for finding in findings:
            _render_finding(finding)

    if review.quality_decisions:
        with st.expander("Quality decisions"):
            for decision in review.quality_decisions:
                chunk = f"chunk {decision.chunk_index}" if decision.chunk_index is not None else "no chunk"
                location = f"{decision.file_path}:{decision.line}"
                st.markdown(
                    f"- **{_md(decision.action.value)}** ({_md(decision.stage)}, {_md(chunk)}) - "
                    f"{_md(decision.title)} at {_code(location)}: {_md(decision.explanation)}"
                )
                if decision.adjusted_value and decision.adjusted_value != decision.original_value:
                    st.caption(
                        f"{decision.original_value} -> {decision.adjusted_value}"
                    )

    inspected = ", ".join(review.inspected_test_files) if review.inspected_test_files else "none"
    st.caption(
        f"Test files inspected: {inspected} (inspection "
        f"{'complete' if review.test_inspection_complete else 'incomplete'})."
    )

    if review.understanding is not None:
        understanding = review.understanding
        with st.expander("Change understanding"):
            st.markdown("**Purpose**")
            st.markdown(_md(understanding.purpose))
            if understanding.important_changes:
                st.markdown("**Important changes**")
                for item in understanding.important_changes:
                    st.markdown(f"- {_md(item)}")
            if understanding.file_summaries:
                st.markdown("**Affected files**")
                for summary in understanding.file_summaries:
                    st.markdown(
                        f"- {_code(summary.file_path)} ({summary.change_type or 'changed'}): {_md(summary.summary)}"
                    )


def render_review_panel(
    comparison: CommitComparison,
    source: object,
    settings: Settings,
    *,
    key_prefix: str = "repo",
) -> None:
    """Let the user run the AI review for ``comparison`` and show the result."""
    st.markdown("### AI Review (Phase 3)")
    st.caption(
        "Runs five local agents with LangGraph: Change Understanding, Security Review, Error Handling Review, "
        "Test Coverage Review and Final Review. Findings are checked against the real diff. "
        "Nothing leaves your computer, and local models can take a few minutes per review."
    )

    with st.container(border=True):
        col_model, col_note = st.columns([2, 3], vertical_alignment="bottom")
        with col_model:
            model_input = st.text_input(
                "Ollama model for this review",
                value=settings.ollama_model,
                key=f"{key_prefix}_review_model",
                help="Any model installed in Ollama, for example llama3.2:1b. Change it here to try another model.",
            )
        with col_note:
            st.caption(
                f"Ollama host: {_code(settings.ollama_host)} | review timeout: "
                f"{settings.ollama_review_timeout:g} s per agent call. The review inspects relevant test files "
                "at the target commit (read-only) before the Test Coverage Agent runs."
            )
        run_clicked = st.button("Run AI review", key=f"{key_prefix}_review_run_button", type="primary")

    if run_clicked:
        chosen_model = (model_input or "").strip()
        if not chosen_model:
            st.error("Please enter an Ollama model name, for example llama3.2:1b.")
        else:
            stored = st.session_state.get(_RESULT_KEY)
            if isinstance(stored, dict) and stored.get("comparison") is comparison:
                st.session_state.pop(_RESULT_KEY, None)
            try:
                with st.spinner(
                    f"Running the AI review with '{chosen_model}'. Local models can take a few minutes..."
                ):
                    review = run_review(comparison, settings=settings, model=chosen_model, source=source)
            except Exception as exc:  # the review engine reports agent failures itself
                logger.exception("Unexpected error while running the AI review")
                st.session_state.pop(_RESULT_KEY, None)
                st.error(f"The AI review could not run: {exc}")
            else:
                st.session_state[_RESULT_KEY] = {"comparison": comparison, "review": review}

    stored = st.session_state.get(_RESULT_KEY)
    if isinstance(stored, dict) and stored.get("comparison") is comparison:
        review = stored.get("review")
        if isinstance(review, FinalReview):
            st.markdown("#### AI review result")
            _render_review(review)
