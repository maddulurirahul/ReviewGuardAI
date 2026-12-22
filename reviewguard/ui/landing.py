"""Streamlit landing page for ReviewGuard AI.

The page has three parts:
  1. A short introduction explaining what ReviewGuard AI is.
  2. A live system-status panel showing whether Ollama and the configured
     model are available.
  3. A roadmap showing what is done and what is still planned.
"""

from __future__ import annotations

import logging

import streamlit as st

from reviewguard import APP_NAME, __version__
from reviewguard.config import Settings
from reviewguard.ollama_client import ConnectionStatus, OllamaClient

logger = logging.getLogger(__name__)

_STATUS_STATE_KEY = "ollama_status"

# (phase, title, description, done?)
_ROADMAP = (
    ("Phase 1", "Project foundation", "Project setup, configuration, logging and Ollama connection checks.", True),
    ("Phase 2", "Git repository integration", "Local and public GitHub repositories, commit history, commit comparison and line-accurate diffs.", True),
    ("Phase 3", "AI review engine", "Five agents orchestrated with LangGraph: change understanding, security, error handling, test coverage and final review, using local Ollama models.", True),
    ("Phase 4", "Large-codebase chunking & recovery", "Splits large diffs into overlapping chunks, reviews each independently with all five agents, retries failed chunks and merges/deduplicates findings.", True),
    ("Phase 5", "Review quality & false-positive reduction", "Deterministic evidence validation, confidence calibration, severity calibration, duplicate/overlap detection, finding caps and explainable quality decisions.", True),
    ("Phase 6", "Historical bug benchmarking", "Deterministic synthetic historical bug benchmark, review/ground-truth separation, explainable matching, metrics and JSON history.", True),
    ("Phase 7", "Dashboard, persistence & reports", "SQLite review/benchmark persistence, Dashboard, Review History, JSON/Markdown/HTML reports, Benchmark history/metrics and Settings.", True),
    ("Phase 8", "Pasted code, GitHub PRs & v1.0.0", "Pasted-code review, GitHub pull request review previews with explicit publish confirmation, private repository support and release polish.", True),
    ("Future", "Future enhancements", "Planned follow-up improvements; see the README roadmap.", False),
)

_CSS = """
<style>
.rg-hero {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 55%, #0e7490 100%);
    border-radius: 18px;
    padding: 2.2rem 2.4rem 2rem 2.4rem;
    color: #f8fafc;
    margin-bottom: 0.5rem;
}
.rg-hero h1 {
    color: #ffffff;
    font-size: 2.5rem;
    margin: 0.6rem 0 0.4rem 0;
    padding: 0;
}
.rg-hero p {
    color: #dbeafe;
    font-size: 1.08rem;
    line-height: 1.55;
    margin: 0;
    max-width: 62rem;
}
.rg-badge {
    display: inline-block;
    background: rgba(255, 255, 255, 0.16);
    border: 1px solid rgba(255, 255, 255, 0.3);
    color: #e0f2fe;
    padding: 0.22rem 0.75rem;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
    letter-spacing: 0.02em;
}
.rg-tags {
    margin-top: 1.1rem;
}
.rg-tag {
    display: inline-block;
    background: rgba(255, 255, 255, 0.1);
    color: #e0f2fe;
    border-radius: 999px;
    padding: 0.22rem 0.75rem;
    font-size: 0.82rem;
    margin-right: 0.45rem;
    margin-top: 0.3rem;
}
.rg-phase-done {
    display: inline-block;
    background: #dcfce7;
    color: #166534;
    border-radius: 999px;
    padding: 0.15rem 0.65rem;
    font-size: 0.78rem;
    font-weight: 600;
}
.rg-phase-planned {
    display: inline-block;
    background: #f1f5f9;
    color: #475569;
    border-radius: 999px;
    padding: 0.15rem 0.65rem;
    font-size: 0.78rem;
    font-weight: 600;
}
</style>
"""

_HERO_HTML = f"""
<div class="rg-hero">
  <span class="rg-badge">Phase 8 &middot; Pasted-code &amp; GitHub PR reviews ready</span>
  <h1>&#128737;&#65039; {APP_NAME}</h1>
  <p>
    An open-source, AI-powered agentic code reviewer that runs on your own machine
    with local Ollama models. No paid AI APIs and no code leaves your computer.
  </p>
  <div class="rg-tags">
    <span class="rg-tag">&#128013; Python</span>
    <span class="rg-tag">&#127880; Streamlit</span>
    <span class="rg-tag">&#129433; Ollama</span>
    <span class="rg-tag">&#129504; LangGraph</span>
    <span class="rg-tag">&#128274; 100% local</span>
    <span class="rg-tag">v{__version__}</span>
  </div>
</div>
"""


def check_ollama(settings: Settings) -> ConnectionStatus:
    """Run a connection check and return a status object (never raises)."""
    client = OllamaClient.from_settings(settings)
    try:
        return client.check_connection()
    except Exception as exc:  # safety net: a status check must never crash the page
        logger.exception("Unexpected error during the Ollama connection check")
        return ConnectionStatus(
            reachable=False,
            host=settings.ollama_host,
            configured_model=settings.ollama_model,
            model_available=False,
            message=f"Unexpected error while checking Ollama: {exc}",
        )


def _render_connection_card(status: ConnectionStatus) -> None:
    """Left card: is Ollama reachable and is the configured model ready?"""
    with st.container(border=True):
        st.markdown("##### &#129433; Ollama connection")
        if status.reachable and status.model_available:
            st.success(status.message, icon="✅")
        elif status.reachable:
            st.warning(status.message, icon="⚠️")
        else:
            st.error(status.message, icon="❌")

        col_server, col_model, col_latency = st.columns(3)
        col_server.metric("Server", "Online" if status.reachable else "Offline")
        col_model.metric("Model", "Ready" if status.model_available else "Not ready")
        latency = f"{status.latency_ms:.0f} ms" if status.latency_ms is not None else "—"
        col_latency.metric("Response time", latency)

        if status.available_models:
            st.caption("Models installed in Ollama")
            st.code(", ".join(status.available_models), language=None)
        elif status.reachable:
            st.caption("No models are installed yet. Run `ollama pull llama3.2:1b` to download one.")


def _render_configuration_card(settings: Settings) -> None:
    """Right card: the settings the app is currently running with."""
    with st.container(border=True):
        st.markdown("##### &#9881;&#65039; Current configuration")
        rows = (
            ("Ollama host", settings.ollama_host),
            ("Configured model", settings.ollama_model),
            ("Request timeout", f"{settings.ollama_timeout:g} seconds"),
            ("Log level", settings.log_level),
            ("Environment", settings.app_env),
            ("Log file", str(settings.log_file)),
        )
        for label, value in rows:
            col_label, col_value = st.columns([2, 4])
            col_label.markdown(f":gray[{label}]")
            col_value.markdown(f"`{value}`")
        st.caption("Values come from your .env file (see .env.example). Restart the app after changing them.")


def _render_system_status(settings: Settings) -> None:
    """Show the live Ollama status and the current configuration."""
    if _STATUS_STATE_KEY not in st.session_state:
        st.session_state[_STATUS_STATE_KEY] = check_ollama(settings)
    status: ConnectionStatus = st.session_state[_STATUS_STATE_KEY]

    header_left, header_right = st.columns([4, 1], vertical_alignment="center")
    with header_left:
        st.markdown("### System status")
    with header_right:
        if st.button("Re-check connection", type="primary"):
            logger.info("User requested a fresh Ollama connection check")
            st.session_state[_STATUS_STATE_KEY] = check_ollama(settings)
            st.rerun()

    status_col, config_col = st.columns(2, gap="medium")
    with status_col:
        _render_connection_card(status)
    with config_col:
        _render_configuration_card(settings)


def _render_roadmap() -> None:
    """Show what each phase of the project is about."""
    columns = st.columns(len(_ROADMAP))
    for column, (phase, title, description, done) in zip(columns, _ROADMAP):
        with column:
            with st.container(border=True):
                badge_class = "rg-phase-done" if done else "rg-phase-planned"
                badge_text = "&#9989; Done" if done else "&#128197; Planned"
                st.markdown(
                    f'<span class="{badge_class}">{badge_text}</span>'
                    f"<div style='margin-top:0.6rem;font-weight:600;'>{phase} &middot; {title}</div>",
                    unsafe_allow_html=True,
                )
                st.caption(description)


def render_landing_page(settings: Settings) -> None:
    """Render the complete landing page."""
    st.markdown(_CSS, unsafe_allow_html=True)
    st.markdown(_HERO_HTML, unsafe_allow_html=True)
    st.caption(
        "➡️ Use the sidebar to open **Dashboard** for live totals from SQLite, **Repository** to "
        "inspect a local Git repository or public GitHub repository, compare commits, view "
        "line-accurate diffs and run the five-agent AI review with your local Ollama model, "
        "**AI Review** for the review workspace, **Review History** to search and inspect persisted "
        "reviews, **Benchmark** to run the deterministic historical bug benchmark and inspect "
        "history/metrics, **Reports** to preview and download JSON, Markdown and HTML reports, "
        "**Pasted Code** to review pasted source code, **GitHub PR** to review a pull request with "
        "a local preview and explicit publish confirmation, and **Settings** to review safe "
        "configuration and save mutable review settings."
    )

    _render_system_status(settings)

    st.markdown("### &#128506;&#65039; Project roadmap")
    _render_roadmap()

    st.divider()
    st.caption(
        f"{APP_NAME} v{__version__} · Free and open-source · Runs locally with Ollama · "
        "Logs are written to the log file shown above."
    )
