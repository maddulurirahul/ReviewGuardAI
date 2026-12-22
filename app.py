"""ReviewGuard AI - Streamlit entry point.

Run the app from the project folder with:

    .venv\\Scripts\\python.exe -m streamlit run app.py

Pages reachable from the sidebar:
  * Home           - project overview, Ollama status and roadmap
  * Dashboard      - live SQLite totals for reviews, findings and benchmarks
  * Repository     - inspect local Git / public GitHub repositories, compare
                     commits and run the five-agent AI review
  * AI Review      - the full repository + AI review workspace
  * Pasted Code    - review pasted source code (never executed)
  * GitHub PR      - review a pull request, preview and explicitly publish
  * Review History - search, filter, paginate and inspect persisted reviews
  * Benchmark      - historical bug benchmark, JSON + SQLite history and metrics
  * Reports        - preview and download JSON / Markdown / HTML reports
  * Settings       - view safe settings and persist mutable review overrides

This file only wires the pieces together. The real logic lives in the
``reviewguard`` package so it stays easy to read and test.
"""

from __future__ import annotations

import logging

import streamlit as st

from reviewguard import APP_NAME
from reviewguard.config import get_settings
from reviewguard.logging_config import setup_logging
from reviewguard.ui.benchmark import render_benchmark_page
from reviewguard.ui.common import load_effective_settings
from reviewguard.ui.dashboard import render_dashboard_page
from reviewguard.ui.github_pr import render_github_pr_page
from reviewguard.ui.history import render_history_page
from reviewguard.ui.landing import render_landing_page
from reviewguard.ui.pasted_code import render_pasted_code_page
from reviewguard.ui.reports import render_reports_page
from reviewguard.ui.repository import render_repository_page
from reviewguard.ui.settings import render_settings_page

logger = logging.getLogger(__name__)


def main() -> None:
    """Load settings, set up logging and show the selected page."""
    base_settings = get_settings()
    setup_logging(base_settings)
    # Environment/.env values stay the fallback; valid overrides persisted in
    # SQLite are applied without ever letting a database error crash the app.
    settings = load_effective_settings(base_settings)

    st.set_page_config(
        page_title=f"{APP_NAME} - AI Code Reviewer",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    def home_page() -> None:
        render_landing_page(settings)

    def dashboard_page() -> None:
        render_dashboard_page(settings)

    def repository_page() -> None:
        render_repository_page(settings)

    def ai_review_page() -> None:
        # The AI Review workspace is the Repository page with its Phase 3
        # five-agent review panel; both navigation entries stay available.
        render_repository_page(settings)

    def pasted_code_page() -> None:
        render_pasted_code_page(settings)

    def github_pr_page() -> None:
        render_github_pr_page(settings)

    def history_page() -> None:
        render_history_page(settings)

    def benchmark_page() -> None:
        render_benchmark_page(settings)

    def reports_page() -> None:
        render_reports_page(settings)

    def settings_page() -> None:
        render_settings_page(settings)

    navigation = st.navigation(
        [
            st.Page(home_page, title="Home", icon="🏠", default=True),
            st.Page(dashboard_page, title="Dashboard", icon="📊", url_path="dashboard"),
            st.Page(repository_page, title="Repository", icon="📁", url_path="repository"),
            st.Page(ai_review_page, title="AI Review", icon="🤖", url_path="ai-review"),
            st.Page(pasted_code_page, title="Pasted Code", icon="📋", url_path="pasted-code"),
            st.Page(github_pr_page, title="GitHub PR", icon="🔀", url_path="github-pr"),
            st.Page(history_page, title="Review History", icon="📚", url_path="review-history"),
            st.Page(benchmark_page, title="Benchmark", icon="🧪", url_path="benchmark"),
            st.Page(reports_page, title="Reports", icon="📄", url_path="reports"),
            st.Page(settings_page, title="Settings", icon="⚙️", url_path="settings"),
        ],
        position="sidebar",
        expanded=True,
    )
    navigation.run()


if __name__ == "__main__":
    main()
