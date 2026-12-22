"""Phase 7 UI test: app.py navigation registers all pages and renders Home.

The landing Ollama status check is stubbed so no network endpoint (and never a
model) is called. The app uses a temporary SQLite database only.
"""

from __future__ import annotations

import logging
import tempfile
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from tests.phase7_ui_helpers import settings_script_expr


class AppNavigationTests(unittest.TestCase):
    def test_navigation_includes_phase7_pages_and_preserves_existing_pages(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            script = settings_script_expr(tmp)
            script += (
                "import streamlit as st\n"
                "orig_nav = st.navigation\n"
                "def nav(pages, **kwargs):\n"
                "    st.session_state['nav_snapshot'] = [\n"
                "        (page.title, getattr(page, 'url_path', None)) for page in pages\n"
                "    ]\n"
                "    st.session_state['nav_kwargs'] = kwargs\n"
                "    return orig_nav(pages, **kwargs)\n"
                "st.navigation = nav\n"
                "import app\n"
                "app.render_landing_page = lambda settings: st.markdown('HOME PAGE STUB')\n"
                "app.get_settings = lambda: settings\n"
                "app.main()\n"
            )
            at = AppTest.from_string(script, default_timeout=120)
            at.run()
            try:
                self.assertEqual(len(at.exception), 0, [str(exc.value) for exc in at.exception])
                self.assertIn("HOME PAGE STUB", "\n".join(m.value for m in at.markdown))
                self.assertEqual(
                    at.session_state["nav_snapshot"],
                    [
                        ("Home", ""),
                        ("Dashboard", "dashboard"),
                        ("Repository", "repository"),
                        ("AI Review", "ai-review"),
                        ("Pasted Code", "pasted-code"),
                        ("GitHub PR", "github-pr"),
                        ("Review History", "review-history"),
                        ("Benchmark", "benchmark"),
                        ("Reports", "reports"),
                        ("Settings", "settings"),
                    ],
                )
                self.assertEqual(
                    at.session_state["nav_kwargs"],
                    {"position": "sidebar", "expanded": True},
                )
                # Database setup happened on the temporary path, never the production file.
                self.assertTrue((tmp / "phase7-ui.db").exists())
            finally:
                # Close the log file handler opened by setup_logging so Windows
                # can remove the temporary directory.
                logging.shutdown()


if __name__ == "__main__":
    unittest.main()
