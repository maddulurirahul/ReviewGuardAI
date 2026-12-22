"""Phase 7 UI tests for the safe Settings page (AppTest, temporary SQLite only)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from reviewguard.config import MUTABLE_SETTING_SPECS
from reviewguard.storage import Database, SettingsRepository
from reviewguard.ui.common import load_effective_settings
from tests.phase7_ui_helpers import (
    UI_SECRET_TOKEN,
    settings_script_expr,
    ui_settings,
)


def _texts(items) -> list[str]:
    return [str(getattr(item, "value", "")) for item in items]


class SettingsPageTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def _script(
        self,
        *,
        name: str = "phase7-ui.db",
        include_token: bool = False,
        broken_db: Path | None = None,
    ) -> str:
        script = settings_script_expr(self.tmp, name=name, include_token=include_token)
        if broken_db is not None:
            script += (
                "from dataclasses import replace\n"
                f"settings = replace(settings, database_path=Path({str(broken_db)!r}))\n"
            )
        script += (
            "from reviewguard.ui.common import load_effective_settings\n"
            "from reviewguard.ui.settings import render_settings_page\n"
            "render_settings_page(load_effective_settings(settings))\n"
        )
        return script

    def _new_app(self, script: str) -> AppTest:
        app = AppTest.from_string(script, default_timeout=120)
        app.run()
        self.assertEqual(len(app.exception), 0, [str(exc.value) for exc in app.exception])
        return app

    def _all_values(self, app: AppTest) -> str:
        values: list[str] = []
        for collection in (
            app.markdown,
            app.caption,
            app.code,
            app.success,
            app.warning,
            app.error,
            app.info,
        ):
            values.extend(_texts(collection))
        for frame in app.dataframe:
            values.append(frame.value.to_string())
        for widget_collection in (app.text_input, app.number_input, app.selectbox):
            values.extend(_texts(widget_collection))
        return "\n".join(values)

    def _read_only_rows(self, app: AppTest) -> dict[str, str]:
        frames = [
            frame.value
            for frame in app.dataframe
            if set(frame.value.columns) >= {"Setting", "Value", "Mode"}
        ]
        self.assertEqual(len(frames), 1)
        frame = frames[0]
        self.assertEqual(set(frame["Mode"]), {"Read-only"})
        return dict(zip(frame["Setting"], frame["Value"]))

    def _db_overrides(self, *, name: str = "phase7-ui.db") -> dict[str, str]:
        settings = ui_settings(self.tmp, name=name)
        database = Database(settings.database_path)
        try:
            return SettingsRepository(database).get_all()
        finally:
            database.close()

    def test_read_only_settings_never_show_secrets_and_only_mutable_inputs_exist(self) -> None:
        app = self._new_app(self._script(include_token=True))
        self.assertEqual(_texts(app.error), [])
        self._all_secret_check(app)

        rows = self._read_only_rows(app)
        self.assertEqual(rows["GitHub token"], "Configured (value never displayed)")
        self.assertEqual(rows["Ollama host"], "http://localhost:11434")
        self.assertEqual(rows["Application environment"], "testing")
        self.assertEqual(rows["SQLite database path"], str(self.tmp / "phase7-ui.db"))
        self.assertNotIn("Token", " ".join(rows.keys() - {"GitHub token"}))

        input_keys = {widget.key for widget in app.text_input}
        input_keys |= {widget.key for widget in app.number_input}
        expected_keys = {f"settings_{spec.key}" for spec in MUTABLE_SETTING_SPECS}
        self.assertEqual(input_keys, expected_keys)
        for key in input_keys:
            lowered = key.lower()
            for forbidden in ("token", "secret", "password", "credential"):
                self.assertNotIn(forbidden, lowered)
        self.assertEqual(len(app.text_input), 1)
        self.assertEqual(app.text_input(key="settings_ollama_model").value, "test-model")
        self.assertEqual(app.number_input(key="settings_review_chunk_chars").value, 12000)
        captions = "\n".join(_texts(app.caption))
        self.assertIn("Active persisted non-secret overrides in SQLite: 0", captions)
        self.assertNotIn("Advanced", captions)

        # Without a token, only a safe not-configured note is displayed.
        other_tmp = tempfile.TemporaryDirectory()
        self.addCleanup(other_tmp.cleanup)
        self.tmp = Path(other_tmp.name)
        app2 = self._new_app(self._script(include_token=False))
        self.assertEqual(self._read_only_rows(app2)["GitHub token"], "Not configured")

    def _all_secret_check(self, app: AppTest) -> None:
        self.assertNotIn(UI_SECRET_TOKEN, self._all_values(app))
        self.assertNotIn("ghp_", self._all_values(app))

    def test_save_validate_apply_and_reset_mutable_settings(self) -> None:
        app = self._new_app(self._script(include_token=True))
        app.text_input(key="settings_ollama_model").set_value("saved-model").run()
        app.number_input(key="settings_review_chunk_chars").set_value(9000).run()
        app.number_input(key="settings_review_min_confidence").set_value(0.5).run()
        app.button(key="settings_save_button").click().run()
        self.assertEqual(len(app.exception), 0, [str(exc.value) for exc in app.exception])

        success = "\n".join(_texts(app.success))
        self.assertIn("Settings saved to SQLite and applied", success)
        self.assertIn("ollama_model", success)
        self.assertIn("review_chunk_chars", success)
        self.assertEqual(_texts(app.error), [])
        self._all_secret_check(app)

        stored = self._db_overrides()
        self.assertEqual(set(stored), {spec.key for spec in MUTABLE_SETTING_SPECS})
        self.assertEqual(stored["ollama_model"], "saved-model")
        self.assertEqual(stored["review_chunk_chars"], "9000")
        self.assertEqual(stored["review_min_confidence"], "0.5")
        joined = "\n".join(f"{key}={value}" for key, value in stored.items()).lower()
        self.assertNotIn("token", joined)
        self.assertNotIn("secret", joined)
        self.assertNotIn("password", joined)
        self.assertNotIn("credential", joined)
        self.assertNotIn(UI_SECRET_TOKEN, joined)

        # Persisted overrides are applied on the next page load, while read-only
        # secrets still come from the environment configuration.
        effective = load_effective_settings(ui_settings(self.tmp, include_token=True))
        self.assertEqual(effective.ollama_model, "saved-model")
        self.assertEqual(effective.review_chunk_chars, 9000)
        self.assertEqual(effective.review_min_confidence, 0.5)
        self.assertEqual(effective.github_token, UI_SECRET_TOKEN)
        self.assertEqual(effective.ollama_host, "http://localhost:11434")

        # The rerun reflects the applied persisted values and reports the count.
        self.assertEqual(app.text_input(key="settings_ollama_model").value, "saved-model")
        self.assertEqual(app.number_input(key="settings_review_chunk_chars").value, 9000)
        self.assertEqual(app.number_input(key="settings_review_min_confidence").value, 0.5)
        captions = "\n".join(_texts(app.caption))
        self.assertIn("Active persisted non-secret overrides in SQLite: 8", captions)

        # Reset removes the overrides and falls back to environment values.
        app.button(key="settings_reset_button").click().run()
        self.assertEqual(len(app.exception), 0, [str(exc.value) for exc in app.exception])
        self.assertEqual(self._db_overrides(), {})
        success = "\n".join(_texts(app.success))
        self.assertIn("Saved overrides were removed from SQLite", success)
        self.assertEqual(app.text_input(key="settings_ollama_model").value, "test-model")
        self.assertEqual(app.number_input(key="settings_review_chunk_chars").value, 12000)
        self.assertEqual(app.number_input(key="settings_review_min_confidence").value, 0.35)
        captions = "\n".join(_texts(app.caption))
        self.assertIn("Active persisted non-secret overrides in SQLite: 0", captions)
        fallback = load_effective_settings(ui_settings(self.tmp, include_token=True))
        self.assertEqual(fallback.ollama_model, "test-model")
        self.assertEqual(fallback.review_chunk_chars, 12000)

    def test_invalid_settings_are_rejected_and_never_saved(self) -> None:
        app = self._new_app(self._script())
        app.text_input(key="settings_ollama_model").set_value("   ").run()
        app.button(key="settings_save_button").click().run()
        self.assertEqual(len(app.exception), 0, [str(exc.value) for exc in app.exception])
        errors = "\n".join(_texts(app.error))
        self.assertIn("Settings were not saved:", errors)
        self.assertIn("Default Ollama model must not be empty.", errors)
        self.assertEqual(_texts(app.success), [])
        self.assertEqual(self._db_overrides(), {})

        # Cross-field validation: overlap cannot exceed the chunk size.
        app.text_input(key="settings_ollama_model").set_value("test-model").run()
        app.number_input(key="settings_review_chunk_chars").set_value(1000).run()
        app.number_input(key="settings_review_chunk_overlap_chars").set_value(5000).run()
        app.button(key="settings_save_button").click().run()
        self.assertEqual(len(app.exception), 0, [str(exc.value) for exc in app.exception])
        errors = "\n".join(_texts(app.error))
        self.assertIn("Settings were not saved:", errors)
        self.assertIn("Chunk overlap (characters) must not be larger", errors)
        self.assertEqual(_texts(app.success), [])
        self.assertEqual(self._db_overrides(), {})

    def test_database_unavailable_shows_warning_and_save_error_without_crashing(self) -> None:
        broken = self.tmp / "settings-db-is-a-directory"
        broken.mkdir()
        app = self._new_app(self._script(broken_db=broken))
        self.assertEqual(len(app.exception), 0, [str(exc.value) for exc in app.exception])
        warnings = "\n".join(_texts(app.warning))
        self.assertIn("Persisted settings could not be read from SQLite", warnings)
        rows = self._read_only_rows(app)
        self.assertEqual(rows["Ollama host"], "http://localhost:11434")

        app.button(key="settings_save_button").click().run()
        self.assertEqual(len(app.exception), 0, [str(exc.value) for exc in app.exception])
        errors = "\n".join(_texts(app.error))
        self.assertIn("Settings could not be saved to SQLite", errors)
        self.assertEqual(_texts(app.success), [])


if __name__ == "__main__":
    unittest.main()
