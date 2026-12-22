"""Tests for reviewguard.config."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from reviewguard.config import (
    DEFAULT_OLLAMA_HOST,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_REVIEW_TIMEOUT,
    DEFAULT_OLLAMA_TIMEOUT,
    DEFAULT_REVIEW_CHUNK_CHARS,
    DEFAULT_REVIEW_CHUNK_MAX_RETRIES,
    DEFAULT_REVIEW_CHUNK_OVERLAP_CHARS,
    DEFAULT_REVIEW_MAX_CHUNKS,
    DEFAULT_REVIEW_MAX_FINDINGS,
    DEFAULT_REVIEW_MIN_CONFIDENCE,
    PROJECT_ROOT,
    load_settings,
)


class LoadSettingsTests(unittest.TestCase):
    """load_settings() reads environment variables, a .env file and falls back to defaults."""

    def test_defaults_when_nothing_is_set(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            settings = load_settings(env_file=None)

        self.assertEqual(settings.ollama_host, DEFAULT_OLLAMA_HOST)
        self.assertEqual(settings.ollama_model, DEFAULT_OLLAMA_MODEL)
        self.assertEqual(settings.ollama_timeout, DEFAULT_OLLAMA_TIMEOUT)
        self.assertEqual(settings.log_level, "INFO")
        self.assertEqual(settings.app_env, "development")
        self.assertEqual(settings.log_dir, PROJECT_ROOT / "logs")
        self.assertEqual(settings.log_file, PROJECT_ROOT / "logs" / "reviewguard.log")
        # GitHub works without a token for public repositories.
        self.assertEqual(settings.github_token, "")
        # Phase 3: one agent call may wait much longer than the quick status check.
        self.assertEqual(settings.ollama_review_timeout, DEFAULT_OLLAMA_REVIEW_TIMEOUT)
        self.assertGreater(DEFAULT_OLLAMA_REVIEW_TIMEOUT, DEFAULT_OLLAMA_TIMEOUT)
        # Phase 4: chunking and recovery defaults.
        self.assertEqual(settings.review_chunk_chars, DEFAULT_REVIEW_CHUNK_CHARS)
        self.assertEqual(settings.review_chunk_overlap_chars, DEFAULT_REVIEW_CHUNK_OVERLAP_CHARS)
        self.assertEqual(settings.review_chunk_max_retries, DEFAULT_REVIEW_CHUNK_MAX_RETRIES)
        self.assertEqual(settings.review_max_chunks, DEFAULT_REVIEW_MAX_CHUNKS)
        # Phase 5: deterministic quality defaults.
        self.assertEqual(settings.review_min_confidence, DEFAULT_REVIEW_MIN_CONFIDENCE)
        self.assertEqual(settings.review_max_findings, DEFAULT_REVIEW_MAX_FINDINGS)

    def test_github_token_is_optional_and_stripped(self) -> None:
        with mock.patch.dict(os.environ, {"GITHUB_TOKEN": "  ghp_example  "}, clear=True):
            settings = load_settings(env_file=None)
        self.assertEqual(settings.github_token, "ghp_example")

        with mock.patch.dict(os.environ, {"GITHUB_TOKEN": "   "}, clear=True):
            settings = load_settings(env_file=None)
        self.assertEqual(settings.github_token, "")

    def test_values_from_environment(self) -> None:
        env = {
            "APP_ENV": "testing",
            "LOG_LEVEL": "debug",
            "LOG_DIR": "custom-logs",
            "OLLAMA_HOST": "127.0.0.1:11434/",
            "OLLAMA_MODEL": "qwen2.5:1.5b",
            "OLLAMA_TIMEOUT_SECONDS": "2.5",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            settings = load_settings(env_file=None)

        self.assertEqual(settings.app_env, "testing")
        self.assertEqual(settings.log_level, "DEBUG")  # upper-cased
        self.assertEqual(settings.log_dir, PROJECT_ROOT / "custom-logs")  # relative -> project root
        self.assertEqual(settings.ollama_host, "http://127.0.0.1:11434")  # scheme added, slash removed
        self.assertEqual(settings.ollama_model, "qwen2.5:1.5b")
        self.assertEqual(settings.ollama_timeout, 2.5)

    def test_https_host_is_kept(self) -> None:
        with mock.patch.dict(os.environ, {"OLLAMA_HOST": "https://ollama.example.com/"}, clear=True):
            settings = load_settings(env_file=None)

        self.assertEqual(settings.ollama_host, "https://ollama.example.com")

    def test_absolute_log_dir_is_kept(self) -> None:
        absolute_dir = str(Path(tempfile.gettempdir()) / "reviewguard-logs")
        with mock.patch.dict(os.environ, {"LOG_DIR": absolute_dir}, clear=True):
            settings = load_settings(env_file=None)

        self.assertEqual(settings.log_dir, Path(absolute_dir))

    def test_invalid_values_fall_back_to_defaults(self) -> None:
        env = {"LOG_LEVEL": "chatty", "OLLAMA_TIMEOUT_SECONDS": "not-a-number"}
        with mock.patch.dict(os.environ, env, clear=True):
            with self.assertLogs("reviewguard.config", level="WARNING"):
                settings = load_settings(env_file=None)

        self.assertEqual(settings.log_level, "INFO")
        self.assertEqual(settings.ollama_timeout, DEFAULT_OLLAMA_TIMEOUT)

    def test_non_positive_timeout_falls_back_to_default(self) -> None:
        with mock.patch.dict(os.environ, {"OLLAMA_TIMEOUT_SECONDS": "-3"}, clear=True):
            with self.assertLogs("reviewguard.config", level="WARNING"):
                settings = load_settings(env_file=None)

        self.assertEqual(settings.ollama_timeout, DEFAULT_OLLAMA_TIMEOUT)

    def test_values_are_read_from_dotenv_file(self) -> None:
        env_content = (
            "OLLAMA_HOST=http://192.168.1.50:11434\n"
            "OLLAMA_MODEL=gemma3:1b\n"
            "OLLAMA_TIMEOUT_SECONDS=4\n"
            "LOG_LEVEL=WARNING\n"
            "APP_ENV=local\n"
            "GITHUB_TOKEN=token-from-file\n"
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            env_file = Path(tmp_dir) / ".env"
            env_file.write_text(env_content, encoding="utf-8")

            with mock.patch.dict(os.environ, {}, clear=True):
                settings = load_settings(env_file=env_file)

        self.assertEqual(settings.ollama_host, "http://192.168.1.50:11434")
        self.assertEqual(settings.ollama_model, "gemma3:1b")
        self.assertEqual(settings.ollama_timeout, 4.0)
        self.assertEqual(settings.log_level, "WARNING")
        self.assertEqual(settings.app_env, "local")
        self.assertEqual(settings.github_token, "token-from-file")

    def test_real_environment_variables_win_over_dotenv_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            env_file = Path(tmp_dir) / ".env"
            env_file.write_text("OLLAMA_MODEL=from-file\n", encoding="utf-8")

            with mock.patch.dict(os.environ, {"OLLAMA_MODEL": "from-environment"}, clear=True):
                settings = load_settings(env_file=env_file)

        self.assertEqual(settings.ollama_model, "from-environment")

    def test_missing_dotenv_file_is_ignored(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            settings = load_settings(env_file=Path("does-not-exist") / ".env")

        self.assertEqual(settings.ollama_model, DEFAULT_OLLAMA_MODEL)

    def test_review_timeout_from_environment_and_dotenv(self) -> None:
        with mock.patch.dict(os.environ, {"OLLAMA_REVIEW_TIMEOUT_SECONDS": " 240 "}, clear=True):
            settings = load_settings(env_file=None)
        self.assertEqual(settings.ollama_review_timeout, 240.0)

        with tempfile.TemporaryDirectory() as tmp_dir:
            env_file = Path(tmp_dir) / ".env"
            env_file.write_text("OLLAMA_REVIEW_TIMEOUT_SECONDS=95.5\n", encoding="utf-8")
            with mock.patch.dict(os.environ, {}, clear=True):
                settings = load_settings(env_file=env_file)
        self.assertEqual(settings.ollama_review_timeout, 95.5)

    def test_invalid_review_timeout_falls_back_to_default(self) -> None:
        for raw in ("not-a-number", "0", "-15", "inf", "nan"):
            with self.subTest(raw=raw):
                with mock.patch.dict(os.environ, {"OLLAMA_REVIEW_TIMEOUT_SECONDS": raw}, clear=True):
                    with self.assertLogs("reviewguard.config", level="WARNING"):
                        settings = load_settings(env_file=None)
                self.assertEqual(settings.ollama_review_timeout, DEFAULT_OLLAMA_REVIEW_TIMEOUT)


    def test_chunking_settings_from_environment(self) -> None:
        env = {
            "REVIEW_CHUNK_MAX_CHARS": "8000",
            "REVIEW_CHUNK_OVERLAP_CHARS": "250",
            "REVIEW_CHUNK_MAX_RETRIES": "2",
            "REVIEW_MAX_CHUNKS": "12",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            settings = load_settings(env_file=None)

        self.assertEqual(settings.review_chunk_chars, 8000)
        self.assertEqual(settings.review_chunk_overlap_chars, 250)
        self.assertEqual(settings.review_chunk_max_retries, 2)
        self.assertEqual(settings.review_max_chunks, 12)

    def test_invalid_chunking_settings_fall_back_to_defaults(self) -> None:
        env = {
            "REVIEW_CHUNK_MAX_CHARS": "0",
            "REVIEW_CHUNK_OVERLAP_CHARS": "-5",
            "REVIEW_CHUNK_MAX_RETRIES": "many",
            "REVIEW_MAX_CHUNKS": "none",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            with self.assertLogs("reviewguard.config", level="WARNING") as logs:
                settings = load_settings(env_file=None)

        self.assertEqual(settings.review_chunk_chars, DEFAULT_REVIEW_CHUNK_CHARS)
        self.assertEqual(settings.review_chunk_overlap_chars, DEFAULT_REVIEW_CHUNK_OVERLAP_CHARS)
        self.assertEqual(settings.review_chunk_max_retries, DEFAULT_REVIEW_CHUNK_MAX_RETRIES)
        self.assertEqual(settings.review_max_chunks, DEFAULT_REVIEW_MAX_CHUNKS)
        self.assertEqual(len(logs.records), 4)

    def test_zero_overlap_and_zero_retries_are_allowed(self) -> None:
        env = {"REVIEW_CHUNK_OVERLAP_CHARS": "0", "REVIEW_CHUNK_MAX_RETRIES": "0"}
        with mock.patch.dict(os.environ, env, clear=True):
            settings = load_settings(env_file=None)

        self.assertEqual(settings.review_chunk_overlap_chars, 0)
        self.assertEqual(settings.review_chunk_max_retries, 0)

    def test_quality_settings_from_environment(self) -> None:
        env = {"REVIEW_MIN_CONFIDENCE": "0.6", "REVIEW_MAX_FINDINGS": "12"}
        with mock.patch.dict(os.environ, env, clear=True):
            settings = load_settings(env_file=None)

        self.assertEqual(settings.review_min_confidence, 0.6)
        self.assertEqual(settings.review_max_findings, 12)

    def test_quality_confidence_boundaries_are_allowed(self) -> None:
        for raw, expected in (("0", 0.0), ("1", 1.0)):
            with self.subTest(raw=raw):
                with mock.patch.dict(os.environ, {"REVIEW_MIN_CONFIDENCE": raw}, clear=True):
                    settings = load_settings(env_file=None)
                self.assertEqual(settings.review_min_confidence, expected)

    def test_invalid_quality_confidence_falls_back_to_default(self) -> None:
        for raw in ("-0.1", "1.01", "nan", "inf", "not-a-number"):
            with self.subTest(raw=raw):
                with mock.patch.dict(os.environ, {"REVIEW_MIN_CONFIDENCE": raw}, clear=True):
                    with self.assertLogs("reviewguard.config", level="WARNING"):
                        settings = load_settings(env_file=None)
                self.assertEqual(settings.review_min_confidence, DEFAULT_REVIEW_MIN_CONFIDENCE)

    def test_invalid_max_findings_falls_back_to_default(self) -> None:
        for raw in ("0", "-3", "many"):
            with self.subTest(raw=raw):
                with mock.patch.dict(os.environ, {"REVIEW_MAX_FINDINGS": raw}, clear=True):
                    with self.assertLogs("reviewguard.config", level="WARNING"):
                        settings = load_settings(env_file=None)
                self.assertEqual(settings.review_max_findings, DEFAULT_REVIEW_MAX_FINDINGS)


if __name__ == "__main__":
    unittest.main()
