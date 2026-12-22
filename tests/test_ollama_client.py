"""Tests for reviewguard.ollama_client (no real Ollama server needed)."""

from __future__ import annotations

import unittest
from unittest import mock

import requests

from reviewguard.config import Settings
from reviewguard.ollama_client import (
    OllamaClient,
    OllamaConnectionError,
    OllamaResponseError,
    model_is_available,
)

# Patch target for requests.get inside the module under test.
REQUESTS_GET = "reviewguard.ollama_client.requests.get"


class FakeResponse:
    """Just enough of a requests.Response for our client."""

    def __init__(self, payload, status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} Server Error")

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


def fake_get(version="0.40.0", models=("llama3.2:1b", "qwen2.5:1.5b"), **kwargs):
    """Build a fake requests.get that answers Ollama's version and tags endpoints."""

    def _get(url, timeout=None, **ignored):
        if url.endswith("/api/version"):
            return FakeResponse({"version": version})
        if url.endswith("/api/tags"):
            return FakeResponse({"models": [{"name": name, "size": 123} for name in models]})
        raise AssertionError(f"Unexpected URL requested: {url}")

    return _get


class ModelIsAvailableTests(unittest.TestCase):
    def test_exact_tag_matches(self) -> None:
        self.assertTrue(model_is_available("llama3.2:1b", ["llama3.2:1b", "gemma3:1b"]))

    def test_exact_tag_must_match(self) -> None:
        self.assertFalse(model_is_available("llama3.2:3b", ["llama3.2:1b"]))

    def test_name_without_tag_matches_any_installed_tag(self) -> None:
        self.assertTrue(model_is_available("llama3.2", ["llama3.2:1b"]))

    def test_name_without_tag_matches_latest(self) -> None:
        self.assertTrue(model_is_available("llama3.2", ["llama3.2:latest"]))

    def test_different_model_does_not_match(self) -> None:
        self.assertFalse(model_is_available("qwen2.5-coder:7b", ["llama3.2:1b", "gemma3:1b"]))

    def test_matching_is_case_insensitive(self) -> None:
        self.assertTrue(model_is_available("Llama3.2:1B", ["llama3.2:1b"]))

    def test_empty_values_do_not_match(self) -> None:
        self.assertFalse(model_is_available("", ["llama3.2:1b"]))
        self.assertFalse(model_is_available("llama3.2:1b", []))


class OllamaClientTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = OllamaClient(host="http://localhost:11434/", model="llama3.2:1b", timeout=3.0)

    def test_from_settings(self) -> None:
        settings = Settings(
            app_env="testing",
            log_level="INFO",
            log_dir=mock.MagicMock(),
            ollama_host="http://localhost:11434",
            ollama_model="gemma3:1b",
            ollama_timeout=5.0,
        )
        client = OllamaClient.from_settings(settings)

        self.assertEqual(client.host, "http://localhost:11434")
        self.assertEqual(client.model, "gemma3:1b")
        self.assertEqual(client.timeout, 5.0)

    def test_host_trailing_slash_is_removed(self) -> None:
        self.assertEqual(self.client.host, "http://localhost:11434")

    def test_get_version(self) -> None:
        with mock.patch(REQUESTS_GET, side_effect=fake_get(version="0.40.19")):
            self.assertEqual(self.client.get_version(), "0.40.19")

    def test_get_version_missing_field_returns_none(self) -> None:
        with mock.patch(REQUESTS_GET, return_value=FakeResponse({})):
            self.assertIsNone(self.client.get_version())

    def test_list_models(self) -> None:
        with mock.patch(REQUESTS_GET, side_effect=fake_get(models=("llama3.2:1b", "gemma3:1b"))):
            self.assertEqual(self.client.list_models(), ["llama3.2:1b", "gemma3:1b"])

    def test_connection_ok_and_model_ready(self) -> None:
        with mock.patch(REQUESTS_GET, side_effect=fake_get(version="0.40.19")):
            status = self.client.check_connection()

        self.assertTrue(status.reachable)
        self.assertTrue(status.model_available)
        self.assertEqual(status.server_version, "0.40.19")
        self.assertEqual(status.available_models, ("llama3.2:1b", "qwen2.5:1.5b"))
        self.assertIn("installed and ready", status.message)
        self.assertIsNotNone(status.latency_ms)

    def test_connection_ok_but_model_missing(self) -> None:
        with mock.patch(REQUESTS_GET, side_effect=fake_get(models=("gemma3:1b",))):
            status = self.client.check_connection()

        self.assertTrue(status.reachable)
        self.assertFalse(status.model_available)
        self.assertIn("ollama pull llama3.2:1b", status.message)

    def test_server_unreachable(self) -> None:
        with mock.patch(REQUESTS_GET, side_effect=requests.ConnectionError("connection refused")):
            with self.assertLogs("reviewguard.ollama_client", level="WARNING"):
                status = self.client.check_connection()

        self.assertFalse(status.reachable)
        self.assertFalse(status.model_available)
        self.assertIn("Could not reach Ollama", status.message)
        self.assertEqual(status.available_models, ())

    def test_timeout_is_reported_as_unreachable(self) -> None:
        with mock.patch(REQUESTS_GET, side_effect=requests.Timeout("too slow")):
            with self.assertLogs("reviewguard.ollama_client", level="WARNING"):
                status = self.client.check_connection()

        self.assertFalse(status.reachable)
        self.assertIn("timed out", status.message)

    def test_http_error_is_reported_as_unreachable(self) -> None:
        with mock.patch(REQUESTS_GET, return_value=FakeResponse({}, status_code=500)):
            with self.assertLogs("reviewguard.ollama_client", level="WARNING"):
                status = self.client.check_connection()

        self.assertFalse(status.reachable)
        self.assertIn("500", status.message)

    def test_invalid_json_is_reported_as_unreachable(self) -> None:
        with mock.patch(REQUESTS_GET, return_value=FakeResponse(ValueError("not json"))):
            with self.assertLogs("reviewguard.ollama_client", level="WARNING"):
                status = self.client.check_connection()

        self.assertFalse(status.reachable)
        self.assertIn("valid JSON", status.message)

    def test_unexpected_models_value_raises_response_error(self) -> None:
        with mock.patch(REQUESTS_GET, return_value=FakeResponse({"models": "oops"})):
            with self.assertRaises(OllamaResponseError):
                self.client.list_models()

    def test_list_models_ignores_malformed_entries(self) -> None:
        payload = {"models": [{"name": "llama3.2:1b"}, {"size": 1}, "junk"]}
        with mock.patch(REQUESTS_GET, return_value=FakeResponse(payload)):
            self.assertEqual(self.client.list_models(), ["llama3.2:1b"])

    def test_connection_error_type_for_request_failures(self) -> None:
        with mock.patch(REQUESTS_GET, side_effect=requests.ConnectionError("nope")):
            with self.assertRaises(OllamaConnectionError):
                self.client.get_version()


REQUESTS_POST = "reviewguard.ollama_client.requests.post"


class OllamaGenerateTests(unittest.TestCase):
    """POST /api/generate: request payload and error handling."""

    def setUp(self) -> None:
        self.client = OllamaClient(host="http://localhost:11434/", model="llama3.2:1b", timeout=3.0)

    def test_generate_returns_text_and_sends_expected_payload(self) -> None:
        response = FakeResponse({"response": '{"findings": []}', "done": True})
        with mock.patch(REQUESTS_POST, return_value=response) as post:
            with self.assertLogs("reviewguard.ollama_client", level="INFO"):
                text = self.client.generate(
                    "Review this diff",
                    system="You are a reviewer",
                    fmt="json",
                    options={"temperature": 0.1, "num_ctx": 8192},
                )

        self.assertEqual(text, '{"findings": []}')
        post.assert_called_once()
        args, kwargs = post.call_args
        self.assertEqual(args[0], "http://localhost:11434/api/generate")
        self.assertEqual(kwargs["timeout"], 3.0)
        self.assertEqual(
            kwargs["json"],
            {
                "model": "llama3.2:1b",
                "prompt": "Review this diff",
                "stream": False,
                "system": "You are a reviewer",
                "format": "json",
                "options": {"temperature": 0.1, "num_ctx": 8192},
            },
        )

    def test_generate_optional_fields_and_overrides(self) -> None:
        response = FakeResponse({"response": "plain answer"})
        with mock.patch(REQUESTS_POST, return_value=response) as post:
            text = self.client.generate("hello", model="gemma3:1b", timeout=42.0)

        self.assertEqual(text, "plain answer")
        kwargs = post.call_args.kwargs
        self.assertEqual(kwargs["timeout"], 42.0)
        self.assertEqual(kwargs["json"], {"model": "gemma3:1b", "prompt": "hello", "stream": False})

    def test_generate_logs_duration_without_prompt_text(self) -> None:
        secret_prompt = "prompt with secret-token-123"
        with mock.patch(REQUESTS_POST, return_value=FakeResponse({"response": "ok"})):
            with self.assertLogs("reviewguard.ollama_client", level="INFO") as logs:
                self.client.generate(secret_prompt)
        joined = "\n".join(logs.output)
        self.assertIn("Ollama generated 2 characters", joined)
        self.assertNotIn("secret-token-123", joined)

    def test_generate_rejects_empty_prompt_and_model(self) -> None:
        with self.assertRaises(OllamaResponseError):
            self.client.generate("   ")
        empty_model = OllamaClient(host="http://localhost:11434", model="  ")
        with self.assertRaises(OllamaResponseError):
            empty_model.generate("hello")

    def test_generate_timeout_raises_connection_error(self) -> None:
        with mock.patch(REQUESTS_POST, side_effect=requests.Timeout("too slow")):
            with self.assertRaises(OllamaConnectionError) as ctx:
                self.client.generate("hello", model="qwen2.5:1.5b", timeout=7.0)
        message = str(ctx.exception)
        self.assertIn("within 7 seconds", message)
        self.assertIn("qwen2.5:1.5b", message)

    def test_generate_connection_error(self) -> None:
        with mock.patch(REQUESTS_POST, side_effect=requests.ConnectionError("refused")):
            with self.assertRaises(OllamaConnectionError) as ctx:
                self.client.generate("hello")
        self.assertIn("Could not connect", str(ctx.exception))

    def test_generate_other_request_error(self) -> None:
        with mock.patch(REQUESTS_POST, side_effect=requests.exceptions.TooManyRedirects("loop")):
            with self.assertRaises(OllamaConnectionError):
                self.client.generate("hello")

    def test_generate_http_error_includes_ollama_detail(self) -> None:
        response = FakeResponse({"error": "model 'missing:1b' not found, try pulling it first"}, status_code=404)
        with mock.patch(REQUESTS_POST, return_value=response):
            with self.assertRaises(OllamaResponseError) as ctx:
                self.client.generate("hello", model="missing:1b")
        message = str(ctx.exception)
        self.assertIn("HTTP 404", message)
        self.assertIn("not found", message)
        self.assertIn("ollama pull missing:1b", message)

    def test_generate_http_error_without_json_body(self) -> None:
        response = FakeResponse(ValueError("no json"), status_code=500)
        with mock.patch(REQUESTS_POST, return_value=response):
            with self.assertRaises(OllamaResponseError) as ctx:
                self.client.generate("hello")
        self.assertIn("HTTP 500", str(ctx.exception))
        self.assertNotIn("Details", str(ctx.exception))

    def test_generate_invalid_json_response(self) -> None:
        with mock.patch(REQUESTS_POST, return_value=FakeResponse(ValueError("not json"))):
            with self.assertRaises(OllamaResponseError) as ctx:
                self.client.generate("hello")
        self.assertIn("valid JSON", str(ctx.exception))

    def test_generate_unexpected_json_shape(self) -> None:
        with mock.patch(REQUESTS_POST, return_value=FakeResponse(["not", "a", "dict"])):
            with self.assertRaises(OllamaResponseError):
                self.client.generate("hello")
        with mock.patch(REQUESTS_POST, return_value=FakeResponse({"done": True})):
            with self.assertRaises(OllamaResponseError) as ctx:
                self.client.generate("hello")
        self.assertIn("text 'response'", str(ctx.exception))
        with mock.patch(REQUESTS_POST, return_value=FakeResponse({"error": "model crashed"})):
            with self.assertRaises(OllamaResponseError) as ctx:
                self.client.generate("hello")
        self.assertIn("model crashed", str(ctx.exception))

    def test_generate_accepts_empty_response_text(self) -> None:
        # An empty string is valid text; the structured layer will report invalid JSON.
        with mock.patch(REQUESTS_POST, return_value=FakeResponse({"response": ""})):
            self.assertEqual(self.client.generate("hello"), "")


if __name__ == "__main__":
    unittest.main()
