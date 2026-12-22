"""Client for a local Ollama server.

The module talks to Ollama's local HTTP API with the ``requests`` library, so
it works with any Ollama installation. It covers:

* status checks - Is the server reachable? Which version runs? Which models
  are installed, and is the configured model one of them?
* text generation - send a prompt to a model (``POST /api/generate``) and
  return the answer as text. The Phase 3 review agents use this through
  ``reviewguard.agents.llm.StructuredLLM``, which turns the answer into
  validated Pydantic objects.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import requests

from reviewguard.config import Settings

logger = logging.getLogger(__name__)

VERSION_ENDPOINT = "/api/version"
TAGS_ENDPOINT = "/api/tags"
GENERATE_ENDPOINT = "/api/generate"


class OllamaClientError(Exception):
    """Base class for every error raised by this module."""


class OllamaConnectionError(OllamaClientError):
    """Ollama could not be reached (server down, wrong host, timeout, ...)."""


class OllamaResponseError(OllamaClientError):
    """Ollama answered, but the answer was not what we expected."""


@dataclass(frozen=True)
class ConnectionStatus:
    """Result of a connection check. Safe to display directly in the UI."""

    reachable: bool
    host: str
    configured_model: str
    model_available: bool
    server_version: str | None = None
    available_models: tuple[str, ...] = ()
    message: str = ""
    latency_ms: float | None = None


def model_is_available(configured_model: str, available_models: Iterable[str]) -> bool:
    """Return True when ``configured_model`` is installed on the server.

    Ollama tags models, for example ``llama3.2:1b``. The rules are:

    * A name with a tag (``llama3.2:1b``) must match exactly.
    * A name without a tag (``llama3.2``) matches ``llama3.2:latest`` and any
      other installed tag of the same model family (``llama3.2:1b``).
    """
    wanted = configured_model.strip().lower()
    if not wanted:
        return False

    installed = {name.strip().lower() for name in available_models if name and name.strip()}
    if ":" in wanted:
        return wanted in installed
    return any(name.split(":", 1)[0] == wanted for name in installed)


class OllamaClient:
    """A small client for the Ollama HTTP API (status checks and generation)."""

    def __init__(self, host: str, model: str, timeout: float = 10.0) -> None:
        self.host = host.rstrip("/")
        self.model = model
        self.timeout = timeout

    @classmethod
    def from_settings(cls, settings: Settings) -> "OllamaClient":
        """Build a client from the application settings."""
        return cls(host=settings.ollama_host, model=settings.ollama_model, timeout=settings.ollama_timeout)

    # -- internal helper ----------------------------------------------------
    def _get_json(self, path: str) -> dict:
        """Send a GET request and return the decoded JSON object."""
        url = f"{self.host}{path}"
        try:
            response = requests.get(url, timeout=self.timeout)
            response.raise_for_status()
        except requests.Timeout as exc:
            raise OllamaConnectionError(f"Request to {url} timed out after {self.timeout:g} seconds.") from exc
        except requests.ConnectionError as exc:
            raise OllamaConnectionError(f"Could not connect to {url}.") from exc
        except requests.RequestException as exc:
            raise OllamaConnectionError(f"Request to {url} failed: {exc}") from exc

        try:
            data = response.json()
        except ValueError as exc:
            raise OllamaResponseError(f"{url} did not return valid JSON.") from exc
        if not isinstance(data, dict):
            raise OllamaResponseError(f"{url} returned unexpected JSON ({type(data).__name__}).")
        return data

    # -- public API ---------------------------------------------------------
    def get_version(self) -> str | None:
        """Return the Ollama server version, or None if it is not reported."""
        data = self._get_json(VERSION_ENDPOINT)
        version = data.get("version")
        return str(version) if version is not None else None

    def list_models(self) -> list[str]:
        """Return the names of all locally installed Ollama models."""
        data = self._get_json(TAGS_ENDPOINT)
        raw_models = data.get("models", [])
        if not isinstance(raw_models, list):
            raise OllamaResponseError("Ollama returned an unexpected 'models' value.")
        return [
            entry["name"]
            for entry in raw_models
            if isinstance(entry, dict) and isinstance(entry.get("name"), str)
        ]

    @staticmethod
    def _error_detail(response: Any) -> str:
        """Extract Ollama's ``error`` message from a failed response (best effort)."""
        try:
            payload = response.json()
        except Exception:
            return ""
        if isinstance(payload, dict) and payload.get("error"):
            return str(payload["error"])[:400]
        return ""

    def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        model: str | None = None,
        fmt: str | None = None,
        timeout: float | None = None,
        options: dict[str, Any] | None = None,
    ) -> str:
        """Generate one complete (non-streaming) answer from the model.

        Args:
            prompt: The user prompt sent to the model.
            system: Optional system prompt that sets the model's role and rules.
            model: Optional model override. Defaults to the client's model.
            fmt: Ollama's ``format`` field, for example ``"json"``.
            timeout: Optional timeout in seconds. Defaults to the client timeout.
            options: Optional Ollama model options (temperature, num_ctx, ...).

        Raises:
            OllamaConnectionError: the server could not be reached or timed out.
            OllamaResponseError: the answer was an HTTP error, invalid JSON or
                did not contain a text ``response``.
        """
        chosen_model = (model or self.model).strip()
        if not chosen_model:
            raise OllamaResponseError("No Ollama model was configured.")
        if not isinstance(prompt, str) or not prompt.strip():
            raise OllamaResponseError("The prompt sent to Ollama must not be empty.")

        url = f"{self.host}{GENERATE_ENDPOINT}"
        request_timeout = self.timeout if timeout is None else timeout
        payload: dict[str, Any] = {
            "model": chosen_model,
            "prompt": prompt,
            "stream": False,
        }
        if system:
            payload["system"] = system
        if fmt:
            payload["format"] = fmt
        if options:
            payload["options"] = dict(options)

        started = time.perf_counter()
        try:
            response = requests.post(url, json=payload, timeout=request_timeout)
        except requests.Timeout as exc:
            raise OllamaConnectionError(
                f"Ollama did not respond within {request_timeout:g} seconds while generating "
                f"with model '{chosen_model}'."
            ) from exc
        except requests.ConnectionError as exc:
            raise OllamaConnectionError(f"Could not connect to {url}.") from exc
        except requests.RequestException as exc:
            raise OllamaConnectionError(f"Request to {url} failed: {exc}") from exc

        status = int(getattr(response, "status_code", 0) or 0)
        if status >= 400:
            detail = self._error_detail(response)
            message = f"Ollama returned HTTP {status} for model '{chosen_model}'."
            if detail:
                message += f" Details: {detail}"
            if status == 404 and "not found" in detail.lower():
                message += f" Run 'ollama pull {chosen_model}' in a terminal first."
            raise OllamaResponseError(message)

        try:
            data = response.json()
        except ValueError as exc:
            raise OllamaResponseError(f"{url} did not return valid JSON.") from exc
        if not isinstance(data, dict):
            raise OllamaResponseError(f"{url} returned unexpected JSON ({type(data).__name__}).")

        text = data.get("response")
        if not isinstance(text, str):
            detail = data.get("error")
            message = "Ollama's response did not contain a text 'response'."
            if detail:
                message += f" Details: {detail}"
            raise OllamaResponseError(message)

        elapsed = time.perf_counter() - started
        logger.info(
            "Ollama generated %d characters with model '%s' in %.1f s.",
            len(text),
            chosen_model,
            elapsed,
        )
        return text

    def check_connection(self) -> ConnectionStatus:
        """Check the server and the configured model.

        This method never raises: every failure is turned into a
        ``ConnectionStatus`` with ``reachable=False`` and a readable message,
        so the user interface can always show what went wrong.
        """
        started = time.perf_counter()
        try:
            version = self.get_version()
            models = self.list_models()
        except OllamaClientError as exc:
            latency_ms = (time.perf_counter() - started) * 1000
            logger.warning("Ollama connection check failed for %s: %s", self.host, exc)
            message = (
                f"Could not reach Ollama at {self.host}. Make sure Ollama is running "
                f"(start it with 'ollama serve') and that OLLAMA_HOST is correct. "
                f"Details: {exc}"
            )
            return ConnectionStatus(
                reachable=False,
                host=self.host,
                configured_model=self.model,
                model_available=False,
                message=message,
                latency_ms=latency_ms,
            )

        latency_ms = (time.perf_counter() - started) * 1000
        model_available = model_is_available(self.model, models)
        version_text = version or "unknown version"

        if model_available:
            message = f"Connected to Ollama {version_text}. Model '{self.model}' is installed and ready."
            logger.info(
                "Ollama connection OK (host=%s, version=%s, model=%s, %.0f ms).",
                self.host,
                version_text,
                self.model,
                latency_ms,
            )
        else:
            message = (
                f"Connected to Ollama {version_text}, but the model '{self.model}' is not installed. "
                f"Run 'ollama pull {self.model}' in a terminal, then check again."
            )
            logger.warning(
                "Ollama is reachable at %s but model '%s' is missing. Installed models: %s",
                self.host,
                self.model,
                ", ".join(models) or "none",
            )

        return ConnectionStatus(
            reachable=True,
            host=self.host,
            configured_model=self.model,
            model_available=model_available,
            server_version=version,
            available_models=tuple(models),
            message=message,
            latency_ms=latency_ms,
        )
