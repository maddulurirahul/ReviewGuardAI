"""Structured JSON generation on top of the local Ollama client.

``StructuredLLM`` asks the model for JSON, parses it defensively (models often
wrap JSON in markdown fences or add a sentence before it), validates it with
the Pydantic schema of the agent, and gives the model one chance to repair a
malformed answer. If the answer is still invalid it raises ``LLMResponseError``
so the pipeline can mark that agent as failed instead of pretending it worked.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from reviewguard.ollama_client import OllamaClient

logger = logging.getLogger(__name__)

DEFAULT_MAX_ATTEMPTS = 2
DEFAULT_TEMPERATURE = 0.1
DEFAULT_NUM_CTX = 8192
DEFAULT_NUM_PREDICT = 1600

ModelT = TypeVar("ModelT", bound=BaseModel)

_FENCE_START_RE = re.compile(r"^```(?:json|JSON)?\s*")
_FENCE_END_RE = re.compile(r"\s*```$")


class LLMError(Exception):
    """Base class for errors raised while generating structured output."""


class LLMResponseError(LLMError):
    """The model answered, but not with valid JSON for the expected schema."""

    def __init__(self, message: str, raw_response: str | None = None) -> None:
        super().__init__(message)
        self.raw_response = raw_response


class TextGenerationClient(Protocol):
    """Anything that can generate text like ``OllamaClient``."""

    def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        model: str | None = None,
        fmt: str | None = None,
        timeout: float | None = None,
        options: dict[str, Any] | None = None,
    ) -> str: ...


class StructuredGenerator(Protocol):
    """Interface every review agent uses to talk to a model."""

    def generate_structured(
        self,
        *,
        system: str,
        prompt: str,
        schema: type[ModelT],
        agent_name: str = "agent",
    ) -> ModelT: ...


def parse_json_object(text: str) -> dict[str, Any]:
    """Extract one JSON object from a model answer or raise ``ValueError``."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("the model returned an empty response")
    cleaned = text.strip()

    if cleaned.startswith("```"):
        cleaned = _FENCE_START_RE.sub("", cleaned)
        cleaned = _FENCE_END_RE.sub("", cleaned).strip()

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        if start == -1:
            raise ValueError("the response does not contain a JSON object") from None
        try:
            data, _ = json.JSONDecoder().raw_decode(cleaned[start:])
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON at position {exc.pos}: {exc.msg}") from None

    if not isinstance(data, dict):
        raise ValueError(f"expected a JSON object, got {type(data).__name__}")
    return data


def _summarise_validation_error(exc: Exception) -> str:
    """Short, readable description of a JSON or Pydantic validation failure."""
    if isinstance(exc, ValidationError):
        parts = []
        for error in exc.errors()[:5]:
            location = ".".join(str(part) for part in error.get("loc", ())) or "root"
            parts.append(f"{location}: {error.get('msg', 'invalid value')}")
        extra = len(exc.errors()) - len(parts)
        if extra > 0:
            parts.append(f"... and {extra} more")
        return "; ".join(parts)[:500]
    return str(exc)[:500]


def _build_repair_prompt(original_prompt: str, previous_response: str, error: str) -> str:
    """Ask the model once more, explaining exactly what was wrong with its answer."""
    snippet = previous_response.strip()
    if len(snippet) > 900:
        snippet = snippet[:900] + " ...[cut]"
    return (
        f"{original_prompt}\n\n"
        "---\n"
        "YOUR PREVIOUS REPLY WAS REJECTED BY THE VALIDATOR.\n"
        f"Reason: {error}\n"
        f"Previous reply (truncated):\n{snippet}\n\n"
        "Reply again with ONE valid JSON object that matches the required schema exactly. "
        "No markdown fences and no text outside the JSON object."
    )


class StructuredLLM:
    """Generate Pydantic-validated JSON with an Ollama client."""

    def __init__(
        self,
        client: TextGenerationClient,
        *,
        model: str | None = None,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        temperature: float = DEFAULT_TEMPERATURE,
        num_ctx: int = DEFAULT_NUM_CTX,
        num_predict: int = DEFAULT_NUM_PREDICT,
    ) -> None:
        self.client = client
        self.model = model
        self.max_attempts = max(1, int(max_attempts))
        self.options: dict[str, Any] = {
            "temperature": float(temperature),
            "num_ctx": int(num_ctx),
            "num_predict": int(num_predict),
        }

    def generate_structured(
        self,
        *,
        system: str,
        prompt: str,
        schema: type[ModelT],
        agent_name: str = "agent",
    ) -> ModelT:
        """Ask the model for a JSON object and validate it with ``schema``.

        ``OllamaClientError`` from the client (connection problems, timeouts,
        HTTP errors) propagate unchanged. Malformed JSON or schema errors are
        retried up to ``max_attempts`` times and then raise ``LLMResponseError``.
        """
        current_prompt = prompt
        last_error = "unknown error"
        last_raw: str | None = None

        for attempt in range(1, self.max_attempts + 1):
            raw = self.client.generate(
                prompt=current_prompt,
                system=system,
                model=self.model,
                fmt="json",
                options=self.options,
            )
            last_raw = raw
            try:
                data = parse_json_object(raw)
                return schema.model_validate(data)
            except (ValueError, ValidationError) as exc:
                last_error = _summarise_validation_error(exc)
                logger.warning(
                    "%s returned an invalid %s response on attempt %d/%d: %s",
                    agent_name,
                    schema.__name__,
                    attempt,
                    self.max_attempts,
                    last_error,
                )
                if attempt < self.max_attempts:
                    current_prompt = _build_repair_prompt(prompt, raw, last_error)

        raise LLMResponseError(
            f"{agent_name} did not return valid {schema.__name__} JSON after "
            f"{self.max_attempts} attempt(s): {last_error}",
            raw_response=last_raw,
        )
