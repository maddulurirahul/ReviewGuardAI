"""Tests for reviewguard.agents.llm: JSON parsing, validation and repair retries."""

from __future__ import annotations

import json
import unittest

from pydantic import ValidationError

from reviewguard.agents.llm import (
    LLMResponseError,
    StructuredLLM,
    parse_json_object,
)
from reviewguard.agents.schemas import FindingsDraft
from reviewguard.ollama_client import (
    OllamaConnectionError,
    OllamaResponseError,
)


class FakeTextClient:
    """Fake generation client returning scripted answers and recording calls."""

    def __init__(self, *answers) -> None:
        self.answers = list(answers)
        self.calls: list[dict] = []

    def generate(self, prompt, *, system=None, model=None, fmt=None, timeout=None, options=None):
        self.calls.append(
            {"prompt": prompt, "system": system, "model": model, "fmt": fmt, "options": options}
        )
        item = self.answers[min(len(self.calls) - 1, len(self.answers) - 1)]
        if isinstance(item, BaseException):
            raise item
        return item


VALID_PAYLOAD = {
    "findings": [
        {
            "title": "Bad command",
            "description": "User input reaches os.system.",
            "file_path": "app.py",
            "side": "target",
            "line": 7,
            "category": "Security",
            "severity": "high",
            "confidence": 0.9,
            "certainty": "confirmed",
            "code_evidence": "return os.system(command)",
            "recommended_fix": "Use subprocess without a shell.",
        }
    ],
    "notes": "Checked app.py",
}


class ParseJsonObjectTests(unittest.TestCase):
    def test_plain_json_object(self) -> None:
        self.assertEqual(parse_json_object('{"a": 1}'), {"a": 1})

    def test_json_wrapped_in_markdown_fences(self) -> None:
        self.assertEqual(parse_json_object('```json\n{"a": 1}\n```'), {"a": 1})
        self.assertEqual(parse_json_object('```\n{"a": 1}\n```'), {"a": 1})

    def test_json_with_text_around_it(self) -> None:
        self.assertEqual(parse_json_object('Here is the answer:\n{"a": [1, 2]}\nHope this helps!'), {"a": [1, 2]})

    def test_empty_or_missing_object_is_rejected(self) -> None:
        for text in ("", "   ", "no json here", "[1, 2, 3]", '"text"'):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    parse_json_object(text)

    def test_broken_json_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_json_object('{"findings": [')


class StructuredLLMTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = FakeTextClient(json.dumps(VALID_PAYLOAD))
        self.llm = StructuredLLM(self.client, model="llama3.2:1b")

    def test_valid_response_is_parsed_and_validated(self) -> None:
        draft = self.llm.generate_structured(
            system="system text", prompt="prompt text", schema=FindingsDraft, agent_name="security-review"
        )
        self.assertIsInstance(draft, FindingsDraft)
        self.assertEqual(len(draft.findings), 1)
        self.assertEqual(draft.findings[0].file_path, "app.py")
        self.assertEqual(len(self.client.calls), 1)
        call = self.client.calls[0]
        self.assertEqual(call["system"], "system text")
        self.assertEqual(call["prompt"], "prompt text")
        self.assertEqual(call["model"], "llama3.2:1b")
        self.assertEqual(call["fmt"], "json")
        self.assertEqual(call["options"]["temperature"], 0.1)
        self.assertGreater(call["options"]["num_ctx"], 0)

    def test_markdown_fenced_json_is_accepted(self) -> None:
        client = FakeTextClient("```json\n" + json.dumps(VALID_PAYLOAD) + "\n```")
        llm = StructuredLLM(client)
        draft = llm.generate_structured(system="s", prompt="p", schema=FindingsDraft)
        self.assertEqual(len(draft.findings), 1)

    def test_invalid_json_is_repaired_on_second_attempt(self) -> None:
        client = FakeTextClient("this is not json", json.dumps(VALID_PAYLOAD))
        llm = StructuredLLM(client, max_attempts=2)
        with self.assertLogs("reviewguard.agents.llm", level="WARNING") as logs:
            draft = llm.generate_structured(system="s", prompt="original prompt", schema=FindingsDraft, agent_name="security-review")

        self.assertEqual(len(draft.findings), 1)
        self.assertEqual(len(client.calls), 2)
        self.assertEqual(client.calls[0]["prompt"], "original prompt")
        self.assertIn("YOUR PREVIOUS REPLY WAS REJECTED", client.calls[1]["prompt"])
        self.assertIn("original prompt", client.calls[1]["prompt"])
        self.assertTrue(any("security-review" in line for line in logs.output))

    def test_schema_error_is_repaired_on_second_attempt(self) -> None:
        bad_payload = {"findings": [{"title": "No line", "description": "d", "file_path": "app.py", "code_evidence": "x", "recommended_fix": "y"}]}
        client = FakeTextClient(json.dumps(bad_payload), json.dumps(VALID_PAYLOAD))
        llm = StructuredLLM(client, max_attempts=2)
        with self.assertLogs("reviewguard.agents.llm", level="WARNING"):
            draft = llm.generate_structured(system="s", prompt="p", schema=FindingsDraft)
        self.assertEqual(len(draft.findings), 1)
        self.assertEqual(len(client.calls), 2)
        self.assertIn("findings.0.line", client.calls[1]["prompt"])

    def test_persistently_invalid_response_raises_llm_response_error(self) -> None:
        client = FakeTextClient("not json", "still not json", "third")
        llm = StructuredLLM(client, max_attempts=2)
        with self.assertLogs("reviewguard.agents.llm", level="WARNING"):
            with self.assertRaises(LLMResponseError) as ctx:
                llm.generate_structured(system="s", prompt="p", schema=FindingsDraft, agent_name="security-review")
        self.assertIn("security-review", str(ctx.exception))
        self.assertIn("FindingsDraft", str(ctx.exception))
        self.assertEqual(ctx.exception.raw_response, "still not json")
        self.assertEqual(len(client.calls), 2)

    def test_single_attempt_does_not_retry(self) -> None:
        client = FakeTextClient("bad")
        llm = StructuredLLM(client, max_attempts=1)
        with self.assertLogs("reviewguard.agents.llm", level="WARNING"):
            with self.assertRaises(LLMResponseError):
                llm.generate_structured(system="s", prompt="p", schema=FindingsDraft)
        self.assertEqual(len(client.calls), 1)

    def test_ollama_errors_propagate_without_retry(self) -> None:
        for error in (OllamaConnectionError("server down"), OllamaResponseError("HTTP 404")):
            with self.subTest(error=type(error).__name__):
                client = FakeTextClient(error, json.dumps(VALID_PAYLOAD))
                llm = StructuredLLM(client, max_attempts=2)
                with self.assertRaises(type(error)):
                    llm.generate_structured(system="s", prompt="p", schema=FindingsDraft)
                self.assertEqual(len(client.calls), 1)

    def test_custom_options_are_passed_to_client(self) -> None:
        client = FakeTextClient(json.dumps(VALID_PAYLOAD))
        llm = StructuredLLM(client, model="qwen2.5:1.5b", temperature=0.2, num_ctx=4096, num_predict=512)
        llm.generate_structured(system="s", prompt="p", schema=FindingsDraft)
        call = client.calls[0]
        self.assertEqual(call["model"], "qwen2.5:1.5b")
        self.assertEqual(call["options"], {"temperature": 0.2, "num_ctx": 4096, "num_predict": 512})

    def test_empty_findings_object_is_valid(self) -> None:
        # A model that reports "no findings" with {} is accepted: every field of
        # FindingsDraft has a safe default (empty list / empty notes).
        client = FakeTextClient("{}")
        llm = StructuredLLM(client, max_attempts=1)
        draft = llm.generate_structured(system="s", prompt="p", schema=FindingsDraft)
        self.assertEqual(draft.findings, [])
        self.assertEqual(draft.notes, "")

    def test_empty_json_object_fails_for_schema_with_required_fields(self) -> None:
        from reviewguard.agents.schemas import ChangeUnderstandingDraft

        client = FakeTextClient("{}", "{}")
        llm = StructuredLLM(client, max_attempts=2)
        with self.assertLogs("reviewguard.agents.llm", level="WARNING"):
            with self.assertRaises(LLMResponseError):
                llm.generate_structured(system="s", prompt="p", schema=ChangeUnderstandingDraft)
        self.assertEqual(len(client.calls), 2)


if __name__ == "__main__":
    unittest.main()
