"""Shared helpers for the Phase 3 agent tests (no live Ollama model needed)."""

from __future__ import annotations

from typing import Any

from reviewguard.analysis.diff_analyzer import analyze_diff
from reviewguard.agents.schemas import FindingDraft
from reviewguard.integrations.repository import CommitComparison, CommitInfo

BASE_COMMIT = CommitInfo(
    sha="a" * 40,
    title="Base commit",
    author="Test Author",
    date="2026-01-01T10:00:00+00:00",
    message="Base commit",
)
TARGET_COMMIT = CommitInfo(
    sha="b" * 40,
    title="Target commit",
    author="Test Author",
    date="2026-01-02T10:00:00+00:00",
    message="Target commit",
)

# A diff with four changed files: modified app.py, renamed utils.py -> helpers.py
# (with added lines), added new_module.py and deleted old_notes.txt.
MULTI_FILE_DIFF = """diff --git a/app.py b/app.py
index 1111111..2222222 100644
--- a/app.py
+++ b/app.py
@@ -1,5 +1,7 @@
 import os
 
 def run(user_input):
-    command = "echo " + user_input
-    os.system(command)
+    if not user_input:
+        raise ValueError("empty input")
+    command = "ls " + user_input
+    return os.system(command)
diff --git a/utils.py b/helpers.py
similarity index 80%
rename from utils.py
rename to helpers.py
--- a/utils.py
+++ b/helpers.py
@@ -1,4 +1,6 @@
 def add(a, b):
     return a + b
 
 
+def divide(a, b):
+    return a / b
diff --git a/new_module.py b/new_module.py
new file mode 100644
--- /dev/null
+++ b/new_module.py
@@ -0,0 +1,2 @@
+API_KEY = "secret"
+print(API_KEY)
diff --git a/old_notes.txt b/old_notes.txt
deleted file mode 100644
--- a/old_notes.txt
+++ /dev/null
@@ -1,2 +0,0 @@
-line one
-line two
"""


def make_comparison(diff_text: str = MULTI_FILE_DIFF, *, base: CommitInfo | None = None, target: CommitInfo | None = None) -> CommitComparison:
    """Build a CommitComparison from unified diff text."""
    return CommitComparison(
        base=base or BASE_COMMIT,
        target=target or TARGET_COMMIT,
        raw_diff=diff_text,
        analysis=analyze_diff(diff_text),
    )


def finding_dict(**overrides: Any) -> dict[str, Any]:
    """A valid FindingDraft dictionary with optional overrides."""
    data: dict[str, Any] = {
        "title": "Problem title",
        "description": "Clear description of the problem.",
        "file_path": "app.py",
        "side": "target",
        "line": 5,
        "category": "Security",
        "severity": "high",
        "confidence": 0.8,
        "certainty": "confirmed",
        "code_evidence": 'raise ValueError("empty input")',
        "recommended_fix": "Do the safe thing instead.",
    }
    data.update(overrides)
    return data


def findings_response(*findings: dict[str, Any], notes: str = "") -> dict[str, Any]:
    return {"findings": list(findings), "notes": notes}


def understanding_response(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "purpose": "Validate user input before running a shell command and add helper functions.",
        "file_summaries": [
            {"file_path": "app.py", "change_type": "modified", "summary": "Validates input and changes the command."},
            {"file_path": "helpers.py", "change_type": "renamed", "summary": "Adds divide()."},
            {"file_path": "new_module.py", "change_type": "added", "summary": "Adds a module with an API key."},
            {"file_path": "old_notes.txt", "change_type": "deleted", "summary": "Removes old notes."},
        ],
        "important_changes": ["Input validation added", "divide() helper added"],
        "risk_findings": [],
    }
    data.update(overrides)
    return data


def final_response(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "summary": "The change validates input and adds helpers.",
        "key_risks": ["Shell command still uses user input"],
        "recommendations": ["Avoid shell=True or os.system with user input"],
        "assessments": [],
    }
    data.update(overrides)
    return data


class ScriptedStructuredLLM:
    """A fake ``StructuredGenerator`` returning scripted answers in call order.

    Each scripted item can be a Pydantic model, a dict (validated with the
    requested schema), a callable receiving the call arguments, or an
    exception instance to raise.
    """

    def __init__(self, responses: list[Any]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def generate_structured(self, *, system: str, prompt: str, schema: type, agent_name: str = "agent"):
        self.calls.append(
            {"agent_name": agent_name, "system": system, "prompt": prompt, "schema": schema}
        )
        if not self.responses:
            raise AssertionError(f"No scripted response left for {agent_name} ({schema.__name__})")
        item = self.responses.pop(0)
        if callable(item) and not isinstance(item, type):
            item = item(system=system, prompt=prompt, schema=schema, agent_name=agent_name)
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, schema):
            return item
        if isinstance(item, dict):
            return schema.model_validate(item)
        raise TypeError(f"Unsupported scripted response for {agent_name}: {item!r}")


def draft(**overrides: Any) -> FindingDraft:
    return FindingDraft.model_validate(finding_dict(**overrides))
