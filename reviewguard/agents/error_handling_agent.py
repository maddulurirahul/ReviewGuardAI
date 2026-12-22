"""Error Handling Review Agent.

Finds missing exception handling, unhandled failure scenarios, unsafe
operations, resource cleanup problems and missing validation or recovery
logic. Every reported finding is checked against the real diff.
"""

from __future__ import annotations

from reviewguard.agents.base import LLMFindingAgent
from reviewguard.agents.prompts import error_handling_system_prompt
from reviewguard.agents.schemas import FindingCategory


class ErrorHandlingReviewAgent(LLMFindingAgent):
    """Reviews changed code for error handling and reliability problems."""

    name = "error-handling-review"
    display_name = "Error Handling Review Agent"
    description = "Finds missing exception handling, unhandled failures, unsafe operations and resource cleanup issues."
    category = FindingCategory.ERROR_HANDLING

    def system_prompt(self) -> str:
        return error_handling_system_prompt()
