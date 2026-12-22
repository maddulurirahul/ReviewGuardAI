"""Security Review Agent.

Finds potential security vulnerabilities in the changed code (unsafe input
handling, injection risks, authentication/authorization problems, leaked
secrets, insecure defaults). Every reported finding is checked against the
real diff and carries the exact base/target line numbers and code evidence.
"""

from __future__ import annotations

from reviewguard.agents.base import LLMFindingAgent
from reviewguard.agents.prompts import security_system_prompt
from reviewguard.agents.schemas import FindingCategory


class SecurityReviewAgent(LLMFindingAgent):
    """Reviews changed code for security vulnerabilities and insecure practices."""

    name = "security-review"
    display_name = "Security Review Agent"
    description = "Identifies potential security vulnerabilities, unsafe input handling and insecure coding practices."
    category = FindingCategory.SECURITY

    def system_prompt(self) -> str:
        return security_system_prompt()
