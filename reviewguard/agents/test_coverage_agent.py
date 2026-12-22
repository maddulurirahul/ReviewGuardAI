"""Test Coverage Review Agent.

Finds missing test cases, untested branches and missing edge-case tests for
the modified functionality. The agent receives the content of relevant test
files that were inspected before it runs. If that inspection was incomplete,
its findings are never marked as confirmed missing-test claims: they are
downgraded to potential suggestions.
"""

from __future__ import annotations

import logging

from reviewguard.agents.base import AgentRequest, LLMFindingAgent
from reviewguard.agents.prompts import test_coverage_system_prompt
from reviewguard.agents.schemas import Certainty, FindingCandidate, FindingCategory

logger = logging.getLogger(__name__)


class TestCoverageReviewAgent(LLMFindingAgent):
    """Reviews changed code for missing tests after inspecting existing test files."""

    name = "test-coverage-review"
    display_name = "Test Coverage Review Agent"
    description = "Identifies missing tests, untested branches and edge cases after inspecting existing test files."
    category = FindingCategory.MISSING_TESTS
    include_test_inspection = True

    def system_prompt(self) -> str:
        return test_coverage_system_prompt()

    def post_validate(self, candidate: FindingCandidate, request: AgentRequest) -> FindingCandidate | None:
        """Never present a missing-test claim as confirmed when tests were not fully inspected."""
        if not request.context.test_inspection.complete and candidate.certainty == Certainty.CONFIRMED:
            logger.info(
                "%s: downgraded finding '%s' from confirmed to potential because test inspection was incomplete.",
                self.name,
                candidate.title,
            )
            return candidate.model_copy(update={"certainty": Certainty.POTENTIAL})
        return candidate
