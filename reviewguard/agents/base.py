"""Shared interfaces for the Phase 3 review agents.

Every agent is a small object with a name, a human-readable description and a
single ``run(request)`` method. Agents never call each other directly; the
LangGraph pipeline in ``reviewguard.agents.graph`` passes each agent an
``AgentRequest`` built from the results of the previous agents.

``LLMFindingAgent`` implements the common workflow of the Security, Error
Handling and Test Coverage agents: build a structured prompt, ask the local
model for JSON, validate the response with Pydantic, and verify every finding
against the real diff before returning it.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from reviewguard.agents.context import ReviewContext
from reviewguard.agents.llm import StructuredGenerator
from reviewguard.agents.prompts import build_finding_prompt
from reviewguard.agents.schemas import (
    ChangeUnderstanding,
    FinalReviewDraft,
    FindingCandidate,
    FindingCategory,
    FindingsDraft,
    RejectedFinding,
    ReviewFinding,
)
from reviewguard.agents.validation import FindingValidationError, validate_finding

logger = logging.getLogger(__name__)

__all__ = [
    "AgentFindings",
    "AgentRequest",
    "BaseReviewAgent",
    "LLMFindingAgent",
    "ReviewFinding",
]


@dataclass(frozen=True)
class AgentFindings:
    """Validated findings plus notes from a reviewing agent."""

    findings: tuple[FindingCandidate, ...] = ()
    notes: str = ""
    rejected: int = 0
    rejections: tuple[RejectedFinding, ...] = ()


@dataclass(frozen=True)
class AgentRequest:
    """Everything an agent may use for one step of the pipeline."""

    context: ReviewContext
    understanding: ChangeUnderstanding | None = None
    findings: tuple[ReviewFinding, ...] = ()
    failed_agents: tuple[str, ...] = ()
    skipped_agents: tuple[str, ...] = ()
    rejected_findings: int = 0
    duplicates_removed: int = 0
    extra: dict = field(default_factory=dict)


AgentResult = ChangeUnderstanding | AgentFindings | FinalReviewDraft


class BaseReviewAgent(ABC):
    """Base class every review agent inherits from."""

    name: str = "base-agent"
    display_name: str = "Base Agent"
    description: str = "Base class for all review agents."

    @abstractmethod
    def run(self, request: AgentRequest) -> AgentResult:
        """Run this agent for one review step and return its validated result."""
        raise NotImplementedError


class LLMFindingAgent(BaseReviewAgent):
    """Common implementation for agents that report findings in one category."""

    category: FindingCategory = FindingCategory.GENERAL_SUGGESTIONS
    include_test_inspection: bool = False

    def __init__(self, llm: StructuredGenerator) -> None:
        self.llm = llm

    def system_prompt(self) -> str:
        raise NotImplementedError

    def build_prompt(self, request: AgentRequest) -> str:
        return build_finding_prompt(
            request.context,
            request.understanding,
            include_test_inspection=self.include_test_inspection,
        )

    def post_validate(self, candidate: FindingCandidate, request: AgentRequest) -> FindingCandidate | None:
        """Hook for subclasses to adjust a validated finding (default: keep it)."""
        return candidate

    def run(self, request: AgentRequest) -> AgentFindings:
        """Ask the model for findings and verify each one against the diff."""
        draft = self.llm.generate_structured(
            system=self.system_prompt(),
            prompt=self.build_prompt(request),
            schema=FindingsDraft,
            agent_name=self.name,
        )

        candidates: list[FindingCandidate] = []
        rejected = 0
        rejections: list[RejectedFinding] = []
        for draft_finding in draft.findings:
            try:
                candidate = validate_finding(
                    draft_finding,
                    request.context,
                    source_agent=self.name,
                    category_override=self.category,
                )
            except FindingValidationError as exc:
                rejected += 1
                rejections.append(
                    RejectedFinding(
                        title=draft_finding.title,
                        file_path=draft_finding.file_path,
                        line=draft_finding.line,
                        category=(self.category or draft_finding.category).value,
                        stage="diff-validation",
                        reason=str(exc),
                        source_agent=self.name,
                    )
                )
                logger.warning(
                    "%s: rejected finding '%s' (%s:%s): %s",
                    self.name,
                    draft_finding.title,
                    draft_finding.file_path,
                    draft_finding.line,
                    exc,
                )
                continue
            adjusted = self.post_validate(candidate, request)
            if adjusted is not None:
                candidates.append(adjusted)

        logger.info(
            "%s finished: %d valid finding(s), %d rejected by diff validation.",
            self.name,
            len(candidates),
            rejected,
        )
        return AgentFindings(
            findings=tuple(candidates),
            notes=draft.notes,
            rejected=rejected,
            rejections=tuple(rejections),
        )
