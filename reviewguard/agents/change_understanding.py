"""Change Understanding Agent.

Reads the annotated diff and explains the purpose of the change, summarises
every affected file and reports potentially risky modifications. Risky
modifications go through the same diff validation as other findings, so the
agent cannot point at files or lines that do not exist in the diff.
"""

from __future__ import annotations

import logging

from reviewguard.agents.base import AgentRequest, BaseReviewAgent
from reviewguard.agents.llm import StructuredGenerator
from reviewguard.agents.prompts import CHANGE_UNDERSTANDING_SYSTEM, build_change_understanding_prompt
from reviewguard.agents.schemas import (
    ChangeUnderstanding,
    ChangeUnderstandingDraft,
    FileSummary,
    FindingCandidate,
    FindingCategory,
    RejectedFinding,
)
from reviewguard.agents.validation import FindingValidationError, _find_file_index, validate_finding

logger = logging.getLogger(__name__)


class ChangeUnderstandingAgent(BaseReviewAgent):
    """Understands the Git diff before the specialist reviewers run."""

    name = "change-understanding"
    display_name = "Change Understanding Agent"
    description = "Understands the diff, summarises affected files and flags potentially risky modifications."

    def __init__(self, llm: StructuredGenerator) -> None:
        self.llm = llm

    def run(self, request: AgentRequest) -> ChangeUnderstanding:
        """Summarise the diff and return a validated ``ChangeUnderstanding``."""
        context = request.context
        draft = self.llm.generate_structured(
            system=CHANGE_UNDERSTANDING_SYSTEM,
            prompt=build_change_understanding_prompt(context),
            schema=ChangeUnderstandingDraft,
            agent_name=self.name,
        )

        summaries: list[FileSummary] = []
        seen_paths: set[str] = set()
        for item in draft.file_summaries:
            index = _find_file_index(item.file_path, context)
            if index is None:
                logger.warning(
                    "%s: ignored file summary for '%s' because it is not a changed file.",
                    self.name,
                    item.file_path,
                )
                continue
            if index.path in seen_paths:
                continue
            seen_paths.add(index.path)
            summaries.append(
                FileSummary(
                    file_path=index.path,
                    change_type=index.status,
                    summary=item.summary.strip(),
                )
            )

        risky: list[FindingCandidate] = []
        rejected = 0
        rejections: list[RejectedFinding] = []
        for draft_finding in draft.risk_findings:
            # This agent never inspects test files, so it may not claim missing tests.
            override = (
                FindingCategory.GENERAL_SUGGESTIONS
                if draft_finding.category == FindingCategory.MISSING_TESTS
                else None
            )
            try:
                candidate = validate_finding(
                    draft_finding,
                    context,
                    source_agent=self.name,
                    category_override=override,
                )
            except FindingValidationError as exc:
                rejected += 1
                rejections.append(
                    RejectedFinding(
                        title=draft_finding.title,
                        file_path=draft_finding.file_path,
                        line=draft_finding.line,
                        category=(override or draft_finding.category).value,
                        stage="diff-validation",
                        reason=str(exc),
                    )
                )
                logger.warning(
                    "%s: rejected risky finding '%s' (%s:%s): %s",
                    self.name,
                    draft_finding.title,
                    draft_finding.file_path,
                    draft_finding.line,
                    exc,
                )
                continue
            risky.append(candidate)

        logger.info(
            "%s finished: %d file summary(ies), %d risk finding(s), %d rejected.",
            self.name,
            len(summaries),
            len(risky),
            rejected,
        )
        return ChangeUnderstanding(
            purpose=draft.purpose.strip(),
            file_summaries=summaries,
            important_changes=list(draft.important_changes),
            risky_findings=risky,
            rejected_findings=rejected,
            rejected_details=rejections,
        )
