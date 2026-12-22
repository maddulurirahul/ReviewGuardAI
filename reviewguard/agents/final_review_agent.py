"""Final Review Agent.

Combines the validated findings and the Change Understanding summary into a
structured final review: an overall summary, key risks, recommendations and an
assessment of the severity, confidence and certainty of every existing finding.
The agent cannot add new findings; the pipeline applies its assessments only to
real finding IDs and never lets it upgrade a potential risk to confirmed.
"""

from __future__ import annotations

from reviewguard.agents.base import AgentRequest, BaseReviewAgent
from reviewguard.agents.llm import StructuredGenerator
from reviewguard.agents.prompts import build_final_review_prompt, final_review_system_prompt
from reviewguard.agents.schemas import FinalReviewDraft


class FinalReviewAgent(BaseReviewAgent):
    """Produces the narrative and assessment part of the final review."""

    name = "final-review"
    display_name = "Final Review Agent"
    description = "Combines all findings, removes duplicates and produces the structured final review."

    def __init__(self, llm: StructuredGenerator) -> None:
        self.llm = llm

    def run(self, request: AgentRequest) -> FinalReviewDraft:
        """Ask the model for the final summary and per-finding assessments."""
        inspection = request.context.test_inspection
        prompt = build_final_review_prompt(
            request.context,
            request.understanding,
            list(request.findings),
            failed_agents=list(request.failed_agents),
            skipped_agents=list(request.skipped_agents),
            rejected_findings=request.rejected_findings,
            duplicates_removed=request.duplicates_removed,
            test_inspection_complete=inspection.complete,
            test_files=inspection.inspected_paths,
        )
        return self.llm.generate_structured(
            system=final_review_system_prompt(),
            prompt=prompt,
            schema=FinalReviewDraft,
            agent_name=self.name,
        )
