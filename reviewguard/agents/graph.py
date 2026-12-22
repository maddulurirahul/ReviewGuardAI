"""LangGraph orchestration of the five Phase 3 review agents.

The graph runs the agents in a fixed order:

    Change Understanding -> Security Review -> Error Handling Review
        -> Test Coverage Review -> Final Review

Each agent is a graph node. A node records its status (completed / failed /
skipped), its duration and any error in the review state. If an agent fails,
the remaining agents still run when possible, but the final ``FinalReview`` is
marked ``complete=False`` and clearly states which agent failed - a review is
never reported as complete when an agent failed.

Phase 4 adds large-codebase chunking on top of the same five-agent graph:
large diffs are split into independently reviewed chunks (with optional
overlap), failed chunks are retried up to the configured limit, other chunks
continue when one fails, and findings are merged and deduplicated across
chunks. Each chunk has explicit attempts, errors, retry errors and a
``ChunkStatus``; the review as a whole has a ``ReviewStatus`` and is never
marked complete while any chunk is unreviewed.

The public entry point is :func:`run_review`. Tests can pass a fake
``StructuredGenerator`` as ``llm`` so no live Ollama model is needed.
"""

from __future__ import annotations

import logging
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from reviewguard.agents.base import AgentFindings, AgentRequest, BaseReviewAgent
from reviewguard.agents.change_understanding import ChangeUnderstandingAgent
from reviewguard.agents.context import (
    ReviewContext,
    TestInspection,
    build_chunk_review_context,
    build_review_context,
)
from reviewguard.agents.dedup import (
    DuplicateRemoval,
    category_counts,
    deduplicate_entries_detailed,
    deduplicate_findings_detailed,
    priority_sort_key,
    sort_findings,
)
from reviewguard.agents.error_handling_agent import ErrorHandlingReviewAgent
from reviewguard.agents.final_review_agent import FinalReviewAgent
from reviewguard.agents.llm import StructuredGenerator, StructuredLLM
from reviewguard.agents.schemas import (
    AgentError,
    AgentRun,
    AgentStatus,
    Certainty,
    ChangeUnderstanding,
    ChunkLineRange,
    ChunkRun,
    ChunkStatus,
    FileSummary,
    FinalReview,
    FinalReviewDraft,
    FindingCandidate,
    QualityDecision,
    RejectedFinding,
    ReviewFinding,
    ReviewStatus,
)
from reviewguard.agents.quality import (
    apply_max_findings,
    duplicate_decision,
    evaluate_finding,
)
from reviewguard.agents.security_agent import SecurityReviewAgent
from reviewguard.agents.test_coverage_agent import TestCoverageReviewAgent
from reviewguard.agents.test_inspector import inspect_test_files
from reviewguard.analysis.chunking import (
    ChunkSpan,
    describe_chunk_files,
    plan_diff_chunks,
    rendered_size,
)
from reviewguard.config import DEFAULT_OLLAMA_MODEL, Settings, get_settings
from reviewguard.integrations.repository import CommitComparison, RepositoryInfo
from reviewguard.ollama_client import OllamaClient, OllamaClientError

logger = logging.getLogger(__name__)

AGENT_NAMES: tuple[str, ...] = (
    ChangeUnderstandingAgent.name,
    SecurityReviewAgent.name,
    ErrorHandlingReviewAgent.name,
    TestCoverageReviewAgent.name,
    FinalReviewAgent.name,
)


class ReviewState(TypedDict, total=False):
    """State passed between the LangGraph nodes."""

    context: ReviewContext
    model: str
    understanding: ChangeUnderstanding | None
    candidates: list[FindingCandidate]
    prepared_findings: list[ReviewFinding]
    draft: FinalReviewDraft | None
    duplicates_removed: int
    duplicate_removals: list[DuplicateRemoval]
    rejected_findings: int
    rejected_details: list[RejectedFinding]
    agent_runs: list[AgentRun]
    errors: list[AgentError]
    failed_agents: list[str]
    skipped_agents: list[str]
    fatal_error: str | None


def _assign_ids(
    findings: list[FindingCandidate],
    *,
    source_chunks: list[int | None] | None = None,
) -> list[ReviewFinding]:
    """Give findings sequential IDs (``F-01``, ``F-02``, ...)."""
    assigned: list[ReviewFinding] = []
    for number, finding in enumerate(findings, start=1):
        data = finding.model_dump()
        data.pop("id", None)
        source_chunk = (
            source_chunks[number - 1] if source_chunks is not None else None
        )
        assigned.append(
            ReviewFinding(
                id=f"F-{number:02d}",
                source_chunk=source_chunk,
                **data,
            )
        )
    return assigned


@dataclass
class ReviewPipeline:
    """Holds the five agents and turns them into LangGraph nodes."""

    context: ReviewContext
    change_understanding_agent: BaseReviewAgent
    security_agent: BaseReviewAgent
    error_handling_agent: BaseReviewAgent
    test_coverage_agent: BaseReviewAgent
    final_review_agent: BaseReviewAgent

    @classmethod
    def with_llm(cls, context: ReviewContext, llm: StructuredGenerator) -> "ReviewPipeline":
        """Build the default pipeline using the given structured LLM generator."""
        return cls(
            context=context,
            change_understanding_agent=ChangeUnderstandingAgent(llm),
            security_agent=SecurityReviewAgent(llm),
            error_handling_agent=ErrorHandlingReviewAgent(llm),
            test_coverage_agent=TestCoverageReviewAgent(llm),
            final_review_agent=FinalReviewAgent(llm),
        )

    # -- state helpers ------------------------------------------------------
    @staticmethod
    def _record(
        state: ReviewState,
        agent: BaseReviewAgent,
        status: AgentStatus,
        duration: float,
        detail: str,
        *,
        error: AgentError | None = None,
    ) -> dict[str, Any]:
        updates: dict[str, Any] = {
            "agent_runs": list(state.get("agent_runs", []))
            + [
                AgentRun(
                    agent=agent.name,
                    status=status,
                    duration_seconds=round(max(duration, 0.0), 4),
                    detail=detail[:500],
                )
            ]
        }
        if status == AgentStatus.FAILED and error is not None:
            updates["errors"] = list(state.get("errors", [])) + [error]
            updates["failed_agents"] = list(state.get("failed_agents", [])) + [agent.name]
        elif status == AgentStatus.SKIPPED:
            updates["skipped_agents"] = list(state.get("skipped_agents", [])) + [agent.name]
        return updates

    def _skip_if_fatal(self, state: ReviewState, agent: BaseReviewAgent) -> dict[str, Any] | None:
        if not state.get("fatal_error"):
            return None
        detail = "Skipped because an earlier agent could not use Ollama."
        logger.warning("%s skipped: %s", agent.name, detail)
        return self._record(state, agent, AgentStatus.SKIPPED, 0.0, detail)

    def _run_agent(self, state: ReviewState, agent: BaseReviewAgent, request: AgentRequest) -> tuple[Any, dict[str, Any]]:
        """Run one agent, converting any exception into explicit failure state."""
        started = time.perf_counter()
        try:
            result = agent.run(request)
        except OllamaClientError as exc:
            duration = time.perf_counter() - started
            logger.error("%s failed because Ollama could not be used: %s", agent.name, exc)
            error = AgentError(agent=agent.name, error_type=type(exc).__name__, message=str(exc)[:1000])
            detail = f"{type(exc).__name__}: {exc}"
            updates = self._record(state, agent, AgentStatus.FAILED, duration, detail, error=error)
            updates["fatal_error"] = str(exc)[:500]
            return None, updates
        except Exception as exc:  # one agent must never crash the whole review
            duration = time.perf_counter() - started
            logger.exception("%s failed: %s", agent.name, exc)
            error = AgentError(agent=agent.name, error_type=type(exc).__name__, message=str(exc)[:1000])
            detail = f"{type(exc).__name__}: {exc}"
            updates = self._record(state, agent, AgentStatus.FAILED, duration, detail, error=error)
            return None, updates

        duration = time.perf_counter() - started
        return result, {"_duration": duration}

    # -- graph nodes --------------------------------------------------------
    def change_understanding_node(self, state: ReviewState) -> dict[str, Any]:
        agent = self.change_understanding_agent
        skipped = self._skip_if_fatal(state, agent)
        if skipped is not None:
            return skipped

        request = AgentRequest(context=self.context)
        result, updates = self._run_agent(state, agent, request)
        if result is None:
            return updates
        assert isinstance(result, ChangeUnderstanding)
        detail = f"Explained purpose and {len(result.file_summaries)} file(s); {len(result.risky_findings)} risk finding(s)."
        updates = self._record(state, agent, AgentStatus.COMPLETED, updates["_duration"], detail)
        updates["understanding"] = result
        updates["candidates"] = list(state.get("candidates", [])) + list(result.risky_findings)
        updates["rejected_findings"] = int(state.get("rejected_findings", 0)) + result.rejected_findings
        updates["rejected_details"] = list(state.get("rejected_details", [])) + list(result.rejected_details)
        return updates

    def _finding_node(self, state: ReviewState, agent: BaseReviewAgent) -> dict[str, Any]:
        skipped = self._skip_if_fatal(state, agent)
        if skipped is not None:
            return skipped

        request = AgentRequest(
            context=self.context,
            understanding=state.get("understanding"),
        )
        result, updates = self._run_agent(state, agent, request)
        if result is None:
            return updates
        assert isinstance(result, AgentFindings)
        detail = f"{len(result.findings)} valid finding(s), {result.rejected} rejected by diff validation."
        updates = self._record(state, agent, AgentStatus.COMPLETED, updates["_duration"], detail)
        updates["candidates"] = list(state.get("candidates", [])) + list(result.findings)
        updates["rejected_findings"] = int(state.get("rejected_findings", 0)) + result.rejected
        updates["rejected_details"] = list(state.get("rejected_details", [])) + list(result.rejections)
        return updates

    def security_review_node(self, state: ReviewState) -> dict[str, Any]:
        return self._finding_node(state, self.security_agent)

    def error_handling_review_node(self, state: ReviewState) -> dict[str, Any]:
        return self._finding_node(state, self.error_handling_agent)

    def test_coverage_review_node(self, state: ReviewState) -> dict[str, Any]:
        return self._finding_node(state, self.test_coverage_agent)

    def final_review_node(self, state: ReviewState) -> dict[str, Any]:
        agent = self.final_review_agent

        # Duplicate removal and ordering are deterministic and also happen when
        # an earlier agent failed, so every collected finding is kept safe.
        candidates = list(state.get("candidates", []))
        deduped, duplicate_removals = deduplicate_findings_detailed(candidates)
        duplicates_removed = len(duplicate_removals)
        ordered = sort_findings(deduped)
        prepared = _assign_ids(ordered)

        skipped = self._skip_if_fatal(state, agent)
        if skipped is not None:
            skipped["duplicates_removed"] = duplicates_removed
            skipped["duplicate_removals"] = duplicate_removals
            skipped["prepared_findings"] = prepared
            return skipped

        request = AgentRequest(
            context=self.context,
            understanding=state.get("understanding"),
            findings=tuple(prepared),
            failed_agents=tuple(state.get("failed_agents", [])),
            skipped_agents=tuple(state.get("skipped_agents", [])),
            rejected_findings=int(state.get("rejected_findings", 0)),
            duplicates_removed=duplicates_removed,
        )
        result, updates = self._run_agent(state, agent, request)
        if result is None:
            updates["duplicates_removed"] = duplicates_removed
            updates["duplicate_removals"] = duplicate_removals
            updates["prepared_findings"] = prepared
            return updates
        assert isinstance(result, FinalReviewDraft)
        detail = f"Assessed {len(prepared)} finding(s)."
        updates = self._record(state, agent, AgentStatus.COMPLETED, updates["_duration"], detail)
        updates["draft"] = result
        updates["duplicates_removed"] = duplicates_removed
        updates["duplicate_removals"] = duplicate_removals
        updates["prepared_findings"] = prepared
        return updates


def build_review_graph(pipeline: ReviewPipeline) -> Any:
    """Create and compile the LangGraph state graph for ``pipeline``."""
    builder = StateGraph(ReviewState)
    builder.add_node("change_understanding", pipeline.change_understanding_node)
    builder.add_node("security_review", pipeline.security_review_node)
    builder.add_node("error_handling_review", pipeline.error_handling_review_node)
    builder.add_node("test_coverage_review", pipeline.test_coverage_review_node)
    builder.add_node("final_review", pipeline.final_review_node)

    builder.add_edge(START, "change_understanding")
    builder.add_edge("change_understanding", "security_review")
    builder.add_edge("security_review", "error_handling_review")
    builder.add_edge("error_handling_review", "test_coverage_review")
    builder.add_edge("test_coverage_review", "final_review")
    builder.add_edge("final_review", END)
    return builder.compile()


# ---------------------------------------------------------------------------
# Final result construction
# ---------------------------------------------------------------------------
def _apply_assessments(
    findings: list[ReviewFinding],
    draft: FinalReviewDraft | None,
) -> list[ReviewFinding]:
    """Apply the Final Review Agent's severity/confidence/certainty assessments."""
    if draft is None:
        return findings

    by_id = {finding.id: finding for finding in findings}
    for assessment in draft.assessments:
        current = by_id.get(assessment.finding_id)
        if current is None:
            logger.warning("Final Review Agent assessed unknown finding ID '%s'; ignored.", assessment.finding_id)
            continue
        certainty = current.certainty
        if assessment.certainty is not None:
            if current.certainty == Certainty.CONFIRMED and assessment.certainty == Certainty.POTENTIAL:
                certainty = Certainty.POTENTIAL
            elif current.certainty == Certainty.POTENTIAL and assessment.certainty == Certainty.CONFIRMED:
                # Never let the Final Review Agent upgrade an unproven risk.
                logger.info(
                    "Final Review Agent tried to upgrade potential finding %s to confirmed; keeping potential.",
                    current.id,
                )
        by_id[current.id] = current.model_copy(
            update={
                "severity": assessment.severity,
                "confidence": assessment.confidence,
                "certainty": certainty,
            }
        )
    return list(by_id.values())


def _build_limitations(context: ReviewContext, state: ReviewState, findings_count: int) -> list[str]:
    limitations: list[str] = []
    if context.diff_truncated:
        limitations.append(
            "The diff was larger than the model context limit and was truncated; changes after the cut "
            "were not reviewed."
        )
    inspection = context.test_inspection
    if not inspection.complete:
        if inspection.limitations:
            limitations.append("Test file inspection was incomplete: " + " ".join(inspection.limitations))
        else:
            limitations.append("Test file inspection was incomplete; missing-test findings are potential only.")
    failed = list(state.get("failed_agents", []))
    skipped = list(state.get("skipped_agents", []))
    if failed:
        limitations.append(
            f"Review is incomplete because these agent(s) failed: {', '.join(failed)}."
        )
    if skipped:
        limitations.append(f"These agent(s) were skipped: {', '.join(skipped)}.")
    if context.analysis.files_without_line_details:
        names = ", ".join(file_diff.path for file_diff in context.analysis.files_without_line_details)
        limitations.append(
            f"No line-by-line diff was available for: {names}. These files could not be reviewed line by line."
        )
    rejected = int(state.get("rejected_findings", 0))
    if rejected:
        limitations.append(
            f"{rejected} model-reported finding(s) were rejected because they did not match the real diff."
        )
    if not state.get("understanding") and not failed and findings_count == 0:
        limitations.append("The Change Understanding Agent did not produce a summary.")
    return limitations


def _build_final_review(
    comparison: CommitComparison,
    context: ReviewContext,
    model: str,
    state: ReviewState,
    duration_seconds: float,
    settings: Settings,
) -> FinalReview:
    draft = state.get("draft")
    prepared = list(state.get("prepared_findings", []))
    chunk_index = context.chunk_index or 1

    assessed = _apply_assessments(prepared, draft)

    # Phase 5: duplicate decisions, deterministic quality validation,
    # severity/confidence calibration, confidence threshold and finding cap.
    quality_decisions: list[QualityDecision] = [
        duplicate_decision(removal, chunk_index=chunk_index)
        for removal in state.get("duplicate_removals", [])
    ]
    quality_rejections: list[RejectedFinding] = []
    accepted_entries: list[tuple[int | None, FindingCandidate]] = []
    for finding in assessed:
        result = evaluate_finding(
            _strip_finding_id(finding),
            context,
            chunk_index=chunk_index,
            min_confidence=settings.review_min_confidence,
        )
        quality_decisions.extend(result.decisions)
        if result.finding is None:
            if result.rejection is not None:
                quality_rejections.append(result.rejection)
            continue
        accepted_entries.append((chunk_index, result.finding))

    capped_entries, trim_decisions = apply_max_findings(
        accepted_entries, settings.review_max_findings
    )
    quality_decisions.extend(trim_decisions)
    ordered_entries = sorted(capped_entries, key=lambda item: priority_sort_key(item[1]))
    findings = _assign_ids(
        [candidate for _, candidate in ordered_entries],
        source_chunks=[source for source, _ in ordered_entries],
    )

    quality_rejected = len(quality_rejections)
    trimmed_count = len(trim_decisions)
    diff_rejected = int(state.get("rejected_findings", 0))
    rejected_details = [
        detail.model_copy(update={"chunk_index": detail.chunk_index or chunk_index})
        for detail in state.get("rejected_details", [])
    ] + quality_rejections

    failed_agents = list(state.get("failed_agents", []))
    skipped_agents = list(state.get("skipped_agents", []))
    errors = list(state.get("errors", []))
    complete = not failed_agents and not skipped_agents
    limitations = _build_limitations(context, state, len(findings))
    if quality_rejected:
        limitations.append(
            f"{quality_rejected} finding(s) were rejected by deterministic quality validation; "
            "see the quality decisions for the reason for each rejection."
        )
    if trimmed_count:
        limitations.append(
            f"{trimmed_count} finding(s) were removed because the configured maximum of "
            f"{settings.review_max_findings} finding(s) was reached."
        )
    fatal_error = state.get("fatal_error")

    if draft is not None:
        summary = draft.summary.strip()
        key_risks = list(draft.key_risks)
        recommendations = list(draft.recommendations)
        if not complete:
            missing = failed_agents + skipped_agents
            summary = (
                f"INCOMPLETE REVIEW - these agent(s) failed or were skipped: {', '.join(missing)}. "
                f"{summary}"
            )
    else:
        if fatal_error:
            summary = (
                "INCOMPLETE REVIEW - Ollama could not complete the review "
                f"({fatal_error}). {len(findings)} finding(s) from earlier agents are shown, "
                "but the remaining agents did not run."
            )
        else:
            summary = (
                "INCOMPLETE REVIEW - the Final Review Agent failed, so no final summary could be generated. "
                f"{len(findings)} finding(s) collected from the other agents are shown."
            )
        key_risks = []
        recommendations = []

    return FinalReview(
        summary=summary,
        findings=findings,
        understanding=state.get("understanding"),
        category_counts=category_counts(findings),
        key_risks=key_risks,
        recommendations=recommendations,
        duplicates_removed=int(state.get("duplicates_removed", 0)),
        rejected_findings=diff_rejected + quality_rejected,
        quality_rejected_findings=quality_rejected,
        trimmed_findings=trimmed_count,
        quality_decisions=quality_decisions,
        rejected_details=rejected_details,
        inspected_test_files=list(context.test_inspection.inspected_paths),
        test_inspection_complete=context.test_inspection.complete,
        limitations=limitations,
        agent_runs=list(state.get("agent_runs", [])),
        errors=errors,
        failed_agents=failed_agents,
        skipped_agents=skipped_agents,
        complete=complete,
        empty_diff=False,
        model=model,
        base_sha=context.base_sha,
        target_sha=context.target_sha,
        duration_seconds=round(duration_seconds, 3),
    )


def _empty_review(comparison: CommitComparison, context: ReviewContext, model: str, duration: float) -> FinalReview:
    runs = [
        AgentRun(
            agent=name,
            status=AgentStatus.SKIPPED,
            detail="Nothing to review: the diff is empty.",
        )
        for name in AGENT_NAMES
    ]
    return FinalReview(
        summary=(
            f"No changes were found between {comparison.base.short_sha} and {comparison.target.short_sha}. "
            "There is nothing to review."
        ),
        findings=[],
        understanding=None,
        category_counts=category_counts([]),
        inspected_test_files=[],
        test_inspection_complete=True,
        limitations=[],
        agent_runs=runs,
        errors=[],
        failed_agents=[],
        skipped_agents=list(AGENT_NAMES),
        complete=True,
        empty_diff=True,
        review_status=ReviewStatus.EMPTY,
        model=model,
        base_sha=context.base_sha,
        target_sha=context.target_sha,
        duration_seconds=round(duration, 3),
    )


# ---------------------------------------------------------------------------
# Phase 4: chunk execution, retries and cross-chunk aggregation
# ---------------------------------------------------------------------------
@dataclass
class _ChunkOutcome:
    """Result of running (or skipping) one diff chunk."""

    chunk_index: int
    files: tuple[str, ...]
    line_ranges: tuple[ChunkSpan, ...]
    char_count: int
    budget_exceeded: bool
    context: ReviewContext | None
    status: ChunkStatus
    attempts: int
    duration_seconds: float
    final_state: ReviewState | None
    retry_errors: list[AgentError] = field(default_factory=list)
    detail: str = ""
    truncated: bool = False


def _initial_review_state(context: ReviewContext, model: str) -> ReviewState:
    """Build the initial LangGraph state for one chunk."""
    return {
        "context": context,
        "model": model,
        "understanding": None,
        "candidates": [],
        "prepared_findings": [],
        "draft": None,
        "duplicates_removed": 0,
        "duplicate_removals": [],
        "rejected_findings": 0,
        "rejected_details": [],
        "agent_runs": [],
        "errors": [],
        "failed_agents": [],
        "skipped_agents": [],
        "fatal_error": None,
    }


def _state_is_complete(state: ReviewState) -> bool:
    """True only when all five agents completed for this chunk."""
    if state.get("failed_agents") or state.get("skipped_agents") or state.get("fatal_error"):
        return False
    runs = list(state.get("agent_runs", []))
    return len(runs) == len(AGENT_NAMES) and all(run.status == AgentStatus.COMPLETED for run in runs)


def _state_is_useful(state: ReviewState) -> bool:
    """True when a failed/partial chunk still produced review output worth keeping."""
    if state.get("understanding") is not None:
        return True
    if state.get("candidates") or state.get("prepared_findings") or state.get("draft") is not None:
        return True
    return any(run.status == AgentStatus.COMPLETED for run in state.get("agent_runs", []))


def _failure_detail(state: ReviewState) -> str:
    """Human-readable summary of why an agent/chunk did not finish completely."""
    failed = list(state.get("failed_agents", []))
    skipped = list(state.get("skipped_agents", []))
    parts: list[str] = []
    if failed:
        parts.append("failed agent(s): " + ", ".join(failed))
    if skipped:
        parts.append("skipped agent(s): " + ", ".join(skipped))
    if not parts:
        parts.append("not all five agents finished")
    error_messages = [error.message for error in state.get("errors", []) if error.message]
    if error_messages:
        parts.append(error_messages[0][:300])
    return "; ".join(parts)


def _run_graph_once(context: ReviewContext, llm: StructuredGenerator, model: str) -> ReviewState:
    """Run the five-agent graph once for one chunk context."""
    pipeline = ReviewPipeline.with_llm(context, llm)
    graph = build_review_graph(pipeline)
    try:
        return graph.invoke(_initial_review_state(context, model))
    except Exception as exc:  # a chunk failure must never stop the whole review
        logger.exception("Review pipeline for chunk %s crashed: %s", context.chunk_index, exc)
        state = _initial_review_state(context, model)
        error = AgentError(agent="review-pipeline", error_type=type(exc).__name__, message=str(exc)[:1000])
        state["errors"] = [error]
        state["failed_agents"] = ["review-pipeline"]
        state["fatal_error"] = str(exc)[:500]
        return state


def _execute_chunk(
    *,
    chunk_index: int,
    files: tuple[str, ...],
    line_ranges: tuple[ChunkSpan, ...],
    char_count: int,
    budget_exceeded: bool,
    context: ReviewContext,
    llm: StructuredGenerator,
    model: str,
    settings: Settings,
) -> _ChunkOutcome:
    """Review one chunk, retrying failed attempts up to the configured limit."""
    started = time.perf_counter()
    max_attempts = 1 + max(0, int(settings.review_chunk_max_retries))
    final_state: ReviewState | None = None
    retry_errors: list[AgentError] = []
    attempts = 0

    for attempt in range(1, max_attempts + 1):
        attempts = attempt
        state = _run_graph_once(context, llm, model)
        final_state = state
        if _state_is_complete(state):
            break
        if attempt < max_attempts:
            errors = list(state.get("errors", []))
            if errors:
                retry_errors.extend(errors)
            else:
                retry_errors.append(
                    AgentError(
                        agent="review-pipeline",
                        error_type="IncompleteAttempt",
                        message=_failure_detail(state)[:1000],
                    )
                )
            logger.warning(
                "Chunk %d attempt %d/%d incomplete (%s); retrying.",
                chunk_index,
                attempt,
                max_attempts,
                _failure_detail(state),
            )

    duration = time.perf_counter() - started
    assert final_state is not None  # max_attempts is always >= 1
    if _state_is_complete(final_state):
        status = ChunkStatus.COMPLETED
        detail = (
            f"All five agents completed for {len(files)} file(s) in {attempts} attempt(s)."
        )
    elif _state_is_useful(final_state):
        status = ChunkStatus.PARTIAL
        detail = (
            f"Partially reviewed after {attempts} attempt(s): {_failure_detail(final_state)}"
        )
    else:
        status = ChunkStatus.FAILED
        detail = f"Failed after {attempts} attempt(s): {_failure_detail(final_state)}"
    if budget_exceeded:
        detail += " Chunk exceeded the configured budget; all lines were shown without truncation."
    if context.diff_truncated:
        detail += " Chunk context was truncated (legacy max_diff_chars limit)."
    logger.info(
        "Chunk %d finished: status=%s attempts=%d findings=%d duration=%.1fs",
        chunk_index,
        status.value,
        attempts,
        len(final_state.get("prepared_findings", [])),
        duration,
    )
    return _ChunkOutcome(
        chunk_index=chunk_index,
        files=files,
        line_ranges=line_ranges,
        char_count=char_count,
        budget_exceeded=budget_exceeded,
        context=context,
        status=status,
        attempts=attempts,
        duration_seconds=duration,
        final_state=final_state,
        retry_errors=retry_errors,
        detail=detail[:500],
        truncated=context.diff_truncated,
    )


def _skipped_chunk_outcome(
    chunk_index: int,
    files: tuple[str, ...],
    line_ranges: tuple[ChunkSpan, ...],
    char_count: int,
    budget_exceeded: bool,
    max_chunks: int,
) -> _ChunkOutcome:
    """Record a tail chunk that was not reviewed because REVIEW_MAX_CHUNKS was reached."""
    detail = (
        f"Skipped because the review limit of {max_chunks} chunk(s) was reached "
        "(REVIEW_MAX_CHUNKS); this chunk was not reviewed."
    )
    return _ChunkOutcome(
        chunk_index=chunk_index,
        files=files,
        line_ranges=line_ranges,
        char_count=char_count,
        budget_exceeded=budget_exceeded,
        context=None,
        status=ChunkStatus.SKIPPED,
        attempts=0,
        duration_seconds=0.0,
        final_state=None,
        retry_errors=[],
        detail=detail,
        truncated=False,
    )


def _strip_finding_id(finding: FindingCandidate | ReviewFinding) -> FindingCandidate:
    """Convert a ReviewFinding back to a content-only FindingCandidate."""
    if isinstance(finding, ReviewFinding):
        return FindingCandidate.model_validate(
            finding.model_dump(exclude={"id", "source_chunk"})
        )
    return finding


def _chunk_line_ranges(spans: tuple[ChunkSpan, ...]) -> list[ChunkLineRange]:
    return [
        ChunkLineRange(
            file_path=span.file_path,
            side=span.side,
            start_line=span.start_line,
            end_line=span.end_line,
        )
        for span in spans
    ]


def _make_chunk_run(
    outcome: _ChunkOutcome,
    *,
    finding_count: int,
    rejected_findings: int,
    duplicates_removed: int,
    quality_rejected_findings: int = 0,
    trimmed_findings: int = 0,
) -> ChunkRun:
    """Convert an internal chunk outcome into the serializable ``ChunkRun``."""
    state = outcome.final_state
    return ChunkRun(
        index=outcome.chunk_index,
        status=outcome.status,
        attempts=outcome.attempts,
        files=list(outcome.files),
        line_ranges=_chunk_line_ranges(outcome.line_ranges),
        char_count=outcome.char_count,
        truncated=outcome.truncated,
        detail=outcome.detail,
        agent_runs=list(state.get("agent_runs", [])) if state else [],
        errors=list(state.get("errors", [])) if state else [],
        retry_errors=list(outcome.retry_errors),
        finding_count=finding_count,
        rejected_findings=rejected_findings,
        quality_rejected_findings=quality_rejected_findings,
        duplicates_removed=duplicates_removed,
        trimmed_findings=trimmed_findings,
        duration_seconds=round(outcome.duration_seconds, 3),
    )


def _unique_strings(values: list[str]) -> list[str]:
    """Deduplicate strings while preserving their first-seen order."""
    seen: set[str] = set()
    unique: list[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            unique.append(value)
    return unique


def _aggregate_understanding(
    outcomes: list[_ChunkOutcome],
    final_findings: list[ReviewFinding],
) -> ChangeUnderstanding | None:
    """Merge per-chunk change summaries into one understanding object."""
    entries: list[tuple[int, ChangeUnderstanding]] = []
    for outcome in outcomes:
        if outcome.final_state is None:
            continue
        understanding = outcome.final_state.get("understanding")
        if understanding is not None:
            entries.append((outcome.chunk_index, understanding))
    if not entries:
        return None
    if len(entries) == 1:
        return entries[0][1]

    purposes: list[str] = []
    summaries_by_path: dict[str, FileSummary] = {}
    important_changes: list[str] = []
    rejected = 0
    rejected_details: list[RejectedFinding] = []
    for chunk_index, understanding in entries:
        purpose = understanding.purpose.strip()
        purposes.append(f"Chunk {chunk_index}: {purpose}" if purpose else f"Chunk {chunk_index}: (no purpose returned)")
        for summary in understanding.file_summaries:
            if summary.file_path not in summaries_by_path:
                summaries_by_path[summary.file_path] = summary
        for item in understanding.important_changes:
            if item not in important_changes:
                important_changes.append(item)
        rejected += understanding.rejected_findings
        rejected_details.extend(understanding.rejected_details)
    risky_findings = [
        _strip_finding_id(finding)
        for finding in final_findings
        if finding.source_agent == ChangeUnderstandingAgent.name
    ]
    return ChangeUnderstanding(
        purpose=" ".join(purposes),
        file_summaries=list(summaries_by_path.values()),
        important_changes=important_changes,
        risky_findings=risky_findings,
        rejected_findings=rejected,
        rejected_details=rejected_details,
    )


def _incomplete_clause(outcomes: list[_ChunkOutcome]) -> str:
    """Describe failed/skipped agents and incompletely reviewed chunks."""
    failed_agents = _unique_strings(
        [
            agent
            for outcome in outcomes
            if outcome.final_state is not None
            for agent in outcome.final_state.get("failed_agents", [])
        ]
    )
    skipped_agents = _unique_strings(
        [
            agent
            for outcome in outcomes
            if outcome.final_state is not None
            for agent in outcome.final_state.get("skipped_agents", [])
        ]
    )
    parts: list[str] = []
    missing = failed_agents + skipped_agents
    if missing:
        parts.append("these agent(s) failed or were skipped: " + ", ".join(missing))
    bad_chunks = [str(outcome.chunk_index) for outcome in outcomes if outcome.status != ChunkStatus.COMPLETED]
    if bad_chunks:
        parts.append("chunk(s) " + ", ".join(bad_chunks) + " were not fully reviewed")
    return "; ".join(parts) or "some review steps did not finish"


def _finalize_single_review(
    comparison: CommitComparison,
    context: ReviewContext,
    model: str,
    outcome: _ChunkOutcome,
    duration_seconds: float,
    resolved_model: str,
    settings: Settings,
) -> FinalReview:
    """Build the final result for a one-chunk (or legacy truncated) review."""
    state = outcome.final_state
    assert state is not None
    base_review = _build_final_review(
        comparison, context, model, state, duration_seconds, settings
    )
    if outcome.status == ChunkStatus.COMPLETED:
        status = ReviewStatus.COMPLETE
    elif _state_is_useful(state):
        status = ReviewStatus.PARTIAL
    else:
        status = ReviewStatus.FAILED

    limitations = list(base_review.limitations)
    if outcome.budget_exceeded:
        limitations.append(
            "The diff is larger than the configured chunk budget, but it was reviewed in full "
            "without truncating any line."
        )
    if outcome.retry_errors:
        limitations.append(
            f"Chunk {outcome.chunk_index} needed {outcome.attempts} attempt(s) because earlier "
            "attempt(s) failed; recovered errors are recorded on the chunk."
        )
    final_findings = base_review.findings
    chunk_run = _make_chunk_run(
        outcome,
        finding_count=len(final_findings),
        rejected_findings=base_review.rejected_findings,
        duplicates_removed=int(state.get("duplicates_removed", 0)),
        quality_rejected_findings=base_review.quality_rejected_findings,
        trimmed_findings=base_review.trimmed_findings,
    )
    return base_review.model_copy(
        update={
            "findings": final_findings,
            "category_counts": category_counts(final_findings),
            "limitations": limitations,
            "review_status": status,
            "chunks": [chunk_run],
            "model": resolved_model,
            "duration_seconds": round(duration_seconds, 3),
        }
    )


def _finalize_multi_review(
    comparison: CommitComparison,
    base_context: ReviewContext,
    outcomes: list[_ChunkOutcome],
    model: str,
    duration_seconds: float,
    max_chunks: int,
    settings: Settings,
) -> FinalReview:
    """Merge, globally deduplicate/quality-filter and aggregate all chunk results."""
    attempted = [outcome for outcome in outcomes if outcome.final_state is not None]
    entries: list[tuple[int | None, FindingCandidate]] = []
    diff_rejected = 0
    diff_duplicates = 0
    diff_rejected_details: list[RejectedFinding] = []
    quality_decisions: list[QualityDecision] = []
    quality_rejections: list[RejectedFinding] = []
    per_chunk_rejected: Counter[int] = Counter()
    per_chunk_quality_rejected: Counter[int] = Counter()
    per_chunk_local_duplicates: Counter[int] = Counter()

    for outcome in attempted:
        state = outcome.final_state
        assert state is not None
        chunk_context = outcome.context or base_context
        prepared = list(state.get("prepared_findings", []))
        assessed = _apply_assessments(prepared, state.get("draft"))
        for finding in assessed:
            result = evaluate_finding(
                _strip_finding_id(finding),
                chunk_context,
                chunk_index=outcome.chunk_index,
                min_confidence=settings.review_min_confidence,
            )
            quality_decisions.extend(result.decisions)
            if result.finding is None:
                if result.rejection is not None:
                    quality_rejections.append(result.rejection)
                    per_chunk_quality_rejected[outcome.chunk_index] += 1
                continue
            entries.append((outcome.chunk_index, result.finding))
        rejected = int(state.get("rejected_findings", 0))
        duplicates = int(state.get("duplicates_removed", 0))
        diff_rejected += rejected
        diff_duplicates += duplicates
        per_chunk_rejected[outcome.chunk_index] += rejected
        per_chunk_local_duplicates[outcome.chunk_index] += duplicates
        for removal in state.get("duplicate_removals", []):
            quality_decisions.append(
                duplicate_decision(removal, chunk_index=outcome.chunk_index)
            )
        diff_rejected_details.extend(
            detail.model_copy(
                update={"chunk_index": detail.chunk_index or outcome.chunk_index}
            )
            for detail in state.get("rejected_details", [])
        )

    kept_entries, removed_entries = deduplicate_entries_detailed(entries)
    for removal in removed_entries:
        quality_decisions.append(duplicate_decision(removal, chunk_index=removal.source))
    global_duplicates = len(removed_entries)
    duplicates_removed = diff_duplicates + global_duplicates
    duplicates_by_chunk: Counter[int] = Counter(
        removal.source for removal in removed_entries if removal.source is not None
    )

    # Phase 5: enforce the configured maximum finding count after all
    # adjustments and duplicate removal, keeping the highest priority first.
    capped_entries, trim_decisions = apply_max_findings(
        kept_entries, settings.review_max_findings
    )
    quality_decisions.extend(trim_decisions)
    trimmed_by_chunk: Counter[int] = Counter(
        decision.chunk_index
        for decision in trim_decisions
        if decision.chunk_index is not None
    )
    trimmed_total = len(trim_decisions)
    ordered_entries = sorted(capped_entries, key=lambda item: priority_sort_key(item[1]))
    final_findings = _assign_ids(
        [candidate for _, candidate in ordered_entries],
        source_chunks=[source for source, _ in ordered_entries],
    )
    finding_counts_by_chunk: Counter[int] = Counter(
        source for source, _ in ordered_entries if source is not None
    )
    quality_rejected_total = len(quality_rejections)
    total_rejected = diff_rejected + quality_rejected_total

    understanding = _aggregate_understanding(outcomes, final_findings)
    failed_agents = _unique_strings(
        [
            agent
            for outcome in attempted
            for agent in (outcome.final_state or {}).get("failed_agents", [])
        ]
    )
    skipped_agents = _unique_strings(
        [
            agent
            for outcome in attempted
            for agent in (outcome.final_state or {}).get("skipped_agents", [])
        ]
    )
    errors: list[AgentError] = []
    agent_runs: list[AgentRun] = []
    for outcome in attempted:
        state = outcome.final_state
        assert state is not None
        errors.extend(state.get("errors", []))
        for run in state.get("agent_runs", []):
            agent_runs.append(
                run.model_copy(
                    update={"detail": f"[chunk {outcome.chunk_index}] {run.detail}"[:500]}
                )
            )

    complete = (
        bool(outcomes)
        and all(outcome.status == ChunkStatus.COMPLETED for outcome in outcomes)
        and not failed_agents
        and not skipped_agents
    )
    useful = bool(
        final_findings
        or understanding is not None
        or any(outcome.status in (ChunkStatus.COMPLETED, ChunkStatus.PARTIAL) for outcome in outcomes)
        or any(
            outcome.final_state is not None and outcome.final_state.get("draft") is not None
            for outcome in outcomes
        )
    )
    if complete:
        review_status = ReviewStatus.COMPLETE
    elif useful:
        review_status = ReviewStatus.PARTIAL
    else:
        review_status = ReviewStatus.FAILED

    drafts = [
        (outcome.chunk_index, outcome.final_state.get("draft"))
        for outcome in attempted
        if outcome.final_state is not None and outcome.final_state.get("draft") is not None
    ]
    if drafts:
        key_risks = _unique_strings(
            [risk for _, draft in drafts if draft is not None for risk in draft.key_risks]
        )
        recommendations = _unique_strings(
            [rec for _, draft in drafts if draft is not None for rec in draft.recommendations]
        )
        base_summary = " ".join(
            f"Chunk {chunk_index}: {(draft.summary if draft is not None else '').strip()}"
            for chunk_index, draft in drafts
        ).strip()
        if complete:
            summary = base_summary or "All chunks were reviewed."
        else:
            summary = f"INCOMPLETE REVIEW - {_incomplete_clause(outcomes)}. {base_summary}".strip()
    else:
        key_risks = []
        recommendations = []
        fatal_messages = [
            outcome.final_state.get("fatal_error")
            for outcome in attempted
            if outcome.final_state is not None and outcome.final_state.get("fatal_error")
        ]
        if fatal_messages:
            summary = (
                "INCOMPLETE REVIEW - Ollama could not complete the review "
                f"({fatal_messages[0]}). {len(final_findings)} finding(s) from chunks that ran are shown, "
                "but the remaining chunks/agents did not run."
            )
        else:
            summary = (
                "INCOMPLETE REVIEW - the Final Review Agent failed, so no final summary could be "
                f"generated. {len(final_findings)} finding(s) collected from the other agents are shown."
            )

    synthetic_state: ReviewState = {
        "failed_agents": failed_agents,
        "skipped_agents": skipped_agents,
        "rejected_findings": diff_rejected,
        "understanding": understanding,
    }
    limitations = _build_limitations(base_context, synthetic_state, len(final_findings))
    if quality_rejected_total:
        limitations.append(
            f"{quality_rejected_total} finding(s) were rejected by deterministic quality "
            "validation; see the quality decisions for the reason for each rejection."
        )
    if trimmed_total:
        limitations.append(
            f"{trimmed_total} finding(s) were removed because the configured maximum of "
            f"{settings.review_max_findings} finding(s) was reached."
        )
    for outcome in outcomes:
        if outcome.status == ChunkStatus.SKIPPED:
            limitations.append(
                f"Chunk {outcome.chunk_index} was not reviewed because the review limit of "
                f"{max_chunks} chunk(s) was reached; its changes were not reviewed."
            )
            continue
        if outcome.budget_exceeded:
            limitations.append(
                f"Chunk {outcome.chunk_index} is larger than the configured chunk budget and was "
                "reviewed without truncating any line."
            )
        if outcome.status == ChunkStatus.PARTIAL:
            detail = _failure_detail(outcome.final_state or {})
            limitations.append(
                f"Chunk {outcome.chunk_index} was only partially reviewed: {detail}."
            )
        elif outcome.status == ChunkStatus.FAILED:
            detail = _failure_detail(outcome.final_state or {})
            limitations.append(
                f"Chunk {outcome.chunk_index} failed and produced no useful review result: {detail}."
            )
        if outcome.retry_errors:
            limitations.append(
                f"Chunk {outcome.chunk_index} needed {outcome.attempts} attempt(s) because earlier "
                "attempt(s) failed; recovered errors are recorded on the chunk."
            )
        if outcome.truncated:
            limitations.append(
                f"Chunk {outcome.chunk_index} was truncated before review; its tail was not reviewed."
            )
    limitations = _unique_strings(limitations)

    chunk_runs: list[ChunkRun] = []
    for outcome in outcomes:
        chunk_runs.append(
            _make_chunk_run(
                outcome,
                finding_count=finding_counts_by_chunk.get(outcome.chunk_index, 0),
                rejected_findings=(
                    per_chunk_rejected.get(outcome.chunk_index, 0)
                    + per_chunk_quality_rejected.get(outcome.chunk_index, 0)
                ),
                quality_rejected_findings=per_chunk_quality_rejected.get(
                    outcome.chunk_index, 0
                ),
                duplicates_removed=(
                    per_chunk_local_duplicates.get(outcome.chunk_index, 0)
                    + duplicates_by_chunk.get(outcome.chunk_index, 0)
                ),
                trimmed_findings=trimmed_by_chunk.get(outcome.chunk_index, 0),
            )
        )

    return FinalReview(
        summary=summary,
        findings=final_findings,
        understanding=understanding,
        category_counts=category_counts(final_findings),
        key_risks=key_risks,
        recommendations=recommendations,
        duplicates_removed=duplicates_removed,
        rejected_findings=total_rejected,
        quality_rejected_findings=quality_rejected_total,
        trimmed_findings=trimmed_total,
        quality_decisions=quality_decisions,
        rejected_details=diff_rejected_details + quality_rejections,
        inspected_test_files=list(base_context.test_inspection.inspected_paths),
        test_inspection_complete=base_context.test_inspection.complete,
        limitations=limitations,
        agent_runs=agent_runs,
        errors=errors,
        failed_agents=failed_agents,
        skipped_agents=skipped_agents,
        complete=complete,
        empty_diff=False,
        review_status=review_status,
        chunks=chunk_runs,
        model=model,
        base_sha=base_context.base_sha,
        target_sha=base_context.target_sha,
        duration_seconds=round(duration_seconds, 3),
    )


# ---------------------------------------------------------------------------
# Automatic SQLite persistence (Phase 7)
# ---------------------------------------------------------------------------
def _persist_review_result(
    review: FinalReview,
    comparison: CommitComparison,
    settings: Settings,
    source: Any,
    started_at: str,
    *,
    allow_implicit_default: bool = True,
    repository_info: RepositoryInfo | None = None,
) -> FinalReview:
    """Persist a finished review without ever changing its outcome.

    A persistence failure is logged and recorded in ``persistence_error``; the
    review's own status/complete/findings are returned untouched. When the
    caller did not supply settings and the process is a test runner, implicit
    persistence to the production database is skipped.
    """
    from reviewguard.config import is_default_production_database, is_test_process

    if (
        not allow_implicit_default
        and is_test_process()
        and is_default_production_database(settings.database_path)
    ):
        logger.info(
            "Skipping implicit review persistence to the default production database during tests."
        )
        return review
    try:
        # Imported lazily to keep the review engine free of import cycles.
        from reviewguard.storage import Database, ReviewRepository

        database = Database(settings.database_path)
        try:
            repository = ReviewRepository(database)
            record = repository.save_review(
                comparison,
                review,
                settings=settings,
                repository_info=repository_info,
                source=source,
                started_at=started_at,
            )
        finally:
            database.close()
        logger.info("Saved review %s to SQLite database %s", record.review_id, settings.database_path)
        return review.model_copy(
            update={"persistence_id": record.review_id, "persistence_error": ""}
        )
    except Exception as exc:  # persistence must never turn a review into a failure
        message = f"{exc.__class__.__name__}: {exc}"[:500]
        logger.error("Could not persist review result: %s", message)
        logger.debug("Review persistence failure details", exc_info=True)
        return review.model_copy(update={"persistence_error": message})


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def run_review(
    comparison: CommitComparison,
    *,
    settings: Settings | None = None,
    model: str | None = None,
    llm: StructuredGenerator | None = None,
    client: OllamaClient | None = None,
    source: Any | None = None,
    include_test_inspection: bool = True,
    max_diff_chars: int | None = None,
    repository_info: RepositoryInfo | None = None,
) -> FinalReview:
    """Run the complete five-agent review for ``comparison`` using LangGraph.

    Args:
        comparison: Result of the Phase 2 ``compare_commits`` helper.
        settings: Application settings (Ollama host/model/timeout, chunk budget,
            overlap, retry count and maximum reviewed chunks).
        model: Optional model override for this review (stored in the result).
        llm: Optional ``StructuredGenerator`` (tests pass a fake here).
        client: Optional ``OllamaClient`` (for example with a custom timeout).
        source: Repository source used to inspect existing test files
            (``LocalGitRepository`` / ``GitHubClient`` or any object with
            ``list_files(ref)`` and ``read_file(path, ref)``).
        include_test_inspection: Set to False to skip test file inspection.
        max_diff_chars: Optional legacy prompt-size limit. When given, the
            single-context Phase 3 truncation behavior is used. When omitted
            (the default), the diff is split into chunks and never silently
            truncated.
        repository_info: Optional non-secret repository metadata recorded when
            the review is persisted (for example pasted-code or GitHub PR
            review labels).

    Returns:
        A ``FinalReview``. It is only marked ``complete=True`` when every chunk
        and every agent completed (or the diff was empty). Chunk/agent failures
        never raise out of this function; they are reported in the result.
    """
    started = time.perf_counter()
    started_wall = datetime.now(timezone.utc).isoformat(timespec="seconds")
    effective_settings = settings or get_settings()
    explicit_settings = settings is not None

    resolved_model = model
    if not resolved_model:
        if client is not None:
            resolved_model = client.model
        elif settings is not None:
            resolved_model = settings.ollama_model
        else:
            resolved_model = DEFAULT_OLLAMA_MODEL

    # Default path: build a context that contains the whole parsed diff so the
    # chunk planner (not a character cut-off) decides how it is divided.
    if max_diff_chars is not None:
        context = build_review_context(comparison, max_diff_chars=max_diff_chars)
        legacy_truncation_mode = True
    else:
        context = build_review_context(
            comparison, max_diff_chars=max(rendered_size(comparison.analysis) + 512, 1)
        )
        legacy_truncation_mode = False
    if context.is_empty:
        logger.info(
            "Review skipped: no changes between %s and %s.", context.base_label, context.target_label
        )
        empty_review = _empty_review(
            comparison, context, resolved_model, time.perf_counter() - started
        )
        return _persist_review_result(
            empty_review,
            comparison,
            effective_settings,
            source,
            started_wall,
            allow_implicit_default=explicit_settings,
            repository_info=repository_info,
        )

    if include_test_inspection:
        inspection = inspect_test_files(context, source)
    else:
        inspection = TestInspection(
            complete=False,
            limitations=(
                "Test file inspection was disabled for this review; missing-test claims are potential only.",
            ),
        )
    context = context.with_test_inspection(inspection)

    if llm is None:
        if client is None:
            client = OllamaClient(
                host=effective_settings.ollama_host,
                model=resolved_model,
                timeout=effective_settings.ollama_review_timeout,
            )
        llm = StructuredLLM(client, model=model)

    logger.info(
        "Starting AI review of %s -> %s (%d changed file(s), model=%s)",
        context.base_label,
        context.target_label,
        len(context.analysis.files),
        resolved_model,
    )

    if legacy_truncation_mode:
        # Explicit max_diff_chars keeps the Phase 3 single-context behavior.
        files, spans = describe_chunk_files(context.analysis.files)
        outcome = _execute_chunk(
            chunk_index=1,
            files=files,
            line_ranges=spans,
            char_count=rendered_size(context.analysis),
            budget_exceeded=False,
            context=context,
            llm=llm,
            model=resolved_model,
            settings=effective_settings,
        )
        review = _finalize_single_review(
            comparison,
            context,
            resolved_model,
            outcome,
            time.perf_counter() - started,
            resolved_model,
            effective_settings,
        )
    else:
        plan = plan_diff_chunks(
            comparison.analysis,
            max_chunk_chars=effective_settings.review_chunk_chars,
            overlap_chars=effective_settings.review_chunk_overlap_chars,
        )
        total_chunks = plan.chunk_count
        max_chunks = effective_settings.review_max_chunks
        if total_chunks == 1 and not plan.chunks[0].budget_exceeded:
            # Small diff: one chunk, same prompts and context as Phase 3.
            chunk = plan.chunks[0]
            outcome = _execute_chunk(
                chunk_index=1,
                files=tuple(chunk.files),
                line_ranges=chunk.line_ranges,
                char_count=chunk.char_count,
                budget_exceeded=False,
                context=context,
                llm=llm,
                model=resolved_model,
                settings=effective_settings,
            )
            review = _finalize_single_review(
                comparison,
                context,
                resolved_model,
                outcome,
                time.perf_counter() - started,
                resolved_model,
                effective_settings,
            )
        else:
            outcomes: list[_ChunkOutcome] = []
            for chunk in plan.chunks:
                if chunk.index > max_chunks:
                    outcomes.append(
                        _skipped_chunk_outcome(
                            chunk.index,
                            tuple(chunk.files),
                            chunk.line_ranges,
                            chunk.char_count,
                            chunk.budget_exceeded,
                            max_chunks,
                        )
                    )
                    logger.warning(
                        "Chunk %d skipped: REVIEW_MAX_CHUNKS=%d reached.", chunk.index, max_chunks
                    )
                    continue
                # A single oversized chunk is still rendered as chunk 1 of 1
                # without a multi-chunk marker; true multi-chunk reviews get
                # the "chunk N of M" prompt note.
                chunk_context = build_chunk_review_context(
                    context,
                    chunk.analysis,
                    chunk_index=chunk.index,
                    chunk_count=total_chunks if total_chunks > 1 else None,
                )
                outcomes.append(
                    _execute_chunk(
                        chunk_index=chunk.index,
                        files=tuple(chunk.files),
                        line_ranges=chunk.line_ranges,
                        char_count=chunk.char_count,
                        budget_exceeded=chunk.budget_exceeded,
                        context=chunk_context,
                        llm=llm,
                        model=resolved_model,
                        settings=effective_settings,
                    )
                )
            if len(outcomes) == 1:
                outcome = outcomes[0]
                assert outcome.context is not None
                review = _finalize_single_review(
                    comparison,
                    outcome.context,
                    resolved_model,
                    outcome,
                    time.perf_counter() - started,
                    resolved_model,
                    effective_settings,
                )
            else:
                review = _finalize_multi_review(
                    comparison,
                    context,
                    outcomes,
                    resolved_model,
                    time.perf_counter() - started,
                    max_chunks,
                    effective_settings,
                )

    logger.info(
        "AI review finished: complete=%s status=%s chunks=%d findings=%d failed=%s skipped=%s duration=%.1fs",
        review.complete,
        review.review_status.value,
        len(review.chunks),
        len(review.findings),
        ", ".join(review.failed_agents) or "none",
        ", ".join(review.skipped_agents) or "none",
        review.duration_seconds,
    )
    return _persist_review_result(
        review,
        comparison,
        effective_settings,
        source,
        started_wall,
        allow_implicit_default=explicit_settings,
        repository_info=repository_info,
    )
