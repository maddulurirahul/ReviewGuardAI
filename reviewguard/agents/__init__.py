"""Multi-agent AI review engine (Phase 3) with diff chunking (Phase 4).

The engine runs five agents with LangGraph:

    Change Understanding -> Security Review -> Error Handling Review
        -> Test Coverage Review -> Final Review

Large diffs are split into chunks (``reviewguard.analysis.chunking``), each
chunk runs the five agents independently with retries, and findings are
merged and deduplicated across chunks. Phase 5 adds deterministic evidence
validation, calibration, duplicate/overlap detection, finding caps and an
auditable set of quality decisions in ``reviewguard.agents.quality``.

Public entry point: :func:`reviewguard.agents.graph.run_review`.
"""

from reviewguard.agents.base import AgentFindings, AgentRequest, BaseReviewAgent, LLMFindingAgent
from reviewguard.agents.change_understanding import ChangeUnderstandingAgent
from reviewguard.agents.error_handling_agent import ErrorHandlingReviewAgent
from reviewguard.agents.final_review_agent import FinalReviewAgent
from reviewguard.agents.graph import AGENT_NAMES, ReviewPipeline, build_review_graph, run_review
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
    FindingCategory,
    LineSide,
    RejectedFinding,
    ReviewFinding,
    ReviewStatus,
    Severity,
)
from reviewguard.agents.security_agent import SecurityReviewAgent
from reviewguard.agents.test_coverage_agent import TestCoverageReviewAgent

__all__ = [
    "AGENT_NAMES",
    "AgentError",
    "AgentFindings",
    "AgentRequest",
    "AgentRun",
    "AgentStatus",
    "BaseReviewAgent",
    "Certainty",
    "ChangeUnderstanding",
    "ChangeUnderstandingAgent",
    "ChunkLineRange",
    "ChunkRun",
    "ChunkStatus",
    "ErrorHandlingReviewAgent",
    "FileSummary",
    "FinalReview",
    "FinalReviewAgent",
    "FindingCategory",
    "LLMFindingAgent",
    "LineSide",
    "RejectedFinding",
    "ReviewFinding",
    "ReviewPipeline",
    "ReviewStatus",
    "SecurityReviewAgent",
    "Severity",
    "TestCoverageReviewAgent",
    "build_review_graph",
    "run_review",
]
