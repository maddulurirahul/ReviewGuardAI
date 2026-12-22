"""Pasted-code review entry point (Phase 8).

Reuses the existing five-agent pipeline and persistence hook. Pasted code is
clearly labelled as ``pasted-code`` (never confused with a Git repository
review), no source code is executed, and test-file inspection is disabled
because there is no repository to inspect.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from reviewguard.agents.graph import run_review
from reviewguard.agents.llm import StructuredGenerator
from reviewguard.agents.schemas import FinalReview
from reviewguard.analysis.code_loader import (
    DEFAULT_LANGUAGE,
    CodeChange,
    PastedCodeError,
    build_pasted_code_comparison,
    load_changes,
    validate_pasted_code,
)
from reviewguard.config import Settings
from reviewguard.integrations.repository import CommitComparison, RepositoryInfo
from reviewguard.ollama_client import OllamaClient

PASTED_CODE_SOURCE = "pasted-code"
PASTED_CODE_REVIEW_TYPE = "pasted_code"
PASTED_CODE_REVIEW_LABEL = "Pasted code review"


@dataclass(frozen=True)
class PastedReviewResult:
    """Everything produced by a pasted-code review."""

    change: CodeChange
    comparison: CommitComparison
    review: FinalReview

    @property
    def review_type(self) -> str:
        return PASTED_CODE_REVIEW_TYPE

    @property
    def review_type_label(self) -> str:
        return PASTED_CODE_REVIEW_LABEL


def prepare_pasted_code(
    code: str | None,
    *,
    language: str = DEFAULT_LANGUAGE,
    file_name: str | None = None,
) -> tuple[CodeChange, CommitComparison]:
    """Validate pasted code and build its synthetic comparison (no LLM call)."""
    return build_pasted_code_comparison(code, language=language, file_name=file_name)


def pasted_code_repository_info(change: CodeChange) -> RepositoryInfo:
    """Repository metadata stored for a pasted-code review (never raw source)."""
    return RepositoryInfo(name=change.file_path, source=PASTED_CODE_SOURCE, location="")


def run_pasted_code_review(
    code: str | None,
    *,
    language: str = DEFAULT_LANGUAGE,
    file_name: str | None = None,
    settings: Settings | None = None,
    model: str | None = None,
    llm: StructuredGenerator | None = None,
    client: OllamaClient | None = None,
    max_diff_chars: int | None = None,
) -> PastedReviewResult:
    """Run the five-agent review on pasted code without executing it.

    Raises:
        PastedCodeError: when the input is empty, too large or invalid. No
            model is called in that case.
    """
    change, comparison = prepare_pasted_code(code, language=language, file_name=file_name)
    review = run_review(
        comparison,
        settings=settings,
        model=model,
        llm=llm,
        client=client,
        source=None,
        include_test_inspection=False,
        max_diff_chars=max_diff_chars,
        repository_info=pasted_code_repository_info(change),
    )
    return PastedReviewResult(change=change, comparison=comparison, review=review)


__all__ = [
    "PASTED_CODE_REVIEW_LABEL",
    "PASTED_CODE_REVIEW_TYPE",
    "PASTED_CODE_SOURCE",
    "PastedCodeError",
    "PastedReviewResult",
    "load_changes",
    "pasted_code_repository_info",
    "prepare_pasted_code",
    "run_pasted_code_review",
    "validate_pasted_code",
]
