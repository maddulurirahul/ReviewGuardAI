"""GitHub pull-request review preview and confirmation-gated publication (Phase 8).

The five-agent review pipeline runs unchanged on a PR's changed files. A local
``PullRequestReviewPreview`` is then built BEFORE anything can be sent to
GitHub:

* findings are mapped to inline comments only when the file has line-level
  diff data and the finding's line exists on that side of the diff,
* when a PR contains files without line details (binary/large) or a finding
  cannot be mapped reliably, inline comments are disabled and every finding is
  placed in the safe summary body instead - line locations are never invented,
* publishing happens only through :func:`publish_pr_review` with
  ``confirm=True`` and requires a user confirmation in the UI. The GitHub
  client rejects writes without explicit confirmation before any network call.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from reviewguard.agents.graph import run_review
from reviewguard.agents.llm import StructuredGenerator
from reviewguard.agents.schemas import FinalReview, ReviewFinding
from reviewguard.config import Settings
from reviewguard.integrations.github_client import (
    GitHubClient,
    GitHubConfirmationError,
    GitHubError,
    PullRequestInfo,
)
from reviewguard.integrations.repository import (
    CommitComparison,
    RepositoryInfo,
)

GITHUB_PR_SOURCE = "github-pr"
GITHUB_PR_REVIEW_TYPE = "github_pr"
GITHUB_PR_REVIEW_LABEL = "GitHub pull request review"


class PullRequestReviewPreview(BaseModel):
    """Local, non-secret preview of what would be submitted to GitHub."""

    model_config = ConfigDict(extra="ignore")

    pr_number: int = 0
    repository: str = ""
    pr_title: str = ""
    pr_url: str = ""
    base_sha: str = ""
    head_sha: str = ""
    review_status: str = ""
    complete: bool = False
    summary_body: str = ""
    inline_comments: list[dict[str, Any]] = Field(default_factory=list)
    unmapped_finding_ids: list[str] = Field(default_factory=list)
    fallback_to_summary: bool = False
    warnings: list[str] = Field(default_factory=list)
    files_reviewed: int = 0
    files_without_line_details: list[str] = Field(default_factory=list)
    finding_count: int = 0

    @property
    def inline_comment_count(self) -> int:
        return len(self.inline_comments)

    @property
    def inline_mapping_used(self) -> bool:
        return bool(self.inline_comments) and not self.fallback_to_summary


@dataclass(frozen=True)
class PullRequestReviewResult:
    """Fetched PR data, the completed review and its local publication preview."""

    pull_request: PullRequestInfo
    comparison: CommitComparison
    review: FinalReview
    preview: PullRequestReviewPreview

    @property
    def review_type(self) -> str:
        return GITHUB_PR_REVIEW_TYPE

    @property
    def review_type_label(self) -> str:
        return GITHUB_PR_REVIEW_LABEL


# ---------------------------------------------------------------------------
# Markdown helpers (plain text for GitHub review bodies, never HTML)
# ---------------------------------------------------------------------------
def _one_line(value: Any) -> str:
    return " ".join(str(value or "").split())


def _code_block(text: str, *, language: str = "text") -> str:
    """Fence text with a backtick run longer than any run inside it."""
    content = str(text or "")
    longest = 0
    run = 0
    for char in content:
        run = run + 1 if char == "`" else 0
        longest = max(longest, run)
    fence = "`" * max(3, longest + 1)
    return f"{fence}{language}\n{content}\n{fence}"


def _finding_heading(finding: ReviewFinding) -> str:
    return (
        f"[{_one_line(finding.severity.value).upper()}] {_one_line(finding.title)} "
        f"({_one_line(finding.category.value)}, {_one_line(finding.certainty.value)} certainty, "
        f"{finding.confidence:.0%} confidence)"
    )


def build_inline_comment_body(finding: ReviewFinding) -> str:
    """Build the Markdown body for one inline GitHub review comment."""
    parts = [
        f"**{_finding_heading(finding)}**",
        "",
        _one_line(finding.description),
    ]
    if finding.code_evidence:
        parts.extend(["", "**Code evidence:**", _code_block(finding.code_evidence)])
    if finding.recommended_fix:
        parts.extend(["", f"**Recommended fix:** {_one_line(finding.recommended_fix)}"])
    parts.extend(["", f"_AI-assisted finding {finding.id} from {_one_line(finding.source_agent or 'review agent')}._"])
    return "\n".join(parts).strip() + "\n"


def build_finding_summary_block(finding: ReviewFinding) -> str:
    """Build the Markdown block for one finding listed in the review body."""
    location = f"`{finding.file_path}:{finding.line}` ({finding.side.value} side)"
    parts = [
        f"#### {finding.id} - {_finding_heading(finding)}",
        "",
        f"**Location:** {location}",
        "",
        _one_line(finding.description),
    ]
    if finding.code_evidence:
        parts.extend(["", "**Code evidence:**", _code_block(finding.code_evidence)])
    if finding.recommended_fix:
        parts.extend(["", f"**Recommended fix:** {_one_line(finding.recommended_fix)}"])
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Preview building and safe inline mapping
# ---------------------------------------------------------------------------
def _line_sets(comparison: CommitComparison) -> dict[str, dict[str, Any]]:
    """Map file path -> {'target': set[int], 'base': set[int], 'has_lines': bool}."""
    result: dict[str, dict[str, Any]] = {}
    for file_diff in comparison.analysis.files:
        target_lines: set[int] = set()
        base_lines: set[int] = set()
        for hunk in file_diff.hunks:
            for line in hunk.lines:
                if line.new_line is not None:
                    target_lines.add(line.new_line)
                if line.old_line is not None:
                    base_lines.add(line.old_line)
        result[file_diff.path] = {
            "target": target_lines,
            "base": base_lines,
            "has_lines": bool(file_diff.hunks),
        }
    return result


def map_finding_to_inline_comment(
    finding: ReviewFinding,
    line_sets: dict[str, dict[str, Any]],
) -> dict[str, Any] | None:
    """Return a safe GitHub inline comment payload, or ``None`` when unmappable.

    A comment is produced only when the finding's file exists in the diff with
    line-level hunks and the finding's line exists on the requested side.
    """
    info = line_sets.get(finding.file_path)
    if not info or not info["has_lines"]:
        return None
    side_value = getattr(finding.side, "value", str(finding.side))
    if side_value == "target":
        line = finding.target_line if finding.target_line is not None else finding.line
        side = "RIGHT"
    else:
        line = finding.base_line if finding.base_line is not None else finding.line
        side = "LEFT"
    if not isinstance(line, int) or line < 1:
        return None
    if line not in info[side_value]:
        return None
    return {
        "path": finding.file_path,
        "line": line,
        "side": side,
        "body": build_inline_comment_body(finding),
    }


def _status_text(review: FinalReview) -> str:
    if review.empty_diff:
        return "EMPTY (no changes)"
    if review.complete:
        return "COMPLETE"
    return review.review_status.value.upper()


def _build_summary_body(
    *,
    repository: str,
    pr_number: int,
    pr_title: str,
    review: FinalReview,
    inline_comments: list[dict[str, Any]],
    unmapped_findings: list[ReviewFinding],
    fallback_to_summary: bool,
) -> str:
    lines: list[str] = ["## ReviewGuard AI review"]
    meta: list[str] = []
    pr_label = f"{repository} #{pr_number}" if repository and pr_number else (repository or f"PR #{pr_number}")
    if pr_label.strip():
        meta.append(f"**Pull request:** {_one_line(pr_label)}" + (f" - {_one_line(pr_title)}" if pr_title else ""))
    meta.append("**Review type:** GitHub pull request review (AI-assisted, local model)")
    meta.append(f"**Model:** {_one_line(review.model)}")
    meta.append(f"**Status:** {_status_text(review)}")
    meta.append(f"**Accepted findings:** {len(review.findings)}")
    lines.extend(["", "\n\n".join(meta), ""])

    if not review.complete and not review.empty_diff:
        missing = ", ".join(review.failed_agents + review.skipped_agents) or "unknown"
        lines.extend(
            [
                f"> **INCOMPLETE REVIEW:** {_one_line(missing)} did not complete. "
                "Do not treat this as a complete review.",
                "",
            ]
        )

    lines.extend(["### Summary", "", _one_line(review.summary) or "No summary was recorded.", ""])

    if review.key_risks:
        lines.extend(["### Key risks", ""])
        lines.extend(f"- {_one_line(risk)}" for risk in review.key_risks)
        lines.append("")
    if review.recommendations:
        lines.extend(["### Recommendations", ""])
        lines.extend(f"- {_one_line(item)}" for item in review.recommendations)
        lines.append("")

    if fallback_to_summary:
        lines.extend(
            [
                "### Findings (summary only)",
                "",
                "Inline line comments were not used because reliable line mapping was not available "
                "for every changed file; all findings are listed here instead.",
                "",
            ]
        )
        if not review.findings:
            lines.extend(["No findings were reported by the agents for this pull request.", ""])
        for finding in review.findings:
            lines.extend([build_finding_summary_block(finding), ""])
    else:
        if inline_comments:
            lines.extend(
                [
                    "### Inline comments",
                    "",
                    f"{len(inline_comments)} finding(s) are attached as inline comments on the changed lines.",
                    "",
                ]
            )
        if unmapped_findings:
            lines.extend(
                [
                    "### Findings not attached inline",
                    "",
                    "These findings could not be mapped to a changed line and are listed here instead:",
                    "",
                ]
            )
            for finding in unmapped_findings:
                lines.extend([build_finding_summary_block(finding), ""])
        if not inline_comments and not unmapped_findings and review.findings:
            lines.extend(["### Findings (summary only)", ""])
            for finding in review.findings:
                lines.extend([build_finding_summary_block(finding), ""])
        elif not review.findings:
            lines.extend(["No findings were reported by the agents for this pull request.", ""])

    if review.limitations:
        lines.extend(["### Limitations", ""])
        lines.extend(f"- {_one_line(item)}" for item in review.limitations)
        lines.append("")

    lines.extend(
        [
            "---",
            "Generated locally by ReviewGuard AI. This is an AI-assisted review; verify findings before acting on them.",
        ]
    )
    return "\n".join(lines).strip() + "\n"


def build_pr_review_preview(
    comparison: CommitComparison,
    review: FinalReview,
    pull_request: PullRequestInfo | None = None,
    *,
    repository: str = "",
    pr_number: int | None = None,
    pr_title: str = "",
    pr_url: str = "",
) -> PullRequestReviewPreview:
    """Build a local preview of the GitHub review submission (never publishes)."""
    if pull_request is not None:
        number = pull_request.number
        repo = repository or ""
        title = pull_request.title
        url = pull_request.html_url
        base_sha = pull_request.base_sha
        head_sha = pull_request.head_sha
    else:
        number = int(pr_number or 0)
        repo = repository
        title = pr_title
        url = pr_url
        base_sha = comparison.base.sha
        head_sha = comparison.target.sha

    files_without = [file_diff.path for file_diff in comparison.analysis.files_without_line_details]
    line_sets = _line_sets(comparison)
    warnings: list[str] = []
    fallback = bool(files_without)
    if files_without:
        warnings.append(
            "Some changed files have no line-by-line diff (binary or too large): "
            + ", ".join(files_without)
            + ". Inline comments were disabled and all findings are in the summary body."
        )

    inline_comments: list[dict[str, Any]] = []
    unmapped: list[ReviewFinding] = []
    if fallback:
        unmapped = list(review.findings)
    else:
        for finding in review.findings:
            mapped = map_finding_to_inline_comment(finding, line_sets)
            if mapped is None:
                unmapped.append(finding)
            else:
                inline_comments.append(mapped)
        if unmapped:
            warnings.append(
                f"{len(unmapped)} finding(s) could not be mapped to a changed line; "
                "they are listed in the summary body instead of inline comments."
            )

    summary_body = _build_summary_body(
        repository=repo,
        pr_number=number,
        pr_title=title,
        review=review,
        inline_comments=inline_comments,
        unmapped_findings=unmapped,
        fallback_to_summary=fallback,
    )
    return PullRequestReviewPreview(
        pr_number=number,
        repository=repo,
        pr_title=title,
        pr_url=url,
        base_sha=base_sha,
        head_sha=head_sha,
        review_status=_status_text(review).lower(),
        complete=bool(review.complete),
        summary_body=summary_body,
        inline_comments=inline_comments,
        unmapped_finding_ids=[finding.id for finding in unmapped],
        fallback_to_summary=fallback,
        warnings=warnings,
        files_reviewed=len(comparison.analysis.files),
        files_without_line_details=files_without,
        finding_count=len(review.findings),
    )


# ---------------------------------------------------------------------------
# Fetch + review + confirmation-gated publish
# ---------------------------------------------------------------------------
def prepare_pull_request(
    client: GitHubClient,
    number: int,
) -> tuple[PullRequestInfo, CommitComparison]:
    """Fetch PR metadata/files and build the standard comparison (no LLM call)."""
    return client.pull_request_comparison(number)


def run_pull_request_review(
    client: GitHubClient,
    number: int,
    *,
    settings: Settings | None = None,
    model: str | None = None,
    llm: StructuredGenerator | None = None,
    include_test_inspection: bool = True,
    max_diff_chars: int | None = None,
    pull_request: PullRequestInfo | None = None,
    comparison: CommitComparison | None = None,
) -> PullRequestReviewResult:
    """Review an accessible pull request with the five-agent pipeline.

    Test-file inspection uses the same authenticated ``client``. Nothing is
    written to GitHub by this function.
    """
    if pull_request is None or comparison is None:
        pull_request, comparison = prepare_pull_request(client, number)
    repository_info = RepositoryInfo(
        name=client.slug,
        source=GITHUB_PR_SOURCE,
        location=pull_request.html_url or client.web_url,
    )
    review = run_review(
        comparison,
        settings=settings,
        model=model,
        llm=llm,
        source=client if include_test_inspection else None,
        include_test_inspection=include_test_inspection,
        max_diff_chars=max_diff_chars,
        repository_info=repository_info,
    )
    preview = build_pr_review_preview(
        comparison,
        review,
        pull_request,
        repository=client.slug,
    )
    return PullRequestReviewResult(
        pull_request=pull_request,
        comparison=comparison,
        review=review,
        preview=preview,
    )


def publish_pr_review(
    client: GitHubClient,
    preview: PullRequestReviewPreview,
    *,
    confirm: bool = False,
) -> dict[str, Any]:
    """Publish ``preview`` to GitHub only when ``confirm is True``.

    Raises:
        GitHubConfirmationError: before any network call when confirmation is
            missing or not the literal boolean ``True``.
    """
    if confirm is not True:
        raise GitHubConfirmationError(
            "Publishing a review to GitHub requires explicit confirmation. "
            "Nothing was sent to GitHub."
        )
    if preview.pr_number < 1:
        raise GitHubError("The pull-request number is missing from the preview.")
    return client.publish_pull_request_review(
        preview.pr_number,
        body=preview.summary_body,
        comments=preview.inline_comments,
        commit_id=preview.head_sha or None,
        confirm=True,
    )


__all__ = [
    "GITHUB_PR_REVIEW_LABEL",
    "GITHUB_PR_REVIEW_TYPE",
    "GITHUB_PR_SOURCE",
    "GitHubConfirmationError",
    "PullRequestReviewPreview",
    "PullRequestReviewResult",
    "build_finding_summary_block",
    "build_inline_comment_body",
    "build_pr_review_preview",
    "map_finding_to_inline_comment",
    "prepare_pull_request",
    "publish_pr_review",
    "run_pull_request_review",
]
