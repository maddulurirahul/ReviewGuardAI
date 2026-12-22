"""Shared data model and interface for repository sources.

Both the local Git integration (``git_manager.py``) and the GitHub integration
(``github_client.py``) speak the same small language: they return
``RepositoryInfo``, ``BranchInfo`` and ``CommitInfo`` objects and they know how
to validate a commit reference and produce a unified diff between two commits.

Keeping the shared pieces here avoids duplicating code in the two backends.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass

from reviewguard.analysis.diff_analyzer import DiffAnalysis, analyze_diff

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Errors (all inherit from RepositoryError so the UI can catch them in one go)
# ---------------------------------------------------------------------------
class RepositoryError(Exception):
    """Base class for every repository related problem."""


class InvalidRepositoryError(RepositoryError):
    """The path or URL does not point to a usable repository."""


class InvalidCommitError(RepositoryError):
    """A commit reference is empty, malformed or does not exist."""


class GitCommandError(RepositoryError):
    """A git command failed or timed out."""


# ---------------------------------------------------------------------------
# Data objects
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RepositoryInfo:
    """General information about the loaded repository."""

    name: str
    source: str  # "local" or "github"
    location: str  # folder path (local) or URL (github)
    default_branch: str | None = None
    description: str | None = None
    web_url: str | None = None
    stars: int | None = None


@dataclass(frozen=True)
class BranchInfo:
    """One branch of the repository."""

    name: str
    commit_sha: str | None = None
    is_default: bool = False


@dataclass(frozen=True)
class CommitInfo:
    """One commit in the repository history."""

    sha: str
    title: str
    author: str
    date: str  # ISO-8601 date string as reported by git / GitHub
    message: str = ""
    web_url: str | None = None

    @property
    def short_sha(self) -> str:
        """First 7 characters of the SHA - the usual short form."""
        return self.sha[:7]


@dataclass(frozen=True)
class CommitComparison:
    """Everything we know after comparing a base commit with a target commit."""

    base: CommitInfo
    target: CommitInfo
    raw_diff: str
    analysis: DiffAnalysis


# ---------------------------------------------------------------------------
# Interface every repository source implements
# ---------------------------------------------------------------------------
class RepositorySource(ABC):
    """Common interface for local Git repositories and GitHub repositories."""

    @abstractmethod
    def get_info(self) -> RepositoryInfo:
        """Return basic information about the repository."""

    @abstractmethod
    def list_branches(self) -> list[BranchInfo]:
        """Return the branches of the repository (default branch first)."""

    @abstractmethod
    def list_commits(self, limit: int = 20, branch: str | None = None) -> list[CommitInfo]:
        """Return the most recent commits, newest first."""

    @abstractmethod
    def resolve_commit(self, ref: str) -> CommitInfo:
        """Validate ``ref`` (SHA, branch, tag, ...) and return its commit data."""

    @abstractmethod
    def get_diff(self, base_ref: str, target_ref: str) -> str:
        """Return a unified diff that turns ``base_ref`` into ``target_ref``."""


# ---------------------------------------------------------------------------
# High level helper used by the UI and by tests
# ---------------------------------------------------------------------------
def compare_commits(source: RepositorySource, base_ref: str, target_ref: str) -> CommitComparison:
    """Compare two commit references and return the structured diff analysis.

    Both references are validated first; an ``InvalidCommitError`` is raised if
    either of them does not exist. Comparing a commit with itself is allowed
    and returns an empty analysis.
    """
    base = source.resolve_commit(base_ref)
    target = source.resolve_commit(target_ref)

    if base.sha == target.sha:
        raw_diff = ""
    else:
        raw_diff = source.get_diff(base.sha, target.sha)

    analysis = analyze_diff(raw_diff)
    logger.info(
        "Compared %s (%s) -> %s (%s): %d file(s) changed, +%d/-%d lines",
        base.short_sha,
        base.title,
        target.short_sha,
        target.title,
        len(analysis.files),
        analysis.total_added_lines,
        analysis.total_removed_lines,
    )
    return CommitComparison(base=base, target=target, raw_diff=raw_diff, analysis=analysis)
