"""Local Git repository integration.

``LocalGitRepository`` wraps a handful of read-only ``git`` commands so the
rest of the application can ask simple questions:

* Is this folder a Git repository?  (checked when the object is created)
* What are its branches and recent commits?
* Does this commit reference exist?
* What is the unified diff between two commits?

Only safe, read-only commands are used (``rev-parse``, ``for-each-ref``,
``log`` and ``diff``). No code from the repository is ever executed, and the
diff command runs with ``--no-ext-diff --no-textconv`` so that helper programs
configured inside a repository cannot run either. Git itself must be installed
and available on the PATH.
"""

from __future__ import annotations

import logging
import os
import subprocess
from pathlib import Path

from reviewguard.integrations.repository import (
    BranchInfo,
    CommitInfo,
    InvalidCommitError,
    InvalidRepositoryError,
    RepositoryError,
    RepositoryInfo,
    RepositorySource,
)

logger = logging.getLogger(__name__)

# Git separates log records and fields with these ASCII control characters.
_RECORD_SEP = "\x1e"
_FIELD_SEP = "\x00"
_LOG_FORMAT = "%H%x00%h%x00%s%x00%an%x00%aI%x00%B%x1e"

DEFAULT_TIMEOUT_SECONDS = 60.0
DIFF_TIMEOUT_SECONDS = 120.0
FILE_READ_TIMEOUT_SECONDS = 30.0
MAX_READ_CHARS = 500_000  # generous safety cap for read_file(); test inspection truncates much earlier


def _clean_repo_path(path: str) -> str | None:
    """Normalise a repository-relative path, or return None if it is unsafe."""
    cleaned = (path or "").replace("\\", "/").strip()
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    if not cleaned or cleaned.startswith("/") or ":" in cleaned:
        return None
    parts = [part for part in cleaned.split("/") if part not in ("", ".")]
    if not parts or any(part == ".." for part in parts):
        return None
    return "/".join(parts)


class LocalGitRepository(RepositorySource):
    """Read-only access to a Git repository on the local disk."""

    def __init__(self, path: str | Path, git_executable: str = "git") -> None:
        # Users often paste paths wrapped in quotes; be forgiving about that.
        raw_path = str(path).strip().strip('"').strip("'")
        if not raw_path:
            raise InvalidRepositoryError("Please enter the path to a Git repository.")

        self._git = git_executable
        candidate = Path(raw_path).expanduser()

        if not candidate.exists():
            raise InvalidRepositoryError(f"Path does not exist: {candidate}")
        if not candidate.is_dir():
            raise InvalidRepositoryError(f"Path is not a folder: {candidate}")

        # Make the path absolute so it can be used both as git's working
        # directory and in the "-C <path>" argument (a relative path would
        # otherwise be applied twice).
        candidate = candidate.resolve()

        # Ask git for the repository root. This also works when the user
        # points at a sub-folder of the repository.
        result = self._run_git("rev-parse", "--show-toplevel", cwd=candidate, check=False)
        toplevel = result.stdout.strip()
        if result.returncode != 0 or not toplevel:
            detail = result.stderr.strip() or result.stdout.strip()
            message = f"'{candidate}' is not a Git repository."
            if detail:
                message += f" Git reported: {detail}"
            raise InvalidRepositoryError(message)

        self.root = Path(toplevel).resolve()
        logger.info("Opened local Git repository at %s", self.root)

    # -- running git --------------------------------------------------------
    def _run_git(
        self,
        *args: str,
        cwd: Path | None = None,
        check: bool = True,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> subprocess.CompletedProcess[str]:
        """Run ``git`` with ``args`` inside the repository and capture output."""
        work_dir = Path(cwd or self.root).resolve()
        command = [self._git, "-C", str(work_dir), "-c", "core.quotepath=false", *args]
        env = os.environ.copy()
        env["GIT_TERMINAL_PROMPT"] = "0"  # never wait for a username/password prompt

        try:
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                env=env,
                cwd=str(work_dir),
            )
        except FileNotFoundError as exc:
            raise RepositoryError(
                "Git is not installed or could not be found. Install Git from "
                "https://git-scm.com/downloads and make sure 'git' is on your PATH."
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise RepositoryError(f"Git command timed out after {timeout:g} seconds: git {args[0]}") from exc
        except OSError as exc:
            raise RepositoryError(f"Could not start Git: {exc}") from exc

        if check and result.returncode != 0:
            detail = (result.stderr or result.stdout).strip()
            raise RepositoryError(f"Git command failed (git {args[0]}): {detail or 'unknown error'}")
        return result

    # -- helpers ------------------------------------------------------------
    def _resolve_sha(self, ref: str) -> str | None:
        """Return the full commit SHA for ``ref``, or None if it does not exist."""
        cleaned = ref.strip()
        if not cleaned or cleaned.startswith("-") or any(ch.isspace() for ch in cleaned):
            return None
        result = self._run_git("rev-parse", "--verify", "--quiet", f"{cleaned}^{{commit}}", check=False)
        output = result.stdout.strip()
        if result.returncode != 0 or not output:
            return None
        return output.splitlines()[0].strip()

    def _current_branch(self) -> str | None:
        """Return the checked-out branch name, or None for a detached HEAD."""
        try:
            result = self._run_git("symbolic-ref", "--short", "-q", "HEAD", check=False)
        except RepositoryError:
            return None
        name = result.stdout.strip()
        return name if result.returncode == 0 and name else None

    def _log_commits(self, revision: str, limit: int) -> list[CommitInfo]:
        """Run ``git log`` for ``revision`` and parse the commits."""
        if limit <= 0:
            return []
        if revision.startswith("-"):
            raise RepositoryError(f"Invalid revision: '{revision}'.")

        result = self._run_git(
            "log",
            f"--max-count={int(limit)}",
            f"--format={_LOG_FORMAT}",
            revision,
            "--",
        )
        commits: list[CommitInfo] = []
        for record in result.stdout.split(_RECORD_SEP):
            record = record.lstrip("\r\n")
            if not record.strip():
                continue
            fields = record.split(_FIELD_SEP)
            if len(fields) < 6:
                logger.warning("Skipped a commit record that could not be parsed.")
                continue
            message = fields[5].strip()
            commits.append(
                CommitInfo(
                    sha=fields[0].strip(),
                    title=fields[2].strip() or "(no commit message)",
                    author=fields[3].strip() or "Unknown",
                    date=fields[4].strip(),
                    message=message,
                )
            )
        return commits[:limit]

    # -- RepositorySource interface ------------------------------------------
    def get_info(self) -> RepositoryInfo:
        """Return the repository name, root folder and current branch."""
        return RepositoryInfo(
            name=self.root.name,
            source="local",
            location=str(self.root),
            default_branch=self._current_branch(),
        )

    def list_branches(self) -> list[BranchInfo]:
        """Return all local branches, with the checked-out branch first."""
        result = self._run_git(
            "for-each-ref",
            "--format=%(refname:short)%00%(objectname)%00%(HEAD)",
            "refs/heads",
        )
        branches: list[BranchInfo] = []
        for line in result.stdout.splitlines():
            if not line.strip():
                continue
            parts = line.split(_FIELD_SEP)
            if len(parts) < 3:
                continue
            name, sha, head_mark = parts[0], parts[1], parts[2].strip()
            branches.append(BranchInfo(name=name, commit_sha=sha or None, is_default=head_mark == "*"))
        branches.sort(key=lambda branch: (not branch.is_default, branch.name.lower()))
        return branches

    def list_commits(self, limit: int = 20, branch: str | None = None) -> list[CommitInfo]:
        """Return up to ``limit`` commits of ``branch`` (HEAD by default)."""
        revision = (branch or "HEAD").strip() or "HEAD"
        if self._resolve_sha(revision) is None:
            # A brand-new repository has no commits yet, so neither HEAD nor
            # its unborn branch (for example "main") can be resolved. Asking
            # for that branch is fine and simply means "no history yet".
            if branch is None or revision == self._current_branch():
                return []
            raise RepositoryError(f"Branch or revision not found: '{branch}'.")
        return self._log_commits(revision, limit)

    def resolve_commit(self, ref: str) -> CommitInfo:
        """Validate ``ref`` and return its commit details."""
        cleaned = (ref or "").strip()
        if not cleaned:
            raise InvalidCommitError("Please enter a commit reference.")
        if cleaned.startswith("-") or any(ch.isspace() for ch in cleaned):
            raise InvalidCommitError(f"'{cleaned}' is not a valid commit reference.")

        sha = self._resolve_sha(cleaned)
        if sha is None:
            raise InvalidCommitError(
                f"Unknown commit reference '{cleaned}'. Use a commit SHA, branch name or tag "
                "that exists in this repository."
            )
        commits = self._log_commits(sha, 1)
        if not commits:
            raise InvalidCommitError(f"Could not read commit details for '{cleaned}'.")
        return commits[0]

    def get_parents(self, ref: str) -> list[str]:
        """Return the parent commit SHAs of ``ref`` (read-only)."""
        sha = self._resolve_sha((ref or "").strip())
        if sha is None:
            raise InvalidCommitError(f"Unknown commit reference '{ref}'.")
        result = self._run_git("rev-list", "--parents", "-n", "1", sha)
        parts = result.stdout.strip().split()
        return parts[1:] if len(parts) > 1 else []

    # -- read-only file access (used by the Phase 3 test inspection) ---------
    def list_files(self, ref: str = "HEAD") -> list[str]:
        """Return every file path in the repository at ``ref`` (read-only)."""
        sha = self._resolve_sha((ref or "").strip())
        if sha is None:
            raise InvalidCommitError(f"Unknown commit reference '{ref}'.")
        result = self._run_git(
            "ls-tree",
            "-r",
            "--name-only",
            "-z",
            sha,
            "--",
            timeout=FILE_READ_TIMEOUT_SECONDS,
        )
        return [path for path in result.stdout.split("\x00") if path]

    def read_file(self, path: str, ref: str = "HEAD") -> str | None:
        """Return the text content of ``path`` at ``ref``, or None if unavailable.

        Only paths inside the repository tree are accepted. The file is read
        from the Git object database (``git show <commit>:<path>``); nothing is
        checked out, executed or written.
        """
        cleaned = _clean_repo_path(path)
        if cleaned is None:
            return None
        sha = self._resolve_sha((ref or "").strip())
        if sha is None:
            raise InvalidCommitError(f"Unknown commit reference '{ref}'.")
        result = self._run_git(
            "show",
            f"{sha}:{cleaned}",
            check=False,
            timeout=FILE_READ_TIMEOUT_SECONDS,
        )
        if result.returncode != 0:
            return None
        return result.stdout[:MAX_READ_CHARS]

    def get_diff(self, base_ref: str, target_ref: str) -> str:
        """Return the unified diff that turns ``base_ref`` into ``target_ref``."""
        base_sha = self._resolve_sha(base_ref)
        if base_sha is None:
            raise InvalidCommitError(f"Unknown base commit reference '{base_ref}'.")
        target_sha = self._resolve_sha(target_ref)
        if target_sha is None:
            raise InvalidCommitError(f"Unknown target commit reference '{target_ref}'.")
        if base_sha == target_sha:
            return ""

        result = self._run_git(
            "diff",
            "--no-color",
            "--no-ext-diff",
            "--no-textconv",
            "--find-renames",
            "--unified=3",
            "--src-prefix=a/",
            "--dst-prefix=b/",
            "--submodule=short",
            base_sha,
            target_sha,
            "--",
            timeout=DIFF_TIMEOUT_SECONDS,
        )
        return result.stdout


def is_git_repository(path: str | Path) -> bool:
    """Return True when ``path`` points to (or into) a Git repository."""
    try:
        LocalGitRepository(path)
    except RepositoryError:
        return False
    return True
