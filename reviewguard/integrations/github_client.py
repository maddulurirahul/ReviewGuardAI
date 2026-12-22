"""GitHub integration (GitHub REST API v3) for public and private repositories.

``GitHubClient`` reads repository, commit and pull-request data with plain
``requests`` calls. Public repositories need no GitHub account, token or paid
API; an optional token (``GITHUB_TOKEN`` in ``.env``) raises the hourly request
limit and enables access to private repositories the token can read.

Implemented features:
  * parse GitHub repository URLs (and ``owner/repo`` shorthand),
  * repository information, branches and recent commits,
  * validate commit references (SHA, branch, tag),
  * build a unified diff from GitHub's compare API for two commits,
  * read pull-request metadata, changed files and a unified PR diff,
  * publish a PR review ONLY after explicit confirmation (never automatically).

GitHub's unauthenticated rate limit (60 requests per hour per IP address),
private-repository permission problems and network failures are turned into
clear, typed errors. Tokens are only kept in memory and request headers; they
are never logged, included in error messages, persisted or displayed.
"""

from __future__ import annotations

import base64
import logging
import math
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import quote, urlparse

import requests

from reviewguard.analysis.diff_analyzer import analyze_diff
from reviewguard.integrations.repository import (
    BranchInfo,
    CommitComparison,
    CommitInfo,
    InvalidCommitError,
    InvalidRepositoryError,
    RepositoryError,
    RepositoryInfo,
    RepositorySource,
)

logger = logging.getLogger(__name__)

API_BASE_URL = "https://api.github.com"
DEFAULT_TIMEOUT_SECONDS = 15.0
MAX_PAGES = 10  # safety stop for paginated endpoints (10 x 100 entries)
PER_PAGE = 100

_OWNER_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?$")
_REPO_RE = re.compile(r"^[A-Za-z0-9._-]+$")


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------
class GitHubError(RepositoryError):
    """Base class for every GitHub related problem."""


class GitHubNetworkError(GitHubError):
    """GitHub could not be reached (offline, DNS problem, timeout, ...)."""


class GitHubRateLimitError(GitHubError):
    """The GitHub API rate limit was exceeded."""

    def __init__(self, message: str, reset_at: datetime | None = None) -> None:
        super().__init__(message)
        self.reset_at = reset_at


class GitHubNotFoundError(GitHubError):
    """GitHub answered 404: the repository or resource does not exist (or is private)."""


class GitHubApiError(GitHubError):
    """GitHub answered with an unexpected HTTP status."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class GitHubConfirmationError(GitHubError):
    """Publishing to GitHub was attempted without explicit user confirmation."""


class InvalidPullRequestError(GitHubError):
    """The pull-request number is missing or malformed."""


@dataclass(frozen=True)
class PullRequestInfo:
    """Non-secret metadata for one GitHub pull request."""

    number: int
    title: str
    state: str = ""
    html_url: str = ""
    author: str = ""
    base_ref: str = ""
    base_sha: str = ""
    head_ref: str = ""
    head_sha: str = ""
    base_label: str = ""
    head_label: str = ""
    draft: bool = False
    merged: bool = False
    created_at: str = ""
    updated_at: str = ""
    changed_files: int = 0
    additions: int = 0
    deletions: int = 0
    body: str = ""

    @property
    def label(self) -> str:
        return f"PR #{self.number}: {self.title}" if self.title else f"PR #{self.number}"


def redact_secrets(text: Any, *secrets: str | None) -> str:
    """Replace any known secret values in ``text`` with ``[REDACTED]``."""
    result = "" if text is None else str(text)
    for secret in secrets:
        if secret and str(secret) in result:
            result = result.replace(str(secret), "[REDACTED]")
    return result


# ---------------------------------------------------------------------------
# URL parsing
# ---------------------------------------------------------------------------
def parse_github_url(repo_url: str) -> tuple[str, str]:
    """Return ``(owner, repo)`` for a GitHub repository URL or ``owner/repo``.

    Accepted forms::

        https://github.com/owner/repo
        https://github.com/owner/repo/
        https://github.com/owner/repo.git
        https://github.com/owner/repo/tree/main
        github.com/owner/repo
        owner/repo

    Raises:
        InvalidRepositoryError: when the text is not a GitHub repository.
    """
    text = (repo_url or "").strip()
    if not text:
        raise InvalidRepositoryError("Please enter a GitHub repository URL, for example https://github.com/owner/repo.")

    # Bare "owner/repo" shorthand (no scheme, no host).
    if "://" not in text and not text.lower().startswith(("github.com/", "www.github.com/")):
        if text.startswith(("git@", "ssh://")):
            raise InvalidRepositoryError("Only https://github.com/owner/repo URLs are supported (SSH URLs are not).")
        parts = [part for part in text.strip("/").split("/") if part]
        if len(parts) != 2:
            raise InvalidRepositoryError(
                f"'{text}' is not a valid GitHub repository. Use https://github.com/owner/repo."
            )
        owner, repo = parts
    else:
        if "://" not in text:
            text = f"https://{text}"
        parsed = urlparse(text)
        host = (parsed.hostname or "").lower()
        if host not in ("github.com", "www.github.com"):
            raise InvalidRepositoryError(
                f"'{repo_url}' is not a GitHub URL. ReviewGuard AI supports public repositories on github.com."
            )
        if parsed.scheme not in ("http", "https"):
            raise InvalidRepositoryError("Only https://github.com/owner/repo URLs are supported.")
        parts = [part for part in parsed.path.split("/") if part]
        if len(parts) < 2:
            raise InvalidRepositoryError(
                f"'{repo_url}' is missing the repository name. Use https://github.com/owner/repo."
            )
        owner, repo = parts[0], parts[1]

    if repo.lower().endswith(".git"):
        repo = repo[:-4]
    if not owner or not repo or not _OWNER_RE.match(owner) or not _REPO_RE.match(repo) or repo in (".", ".."):
        raise InvalidRepositoryError(f"'{repo_url}' is not a valid GitHub repository URL.")
    return owner, repo


# ---------------------------------------------------------------------------
# Turning GitHub's compare response into a standard unified diff
# ---------------------------------------------------------------------------
def github_files_to_unified_diff(files: list[Any]) -> str:
    """Build git-style unified diff text from the ``files`` list of GitHub's compare API.

    Each GitHub file entry has a ``filename``, ``status`` and (when the file is
    text and small enough) a ``patch`` containing its hunks. We wrap every
    entry in the usual ``diff --git`` headers so the diff analyzer can read it
    exactly like the output of ``git diff``. Files without a ``patch`` (binary
    files or very large changes) keep their headers and simply have no hunks.
    """
    parts: list[str] = []
    for entry in files:
        if not isinstance(entry, dict):
            continue
        filename = entry.get("filename")
        if not isinstance(filename, str) or not filename:
            continue

        api_status = str(entry.get("status") or "modified").lower()
        if api_status == "unchanged":
            continue
        previous = entry.get("previous_filename")
        previous = previous if isinstance(previous, str) and previous else None

        lines: list[str] = []
        old_path: str | None = filename
        new_path: str | None = filename

        if api_status == "added":
            old_path = None
            lines += [f"diff --git a/{filename} b/{filename}", "new file mode 100644"]
        elif api_status == "removed":
            new_path = None
            lines += [f"diff --git a/{filename} b/{filename}", "deleted file mode 100644"]
        elif api_status == "renamed":
            old_path = previous or filename
            lines += [
                f"diff --git a/{old_path} b/{new_path}",
                f"rename from {old_path}",
                f"rename to {new_path}",
            ]
        elif api_status == "copied":
            # A copy behaves like an added file for review purposes.
            old_path = None
            lines += [f"diff --git a/{previous or filename} b/{filename}", "new file mode 100644"]
        else:  # "modified", "changed"
            lines += [f"diff --git a/{filename} b/{filename}"]

        patch = entry.get("patch")
        if isinstance(patch, str) and patch.strip():
            lines.append(f"--- a/{old_path}" if old_path is not None else "--- /dev/null")
            lines.append(f"+++ b/{new_path}" if new_path is not None else "+++ /dev/null")
            lines.append(patch.rstrip("\n"))

        parts.append("\n".join(lines) + "\n")

    return "".join(parts)


# ---------------------------------------------------------------------------
# Rate limit helpers
# ---------------------------------------------------------------------------
def _parse_rate_limit_reset(headers: Any) -> datetime | None:
    """Read ``Retry-After`` or ``X-RateLimit-Reset`` and return an aware UTC datetime."""
    retry_after = headers.get("Retry-After")
    if retry_after is not None:
        try:
            seconds = int(str(retry_after).strip())
        except ValueError:
            seconds = None
        if seconds is not None:
            return datetime.now(timezone.utc) + timedelta(seconds=max(seconds, 0))

    reset_header = headers.get("X-RateLimit-Reset")
    if reset_header is not None:
        try:
            return datetime.fromtimestamp(int(str(reset_header).strip()), tz=timezone.utc)
        except (ValueError, OverflowError, OSError):
            return None
    return None


def _rate_limit_message(reset_at: datetime | None, has_token: bool) -> str:
    """Build a human readable rate limit explanation."""
    if has_token:
        message = "GitHub API rate limit exceeded. Your GITHUB_TOKEN's request limit for this hour has been used up."
    else:
        message = (
            "GitHub API rate limit exceeded. Without a token GitHub allows 60 requests per hour "
            "per IP address. Add an optional GITHUB_TOKEN to your .env file for 5,000 requests per hour."
        )
    if reset_at is not None:
        if reset_at <= datetime.now(timezone.utc):
            message += " The limit should reset any moment - please try again."
        else:
            local_time = reset_at.astimezone().strftime("%H:%M")
            minutes = max(1, math.ceil((reset_at - datetime.now(timezone.utc)).total_seconds() / 60))
            message += f" The limit resets at {local_time} local time (in about {minutes} minute(s))."
    return message


# ---------------------------------------------------------------------------
# The client
# ---------------------------------------------------------------------------
class GitHubClient(RepositorySource):
    """Read-only client for public GitHub repositories."""

    def __init__(
        self,
        repo_url: str,
        token: str | None = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        session: requests.Session | None = None,
        api_base_url: str = API_BASE_URL,
    ) -> None:
        self.owner, self.repo = parse_github_url(repo_url)
        self.slug = f"{self.owner}/{self.repo}"
        self.web_url = f"https://github.com/{self.slug}"
        self.token = (token or "").strip() or None
        self.timeout = timeout
        self.api_base_url = api_base_url.rstrip("/")
        self._session = session if session is not None else requests.Session()
        self._info_cache: RepositoryInfo | None = None
        self._file_cache: dict[tuple[str, str], str | None] = {}

        self._headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "ReviewGuardAI",
        }
        if self.token:
            self._headers["Authorization"] = f"Bearer {self.token}"
        logger.info("Created GitHub client for %s (authenticated=%s)", self.slug, bool(self.token))

    def __repr__(self) -> str:
        # Never include the token or request headers in repr/debug output.
        return (
            f"GitHubClient(repo={self.slug!r}, authenticated={bool(self.token)}, "
            f"timeout={self.timeout!r})"
        )

    def _redact(self, text: Any) -> str:
        return redact_secrets(text, self.token)

    # -- low level HTTP -----------------------------------------------------
    def _url(self, path: str) -> str:
        return f"{self.api_base_url}{path}"

    def _repo_not_found_message(self) -> str:
        message = (
            f"GitHub repository '{self.slug}' was not found. Check the URL and make sure the "
            "repository exists and is public."
        )
        if self.token:
            message += (
                " If this is a private repository, check that GITHUB_TOKEN is valid, has not expired "
                "and has 'repo' access to it."
            )
        else:
            message += (
                " Private repositories require a GITHUB_TOKEN in .env with 'repo' access and have to "
                "exist; without a token GitHub hides private repositories as not found."
            )
        return message

    def _network_error(self, exc: Exception) -> GitHubError:
        if isinstance(exc, requests.Timeout):
            logger.warning("GitHub request timed out")
            return GitHubNetworkError(
                f"GitHub did not respond within {self.timeout:g} seconds. Check your internet connection and try again."
            )
        if isinstance(exc, requests.ConnectionError):
            logger.warning("Could not connect to GitHub: %s", self._redact(str(exc)))
            return GitHubNetworkError(
                "Could not connect to GitHub. Check your internet connection and try again."
            )
        logger.warning("GitHub request failed: %s", self._redact(str(exc)))
        return GitHubNetworkError(f"Request to GitHub failed: {self._redact(str(exc))}")

    def _request(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        not_found_message: str | None = None,
    ) -> tuple[Any, requests.Response]:
        """Send a GET request and return ``(decoded_json, response)``."""
        try:
            response = self._session.get(url, params=params, headers=self._headers, timeout=self.timeout)
        except requests.RequestException as exc:
            raise self._network_error(exc) from exc

        self._raise_for_status(response, not_found_message)

        try:
            data = response.json()
        except ValueError as exc:
            raise GitHubError("GitHub returned a response that could not be read (invalid JSON).") from exc
        return data, response

    def _post_json(self, url: str, payload: dict[str, Any]) -> tuple[Any, requests.Response]:
        """Send a POST request; only called by the confirmation-gated publish method."""
        try:
            response = self._session.post(
                url, json=payload, headers=self._headers, timeout=self.timeout
            )
        except requests.RequestException as exc:
            raise self._network_error(exc) from exc

        self._raise_for_status(response, None)

        try:
            data = response.json()
        except ValueError as exc:
            raise GitHubError("GitHub returned a response that could not be read (invalid JSON).") from exc
        return data, response

    def _raise_for_status(self, response: requests.Response, not_found_message: str | None) -> None:
        """Translate HTTP error statuses into our typed exceptions."""
        status = int(response.status_code)
        if 200 <= status < 300:
            return

        headers = getattr(response, "headers", {}) or {}
        remaining = headers.get("X-RateLimit-Remaining")
        retry_after = headers.get("Retry-After")
        if status == 429 or (status == 403 and (str(remaining) == "0" or retry_after is not None)):
            reset_at = _parse_rate_limit_reset(headers)
            logger.warning("GitHub API rate limit exceeded (status=%s, reset_at=%s)", status, reset_at)
            raise GitHubRateLimitError(_rate_limit_message(reset_at, self.token is not None), reset_at=reset_at)

        detail = self._redact(self._error_detail(response))
        if status == 404:
            raise GitHubNotFoundError(not_found_message or f"GitHub could not find the requested resource in {self.slug}.")
        if status == 401:
            message = "GitHub refused the request (HTTP 401)."
            if self.token:
                message += (
                    " GITHUB_TOKEN is invalid or has expired. Create a new token with access to this "
                    "repository (private repositories need a token with 'repo' scope)."
                )
            else:
                message += (
                    " A GITHUB_TOKEN is required to access private repositories; public repositories "
                    "work without a token."
                )
            raise GitHubApiError(f"{message} {detail}".strip(), status_code=status)
        if status == 403:
            message = "GitHub refused the request (HTTP 403)."
            if self.token:
                message += (
                    " GITHUB_TOKEN may be missing the permissions/scope needed for this repository or "
                    "action (private repositories need 'repo' access, and some accounts or organizations "
                    "require additional approval)."
                )
            else:
                message += (
                    " This repository may be private or the action may need permissions. For private "
                    "repositories set GITHUB_TOKEN in .env with 'repo' access."
                )
            raise GitHubApiError(f"{message} {detail}".strip(), status_code=status)
        raise GitHubApiError(
            f"GitHub returned an error (HTTP {status}). {detail}".strip(), status_code=status
        )

    @staticmethod
    def _error_detail(response: requests.Response) -> str:
        """Extract the ``message`` field from a GitHub error body (best effort)."""
        try:
            payload = response.json()
        except Exception:
            return ""
        if isinstance(payload, dict) and payload.get("message"):
            return f"GitHub says: {str(payload['message'])[:300]}"
        return ""

    def _get_paginated(
        self,
        url: str,
        params: dict[str, Any] | None,
        not_found_message: str | None = None,
    ) -> list[Any]:
        """Follow GitHub's ``Link: rel="next"`` pagination and collect list items."""
        results: list[Any] = []
        next_url: str | None = url
        next_params: dict[str, Any] | None = params
        for _ in range(MAX_PAGES):
            data, response = self._request(
                next_url, params=next_params, not_found_message=not_found_message
            )
            if not isinstance(data, list):
                raise GitHubError("GitHub returned an unexpected response (expected a list).")
            results.extend(data)
            links = getattr(response, "links", None) or {}
            next_url = (links.get("next") or {}).get("url")
            if not next_url:
                return results
            next_params = None  # the "next" URL already contains its query string
        logger.warning("Stopped reading GitHub pages after %d pages for %s", MAX_PAGES, self.slug)
        return results

    # -- JSON mapping -------------------------------------------------------
    def _commit_from_json(self, item: Any) -> CommitInfo | None:
        """Convert one commit object from the GitHub API into a CommitInfo."""
        if not isinstance(item, dict) or not isinstance(item.get("sha"), str):
            return None
        commit = item.get("commit") if isinstance(item.get("commit"), dict) else {}
        author_info = commit.get("author") if isinstance(commit.get("author"), dict) else {}
        message = str(commit.get("message") or "").strip()
        first_line = message.splitlines()[0].strip() if message else ""
        github_user = item.get("author") if isinstance(item.get("author"), dict) else {}
        author = author_info.get("name") or github_user.get("login") or "Unknown"
        return CommitInfo(
            sha=item["sha"],
            title=first_line or "(no commit message)",
            author=str(author),
            date=str(author_info.get("date") or ""),
            message=message,
            web_url=item.get("html_url") if isinstance(item.get("html_url"), str) else None,
        )

    # -- RepositorySource interface ------------------------------------------
    def get_info(self) -> RepositoryInfo:
        """Return repository details from ``GET /repos/{owner}/{repo}``."""
        if self._info_cache is not None:
            return self._info_cache

        data, _ = self._request(
            self._url(f"/repos/{self.owner}/{self.repo}"),
            not_found_message=self._repo_not_found_message(),
        )
        if not isinstance(data, dict):
            raise GitHubError("GitHub returned an unexpected response for the repository.")

        html_url = data.get("html_url") if isinstance(data.get("html_url"), str) else self.web_url
        description = data.get("description")
        stars = data.get("stargazers_count")
        info = RepositoryInfo(
            name=str(data.get("full_name") or self.slug),
            source="github",
            location=html_url,
            default_branch=data.get("default_branch") if isinstance(data.get("default_branch"), str) else None,
            description=str(description) if description else None,
            web_url=html_url,
            stars=stars if isinstance(stars, int) else None,
        )
        self._info_cache = info
        return info

    def list_branches(self) -> list[BranchInfo]:
        """Return the repository's branches, with the default branch first."""
        info = self.get_info()
        entries = self._get_paginated(
            self._url(f"/repos/{self.owner}/{self.repo}/branches"),
            {"per_page": PER_PAGE},
        )
        branches: list[BranchInfo] = []
        for entry in entries:
            if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
                continue
            commit = entry.get("commit") if isinstance(entry.get("commit"), dict) else {}
            sha = commit.get("sha") if isinstance(commit.get("sha"), str) else None
            branches.append(
                BranchInfo(name=entry["name"], commit_sha=sha, is_default=entry["name"] == info.default_branch)
            )
        branches.sort(key=lambda branch: (not branch.is_default, branch.name.lower()))
        return branches

    def list_commits(self, limit: int = 20, branch: str | None = None) -> list[CommitInfo]:
        """Return recent commits of ``branch`` (default branch by default)."""
        limit = max(1, min(int(limit), PER_PAGE))
        info = self.get_info()
        ref = (branch or info.default_branch or "").strip()
        params: dict[str, Any] = {"per_page": limit}
        if ref:
            params["sha"] = ref

        try:
            data, _ = self._request(self._url(f"/repos/{self.owner}/{self.repo}/commits"), params=params)
        except GitHubApiError as exc:
            if exc.status_code == 409:  # "Git Repository is empty."
                return []
            raise
        except GitHubNotFoundError as exc:
            if branch:
                raise RepositoryError(f"Could not list commits for '{branch}' in {self.slug}.") from exc
            raise

        if not isinstance(data, list):
            raise GitHubError("GitHub returned an unexpected response for the commit list.")

        commits = [self._commit_from_json(item) for item in data[:limit]]
        return [commit for commit in commits if commit is not None]

    def resolve_commit(self, ref: str) -> CommitInfo:
        """Validate ``ref`` with ``GET /repos/{owner}/{repo}/commits/{ref}``."""
        cleaned = (ref or "").strip()
        if not cleaned:
            raise InvalidCommitError("Please enter a commit reference.")
        if len(cleaned) > 200 or any(ch.isspace() for ch in cleaned):
            raise InvalidCommitError(f"'{cleaned}' is not a valid commit reference.")

        url = self._url(f"/repos/{self.owner}/{self.repo}/commits/{quote(cleaned, safe='')}")
        invalid_message = (
            f"GitHub could not find commit reference '{cleaned}' in {self.slug}. "
            "Use a commit SHA, branch name or tag from this repository."
        )
        try:
            data, _ = self._request(url)
        except GitHubNotFoundError as exc:
            raise InvalidCommitError(invalid_message) from exc
        except GitHubApiError as exc:
            if exc.status_code in (409, 422):
                raise InvalidCommitError(invalid_message) from exc
            raise

        commit = self._commit_from_json(data)
        if commit is None:
            raise GitHubError("GitHub returned an unexpected response for the commit.")
        return commit

    def get_diff(self, base_ref: str, target_ref: str) -> str:
        """Return a unified diff built from ``GET /repos/{owner}/{repo}/compare/{base}...{target}``."""
        base = (base_ref or "").strip()
        target = (target_ref or "").strip()
        if not base or not target:
            raise InvalidCommitError("Please provide both a base commit and a target commit.")
        if base == target:
            return ""

        spec = f"{quote(base, safe='')}...{quote(target, safe='')}"
        url = self._url(f"/repos/{self.owner}/{self.repo}/compare/{spec}")
        compare_error = (
            f"GitHub could not compare '{base}' with '{target}' in {self.slug}. "
            "Check that both commit references exist."
        )
        try:
            data, _ = self._request(url)
        except GitHubNotFoundError as exc:
            raise InvalidCommitError(compare_error) from exc
        except GitHubApiError as exc:
            if exc.status_code == 422:
                raise InvalidCommitError(compare_error) from exc
            raise

        if not isinstance(data, dict):
            raise GitHubError("GitHub returned an unexpected response for the comparison.")
        files = data.get("files")
        if not isinstance(files, list):
            files = []
        return github_files_to_unified_diff(files)

    # -- read-only file access (used by the Phase 3 test inspection) ---------
    @staticmethod
    def _clean_repo_path(path: str) -> str | None:
        """Return a safe repository-relative path, or None when it is invalid."""
        cleaned = (path or "").replace("\\", "/").strip()
        while cleaned.startswith("./"):
            cleaned = cleaned[2:]
        if not cleaned or cleaned.startswith("/"):
            return None
        parts = [part for part in cleaned.split("/") if part not in ("", ".")]
        if not parts or any(part == ".." for part in parts):
            return None
        return "/".join(parts)

    def list_files(self, ref: str) -> list[str]:
        """Return every file path in the repository at commit ``ref``.

        Uses GitHub's Git Trees API (``recursive=1``). Raises ``GitHubError``
        when GitHub truncates the listing, because a partial file list could
        make test inspection wrongly claim that a test file does not exist.
        """
        cleaned = (ref or "").strip()
        if not cleaned:
            raise InvalidCommitError("Please enter a commit reference.")
        tree_ref = cleaned
        if not re.fullmatch(r"[0-9a-fA-F]{40}", cleaned):
            tree_ref = self.resolve_commit(cleaned).sha

        url = self._url(f"/repos/{self.owner}/{self.repo}/git/trees/{quote(tree_ref, safe='')}")
        data, _ = self._request(
            url,
            params={"recursive": "1"},
            not_found_message=f"GitHub could not read the file tree of {self.slug} at '{cleaned}'.",
        )
        if not isinstance(data, dict) or not isinstance(data.get("tree"), list):
            raise GitHubError("GitHub returned an unexpected response for the repository tree.")
        if data.get("truncated"):
            raise GitHubError(
                f"GitHub truncated the file listing for {self.slug} at '{cleaned}'; "
                "test files could not be inspected completely."
            )
        return [
            entry["path"]
            for entry in data["tree"]
            if isinstance(entry, dict) and entry.get("type") == "blob" and isinstance(entry.get("path"), str)
        ]

    def read_file(self, path: str, ref: str) -> str | None:
        """Return the text content of ``path`` at commit ``ref``, or None if unavailable.

        Uses GitHub's Contents API and decodes the base64 content. Missing
        files, directories and files too large for the API return None; rate
        limits and network errors propagate as typed GitHub errors.
        """
        cleaned = self._clean_repo_path(path)
        ref_text = (ref or "").strip()
        if cleaned is None or not ref_text:
            return None
        key = (cleaned, ref_text)
        if key in self._file_cache:
            return self._file_cache[key]

        url = self._url(f"/repos/{self.owner}/{self.repo}/contents/{quote(cleaned, safe='/')}")
        try:
            data, _ = self._request(
                url,
                params={"ref": ref_text},
                not_found_message=f"File '{cleaned}' was not found in {self.slug} at '{ref_text}'.",
            )
        except GitHubNotFoundError:
            self._file_cache[key] = None
            return None

        content: str | None = None
        if isinstance(data, dict) and data.get("type", "file") == "file":
            encoded = data.get("content")
            encoding = str(data.get("encoding") or "").lower()
            if isinstance(encoded, str) and encoding == "base64" and encoded.strip():
                try:
                    raw = base64.b64decode(encoded)
                except Exception:
                    raw = b""
                content = raw.decode("utf-8", errors="replace")
        self._file_cache[key] = content
        return content

    # -- Phase 8: pull requests ---------------------------------------------
    def _validate_pr_number(self, number: Any) -> int:
        if isinstance(number, bool):
            raise InvalidPullRequestError("Please enter a pull-request number (a whole number of 1 or more).")
        try:
            parsed = int(str(number).strip())
        except (TypeError, ValueError) as exc:
            raise InvalidPullRequestError(
                "Please enter a pull-request number (a whole number of 1 or more)."
            ) from exc
        if parsed < 1 or str(number).strip().startswith("+"):
            raise InvalidPullRequestError(
                "Please enter a pull-request number (a whole number of 1 or more)."
            )
        return parsed

    def _pr_not_found_message(self, number: int) -> str:
        message = (
            f"Pull request #{number} was not found in '{self.slug}', or it is not accessible. "
            "Check the pull-request number and the repository URL."
        )
        if self.token:
            message += (
                " For private repositories, check that GITHUB_TOKEN is valid, has not expired and "
                "has 'repo' access to this repository."
            )
        else:
            message += (
                " Public repositories work without a token. Private repositories require a "
                "GITHUB_TOKEN in .env with 'repo' access."
            )
        return message

    def get_pull_request(self, number: int) -> PullRequestInfo:
        """Return metadata for pull request ``number`` (works with private repos)."""
        pr_number = self._validate_pr_number(number)
        data, _ = self._request(
            self._url(f"/repos/{self.owner}/{self.repo}/pulls/{pr_number}"),
            not_found_message=self._pr_not_found_message(pr_number),
        )
        if not isinstance(data, dict):
            raise GitHubError("GitHub returned an unexpected response for the pull request.")
        base = data.get("base") if isinstance(data.get("base"), dict) else {}
        head = data.get("head") if isinstance(data.get("head"), dict) else {}
        base_sha = base.get("sha") if isinstance(base.get("sha"), str) else ""
        head_sha = head.get("sha") if isinstance(head.get("sha"), str) else ""
        if not base_sha or not head_sha:
            raise GitHubError("GitHub returned a pull request without base/head commit information.")
        user = data.get("user") if isinstance(data.get("user"), dict) else {}

        def _int(value: Any) -> int:
            return value if isinstance(value, int) and not isinstance(value, bool) else 0

        html_url = data.get("html_url") if isinstance(data.get("html_url"), str) else ""
        if not html_url:
            html_url = f"{self.web_url}/pull/{pr_number}"
        return PullRequestInfo(
            number=pr_number,
            title=str(data.get("title") or ""),
            state=str(data.get("state") or ""),
            html_url=html_url,
            author=str(user.get("login") or ""),
            base_ref=str(base.get("ref") or ""),
            base_sha=base_sha,
            head_ref=str(head.get("ref") or ""),
            head_sha=head_sha,
            base_label=str(base.get("label") or ""),
            head_label=str(head.get("label") or ""),
            draft=bool(data.get("draft")),
            merged=bool(data.get("merged")) or bool(data.get("merged_at")),
            created_at=str(data.get("created_at") or ""),
            updated_at=str(data.get("updated_at") or ""),
            changed_files=_int(data.get("changed_files")),
            additions=_int(data.get("additions")),
            deletions=_int(data.get("deletions")),
            body=str(data.get("body") or ""),
        )

    def list_pull_request_files(self, number: int) -> list[dict[str, Any]]:
        """Return all changed-file entries of pull request ``number`` (paginated)."""
        pr_number = self._validate_pr_number(number)
        entries = self._get_paginated(
            self._url(f"/repos/{self.owner}/{self.repo}/pulls/{pr_number}/files"),
            {"per_page": PER_PAGE},
            not_found_message=self._pr_not_found_message(pr_number),
        )
        return [entry for entry in entries if isinstance(entry, dict) and isinstance(entry.get("filename"), str)]

    def get_pull_request_diff(self, number: int, files: list[dict[str, Any]] | None = None) -> str:
        """Return a unified diff for pull request ``number`` using its changed files."""
        if files is None:
            files = self.list_pull_request_files(number)
        return github_files_to_unified_diff(files)

    def pull_request_comparison(
        self,
        number: int,
        *,
        pull_request: PullRequestInfo | None = None,
        files: list[dict[str, Any]] | None = None,
    ) -> tuple[PullRequestInfo, CommitComparison]:
        """Fetch PR metadata/files and build a standard ``CommitComparison``."""
        pr_number = self._validate_pr_number(number)
        pr = pull_request if pull_request is not None else self.get_pull_request(pr_number)
        changed = files if files is not None else self.list_pull_request_files(pr_number)
        raw_diff = self.get_pull_request_diff(pr_number, changed)
        base = CommitInfo(
            sha=pr.base_sha,
            title=f"PR base: {pr.base_ref or pr.base_sha[:7]}",
            author=pr.base_label.split(":")[0] if pr.base_label else "GitHub",
            date=pr.created_at or "",
            message=f"Base of pull request #{pr.number}",
        )
        target_title = pr.title or f"Pull request #{pr.number}"
        target = CommitInfo(
            sha=pr.head_sha,
            title=target_title,
            author=pr.author or "GitHub",
            date=pr.updated_at or "",
            message=f"{target_title} (#{pr.number})",
            web_url=pr.html_url or None,
        )
        comparison = CommitComparison(
            base=base,
            target=target,
            raw_diff=raw_diff,
            analysis=analyze_diff(raw_diff),
        )
        return pr, comparison

    def publish_pull_request_review(
        self,
        number: int,
        *,
        body: str,
        comments: list[dict[str, Any]] | None = None,
        event: str = "COMMENT",
        commit_id: str | None = None,
        confirm: bool = False,
    ) -> dict[str, Any]:
        """Publish a pull-request review.

        This is the ONLY method that sends a write request to GitHub. It refuses
        to make any network call unless ``confirm`` is explicitly ``True``; the
        UI only passes ``True`` after the user reviewed the local preview and
        explicitly confirmed publication.
        """
        if confirm is not True:
            raise GitHubConfirmationError(
                "Publishing a review to GitHub requires explicit confirmation. "
                "Preview the review and confirm before publishing; nothing was sent."
            )
        pr_number = self._validate_pr_number(number)
        cleaned_body = (body or "").strip()
        if not cleaned_body:
            raise GitHubError("The review body must not be empty before publishing.")
        normalized_event = (event or "COMMENT").strip().upper()
        if normalized_event != "COMMENT":
            raise GitHubError("Only COMMENT reviews can be published by ReviewGuard AI.")
        cleaned_comments: list[dict[str, Any]] = []
        for raw in comments or []:
            if not isinstance(raw, dict):
                raise GitHubError("Each inline review comment must be an object with path, line and body.")
            path = self._clean_repo_path(str(raw.get("path") or ""))
            line = raw.get("line")
            side = str(raw.get("side") or "RIGHT").strip().upper()
            comment_body = str(raw.get("body") or "").strip()
            if (
                path is None
                or isinstance(line, bool)
                or not isinstance(line, int)
                or line < 1
                or side not in ("LEFT", "RIGHT")
                or not comment_body
            ):
                raise GitHubError(
                    "Each inline review comment needs a safe repository path, a positive line number, "
                    "side LEFT/RIGHT and a non-empty body."
                )
            cleaned_comments.append(
                {"path": path, "line": line, "side": side, "body": comment_body}
            )
        payload: dict[str, Any] = {
            "body": cleaned_body,
            "event": normalized_event,
            "comments": cleaned_comments,
        }
        if commit_id:
            payload["commit_id"] = str(commit_id)
        url = self._url(f"/repos/{self.owner}/{self.repo}/pulls/{pr_number}/reviews")
        logger.info(
            "Publishing confirmed review to %s PR #%d (%d inline comment(s))",
            self.slug,
            pr_number,
            len(cleaned_comments),
        )
        try:
            data, _ = self._post_json(url, payload)
        except GitHubError as exc:
            # Ensure no secret ever leaks through an error message.
            message = self._redact(str(exc))
            if message == str(exc):
                raise
            if isinstance(exc, GitHubRateLimitError):
                raise GitHubRateLimitError(message, reset_at=exc.reset_at) from None
            if isinstance(exc, GitHubApiError):
                raise GitHubApiError(message, status_code=exc.status_code) from None
            raise GitHubError(message) from None
        if not isinstance(data, dict):
            return {"id": None, "html_url": "", "state": ""}
        return {
            "id": data.get("id"),
            "html_url": str(data.get("html_url") or ""),
            "state": str(data.get("state") or ""),
        }


__all__ = [
    "API_BASE_URL",
    "DEFAULT_TIMEOUT_SECONDS",
    "GitHubApiError",
    "GitHubClient",
    "GitHubConfirmationError",
    "GitHubError",
    "GitHubNetworkError",
    "GitHubNotFoundError",
    "GitHubRateLimitError",
    "InvalidPullRequestError",
    "PullRequestInfo",
    "github_files_to_unified_diff",
    "parse_github_url",
    "redact_secrets",
]
