"""Safe validation and loading of pasted source code (Phase 8).

Pasted code is never executed. It is validated (empty/oversized input, safe
path, supported language), normalized and turned into a synthetic one-file
"added file" unified diff. That comparison uses the exact same
``analyze_diff`` -> ``ReviewContext`` -> five-agent pipeline path as Git
reviews, so findings map to exact pasted line numbers with no special cases.

The synthetic diff contains the pasted lines (so the review agents can read
them), but the commit SHA stored in SQLite is a SHA-256 content hash - raw
source is never stored in database metadata or reports.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from reviewguard.analysis.diff_analyzer import analyze_diff
from reviewguard.integrations.repository import CommitComparison, CommitInfo

# Safety limits for pasted input (checked before any LLM call).
MAX_PASTED_CODE_CHARS = 100_000
MAX_PASTED_CODE_LINES = 5_000
MAX_PASTED_PATH_CHARS = 200

# Fixed base SHA for synthetic pasted-code comparisons (40 hex zeros).
PASTED_BASE_SHA = "0" * 40
PASTED_BASE_TITLE = "Pasted code baseline"

DEFAULT_LANGUAGE = "text"

# canonical key -> (display label, file extension)
LANGUAGE_SPECS: dict[str, tuple[str, str]] = {
    "text": ("Plain text", ".txt"),
    "python": ("Python", ".py"),
    "javascript": ("JavaScript", ".js"),
    "typescript": ("TypeScript", ".ts"),
    "java": ("Java", ".java"),
    "csharp": ("C#", ".cs"),
    "cpp": ("C++", ".cpp"),
    "c": ("C", ".c"),
    "go": ("Go", ".go"),
    "rust": ("Rust", ".rs"),
    "php": ("PHP", ".php"),
    "ruby": ("Ruby", ".rb"),
    "sql": ("SQL", ".sql"),
    "bash": ("Bash / shell", ".sh"),
    "powershell": ("PowerShell", ".ps1"),
    "html": ("HTML", ".html"),
    "css": ("CSS", ".css"),
    "json": ("JSON", ".json"),
    "yaml": ("YAML", ".yaml"),
    "markdown": ("Markdown", ".md"),
    "dockerfile": ("Dockerfile", ".dockerfile"),
}

_LANGUAGE_ALIASES = {
    "py": "python",
    "python3": "python",
    "js": "javascript",
    "node": "javascript",
    "ts": "typescript",
    "cs": "csharp",
    "c#": "csharp",
    "c++": "cpp",
    "golang": "go",
    "rs": "rust",
    "sh": "bash",
    "shell": "bash",
    "pwsh": "powershell",
    "ps1": "powershell",
    "yml": "yaml",
    "md": "markdown",
    "txt": "text",
    "plaintext": "text",
}

_UNSAFE_PATH_CHARS = re.compile(r"[^A-Za-z0-9._-]+")


class PastedCodeError(ValueError):
    """Pasted code input is empty, too large, or otherwise invalid."""


@dataclass(frozen=True)
class CodeChange:
    """One validated pasted code file that should be reviewed."""

    file_path: str
    content: str
    language: str = DEFAULT_LANGUAGE

    @property
    def lines(self) -> list[str]:
        """The pasted content split into diff lines (no trailing phantom line)."""
        return _split_content_lines(self.content)

    @property
    def line_count(self) -> int:
        return len(self.lines)

    @property
    def char_count(self) -> int:
        return len(self.content)


def supported_languages() -> tuple[str, ...]:
    """Return the canonical language keys in display order."""
    return tuple(LANGUAGE_SPECS)


def language_label(language: str) -> str:
    """Human readable label for a canonical language key."""
    canonical = normalize_language(language)
    return LANGUAGE_SPECS[canonical][0]


def language_extension(language: str) -> str:
    """Preferred file extension for a canonical language key."""
    canonical = normalize_language(language)
    return LANGUAGE_SPECS[canonical][1]


def normalize_language(language: str | None) -> str:
    """Return a canonical language key, or raise ``PastedCodeError``."""
    raw = (language or "").strip().lower()
    if not raw:
        return DEFAULT_LANGUAGE
    raw = _LANGUAGE_ALIASES.get(raw, raw)
    if raw not in LANGUAGE_SPECS:
        supported = ", ".join(supported_languages())
        raise PastedCodeError(
            f"Unsupported language {language!r}. Supported languages: {supported}."
        )
    return raw


def _split_content_lines(content: str) -> list[str]:
    """Split normalized content into lines without inventing a trailing line."""
    lines = content.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def normalize_pasted_path(file_name: str | None, language: str) -> str:
    """Return a safe relative display/review path for pasted code.

    Unsafe characters are replaced, ``..`` segments are rejected, directory
    traversal and absolute paths are stripped, and an extension matching the
    chosen language is added when the user did not provide one.
    """
    canonical = normalize_language(language)
    extension = LANGUAGE_SPECS[canonical][1]
    raw = (file_name or "").strip().replace("\\", "/")
    if raw.startswith("/"):
        raw = raw.lstrip("/")
    parts: list[str] = []
    for part in raw.split("/"):
        candidate = part.strip()
        if candidate in ("", "."):
            continue
        if candidate == "..":
            raise PastedCodeError("File name must not contain '..' path segments.")
        cleaned = _UNSAFE_PATH_CHARS.sub("_", candidate).strip(".")
        if not cleaned:
            continue
        parts.append(cleaned)
    if not parts:
        parts = [f"pasted_code{extension}"]
    else:
        last = parts[-1]
        if "." not in last or last.startswith(".") or last.endswith("."):
            parts[-1] = f"{last.rstrip('.') or 'pasted_code'}{extension}"
    path = "/".join(parts)
    if len(path) > MAX_PASTED_PATH_CHARS:
        raise PastedCodeError(
            f"File name is too long ({len(path)} characters; limit {MAX_PASTED_PATH_CHARS})."
        )
    return path


def validate_pasted_code(
    code: str | None,
    *,
    language: str = DEFAULT_LANGUAGE,
    file_name: str | None = None,
) -> CodeChange:
    """Validate pasted source code and return a normalized :class:`CodeChange`.

    Raises:
        PastedCodeError: for empty input, unsupported languages, NUL bytes,
            unsafe file names, or input above the character/line limits.
    """
    canonical = normalize_language(language)
    if code is None or not isinstance(code, str):
        raise PastedCodeError("Paste some code before running a review.")
    if "\x00" in code:
        raise PastedCodeError("Pasted code contains null bytes and cannot be reviewed.")
    normalized = _normalize_newlines(code)
    if not normalized.strip():
        raise PastedCodeError("Pasted code is empty. Paste some code before running a review.")
    if len(normalized) > MAX_PASTED_CODE_CHARS:
        raise PastedCodeError(
            f"Pasted code is too large: {len(normalized):,} characters "
            f"(limit {MAX_PASTED_CODE_CHARS:,} characters). "
            "Split it into smaller pieces or review it from a repository instead."
        )
    lines = _split_content_lines(normalized)
    if len(lines) > MAX_PASTED_CODE_LINES:
        raise PastedCodeError(
            f"Pasted code is too large: {len(lines):,} lines "
            f"(limit {MAX_PASTED_CODE_LINES:,} lines). "
            "Split it into smaller pieces or review it from a repository instead."
        )
    path = normalize_pasted_path(file_name, canonical)
    return CodeChange(file_path=path, content=normalized, language=canonical)


def build_added_file_diff(file_path: str, content: str) -> str:
    """Build a git-style unified diff that adds ``content`` as a new file."""
    normalized = _normalize_newlines(content)
    lines = _split_content_lines(normalized)
    header = [
        f"diff --git a/{file_path} b/{file_path}",
        "new file mode 100644",
        "index 0000000..0000000",
        "--- /dev/null",
        f"+++ b/{file_path}",
        f"@@ -0,0 +1,{len(lines)} @@",
    ]
    body = [f"+{line}" for line in lines]
    return "\n".join(header + body) + "\n"


def pasted_code_target_sha(file_path: str, content: str, language: str) -> str:
    """Return a deterministic content hash used as the synthetic target SHA."""
    payload = f"{language}\n{file_path}\n{content}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_pasted_code_comparison(
    code: str | None,
    *,
    language: str = DEFAULT_LANGUAGE,
    file_name: str | None = None,
) -> tuple[CodeChange, CommitComparison]:
    """Validate pasted code and return ``(CodeChange, CommitComparison)``.

    The comparison contains a synthetic added-file diff so the existing diff
    analyzer, evidence validation and review agents work unchanged. The base
    SHA is fixed and the target SHA is a SHA-256 hash of the content (never the
    raw source itself).
    """
    change = validate_pasted_code(code, language=language, file_name=file_name)
    diff_text = build_added_file_diff(change.file_path, change.content)
    target_sha = pasted_code_target_sha(change.file_path, change.content, change.language)
    base = CommitInfo(
        sha=PASTED_BASE_SHA,
        title=PASTED_BASE_TITLE,
        author="Pasted code",
        date="",
        message=PASTED_BASE_TITLE,
    )
    title = f"Pasted code review: {change.file_path}"
    target = CommitInfo(
        sha=target_sha,
        title=title,
        author="Pasted code",
        date="",
        message=title,
    )
    comparison = CommitComparison(
        base=base,
        target=target,
        raw_diff=diff_text,
        analysis=analyze_diff(diff_text),
    )
    return change, comparison


def load_changes(
    source: str,
    *,
    language: str = DEFAULT_LANGUAGE,
    file_name: str | None = None,
) -> list[CodeChange]:
    """Validate pasted text and return it as a single-item list of changes."""
    return [validate_pasted_code(source, language=language, file_name=file_name)]


__all__ = [
    "CodeChange",
    "DEFAULT_LANGUAGE",
    "LANGUAGE_SPECS",
    "MAX_PASTED_CODE_CHARS",
    "MAX_PASTED_CODE_LINES",
    "PASTED_BASE_SHA",
    "PastedCodeError",
    "build_added_file_diff",
    "build_pasted_code_comparison",
    "language_extension",
    "language_label",
    "load_changes",
    "normalize_language",
    "normalize_pasted_path",
    "pasted_code_target_sha",
    "supported_languages",
    "validate_pasted_code",
]
