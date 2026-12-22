"""Turn a unified diff into structured, line-accurate change information.

The analyzer reads git-style unified diffs (the output of ``git diff`` and the
diff text built from GitHub's compare API) and reports, for every file:

* whether it was added, modified, deleted or renamed,
* its added and deleted line counts,
* every hunk (``@@ ... @@`` block) with the original and new line numbers of
  each line, and
* the changed sections (contiguous groups of added/removed lines).

Line numbers come straight from the diff: an added line only has a new-file
line number, a removed line only has an original-file line number, and a
context line has both. Nothing is guessed or invented.
"""

from __future__ import annotations

import codecs
import logging
import re
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# Examples:  @@ -1,4 +1,5 @@ def hello()   |   @@ -0,0 +1,3 @@   |   @@ -5 +5 @@
_HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(?: ?(.*))?$")

STATUS_ADDED = "added"
STATUS_MODIFIED = "modified"
STATUS_DELETED = "deleted"
STATUS_RENAMED = "renamed"

LINE_CONTEXT = "context"
LINE_ADDED = "added"
LINE_REMOVED = "removed"


@dataclass(frozen=True)
class DiffLine:
    """One line inside a hunk with its original and/or new line number."""

    kind: str  # "context", "added" or "removed"
    content: str
    old_line: int | None  # line number in the base (original) file
    new_line: int | None  # line number in the target (new) file


@dataclass(frozen=True)
class DiffHunk:
    """One ``@@ ... @@`` block: a window of the file around some changes."""

    old_start: int
    old_count: int
    new_start: int
    new_count: int
    section_header: str
    lines: tuple[DiffLine, ...]

    @property
    def added_lines(self) -> int:
        return sum(1 for line in self.lines if line.kind == LINE_ADDED)

    @property
    def removed_lines(self) -> int:
        return sum(1 for line in self.lines if line.kind == LINE_REMOVED)


@dataclass(frozen=True)
class ChangedSection:
    """A contiguous group of added and/or removed lines inside one hunk."""

    kind: str  # "added", "removed" or "mixed"
    old_start: int | None
    old_end: int | None  # inclusive
    new_start: int | None
    new_end: int | None  # inclusive
    added_lines: int
    removed_lines: int
    lines: tuple[DiffLine, ...]


@dataclass(frozen=True)
class FileDiff:
    """All changes for one file between the base and target commit."""

    old_path: str | None  # None for added files
    new_path: str | None  # None for deleted files
    status: str  # "added", "modified", "deleted" or "renamed"
    hunks: tuple[DiffHunk, ...] = ()
    changed_sections: tuple[ChangedSection, ...] = ()
    added_lines: int = 0
    removed_lines: int = 0
    is_binary: bool = False

    @property
    def path(self) -> str:
        """The file's current path (or its old path for deleted files)."""
        return self.new_path or self.old_path or ""

    @property
    def has_line_details(self) -> bool:
        """True when the diff contains hunks with line numbers for this file."""
        return bool(self.hunks)

    @property
    def is_renamed(self) -> bool:
        return self.status == STATUS_RENAMED


@dataclass(frozen=True)
class DiffAnalysis:
    """The complete analysis of one diff."""

    files: tuple[FileDiff, ...] = ()

    @property
    def added_files(self) -> tuple[FileDiff, ...]:
        return tuple(f for f in self.files if f.status == STATUS_ADDED)

    @property
    def modified_files(self) -> tuple[FileDiff, ...]:
        return tuple(f for f in self.files if f.status == STATUS_MODIFIED)

    @property
    def deleted_files(self) -> tuple[FileDiff, ...]:
        return tuple(f for f in self.files if f.status == STATUS_DELETED)

    @property
    def renamed_files(self) -> tuple[FileDiff, ...]:
        return tuple(f for f in self.files if f.status == STATUS_RENAMED)

    @property
    def total_added_lines(self) -> int:
        return sum(f.added_lines for f in self.files)

    @property
    def total_removed_lines(self) -> int:
        return sum(f.removed_lines for f in self.files)

    @property
    def total_changed_sections(self) -> int:
        return sum(len(f.changed_sections) for f in self.files)

    @property
    def files_without_line_details(self) -> tuple[FileDiff, ...]:
        """Files that have no hunks (binary, mode-only, or diff omitted)."""
        return tuple(f for f in self.files if not f.has_line_details)

    @property
    def is_empty(self) -> bool:
        return not self.files


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def analyze_diff(diff_text: str) -> DiffAnalysis:
    """Parse ``diff_text`` and return a :class:`DiffAnalysis`.

    Empty or whitespace-only input produces an empty analysis.
    """
    if not diff_text or not diff_text.strip():
        return DiffAnalysis()

    files: list[FileDiff] = []
    for section in _split_sections(diff_text.splitlines()):
        parsed = _parse_file_section(section)
        if parsed is not None:
            files.append(parsed)
    return DiffAnalysis(files=tuple(files))


# ---------------------------------------------------------------------------
# Internals: splitting the diff into per-file sections
# ---------------------------------------------------------------------------
def _split_sections(lines: list[str]) -> list[list[str]]:
    """Split diff lines into sections, each starting with ``diff --git``."""
    sections: list[list[str]] = []
    current: list[str] | None = None
    for line in lines:
        if line.startswith("diff --git "):
            if current is not None:
                sections.append(current)
            current = [line]
        elif current is not None:
            current.append(line)
        else:
            # Plain unified diff without "diff --git" headers: one section.
            current = [line]
    if current is not None:
        sections.append(current)
    return sections


# ---------------------------------------------------------------------------
# Internals: path helpers
# ---------------------------------------------------------------------------
def _unquote_path(text: str) -> str:
    """Decode a C-style quoted git path such as ``"a/caf\\303\\251.txt"``."""
    text = text.strip()
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        try:
            raw, _ = codecs.escape_decode(text[1:-1].encode("utf-8"))
            return raw.decode("utf-8", errors="replace")
        except Exception:  # malformed escape sequence - keep the text as-is
            return text[1:-1]
    return text


def _strip_prefix(path: str, prefix: str) -> str:
    """Remove a leading ``a/`` or ``b/`` prefix added by git."""
    if path.startswith(prefix):
        return path[len(prefix):]
    return path


def _clean_diff_path(raw: str, prefix: str) -> str | None:
    """Turn the text after ``--- `` / ``+++ `` into a path (None for /dev/null)."""
    text = raw.rstrip("\r\n")
    if "\t" in text:  # traditional unified diffs add a tab + timestamp
        text = text.split("\t", 1)[0]
    text = _unquote_path(text)
    if text == "/dev/null":
        return None
    return _strip_prefix(text, prefix)


def _parse_rename_value(raw: str) -> str:
    """Parse the path on a ``rename from`` / ``rename to`` / ``copy from`` line."""
    return _unquote_path(raw.strip())


def _parse_diff_git_header(rest: str) -> tuple[str | None, str | None]:
    """Extract the old and new path from the text after ``diff --git ``.

    This is only a fallback for sections without ``---``/``+++`` lines (binary
    files, mode-only changes). Same-path entries (the common case, even with
    spaces in the name) are matched first.
    """
    rest = rest.strip()
    same_path = re.match(r"^a/(?P<path>.+) b/(?P=path)$", rest)
    if same_path:
        return same_path.group("path"), same_path.group("path")

    quoted = re.match(r'^(?P<old>"(?:[^"\\]|\\.)*"|\S+) (?P<new>"(?:[^"\\]|\\.)*"|\S+)$', rest)
    if not quoted:
        return None, None
    old = _strip_prefix(_unquote_path(quoted.group("old")), "a/")
    new = _strip_prefix(_unquote_path(quoted.group("new")), "b/")
    return old, new


# ---------------------------------------------------------------------------
# Internals: parsing one file section
# ---------------------------------------------------------------------------
def _parse_file_section(section: list[str]) -> FileDiff | None:
    """Parse one ``diff --git`` section into a :class:`FileDiff`."""
    header = section[0]
    is_git_header = header.startswith("diff --git ")
    if is_git_header:
        header_old, header_new = _parse_diff_git_header(header[len("diff --git "):])
    else:
        header_old, header_new = None, None

    old_path: str | None = None
    new_path: str | None = None
    rename_from: str | None = None
    rename_to: str | None = None
    copy_from: str | None = None
    copy_to: str | None = None
    status: str | None = None
    is_binary = False

    index = 1 if is_git_header else 0
    while index < len(section):
        line = section[index]
        if line.startswith("@@"):
            break  # hunks start here
        if line.startswith("new file mode"):
            status = STATUS_ADDED
        elif line.startswith("deleted file mode"):
            status = STATUS_DELETED
        elif line.startswith("rename from "):
            rename_from = _parse_rename_value(line[len("rename from "):])
            status = STATUS_RENAMED
        elif line.startswith("rename to "):
            rename_to = _parse_rename_value(line[len("rename to "):])
            status = STATUS_RENAMED
        elif line.startswith("copy from "):
            copy_from = _parse_rename_value(line[len("copy from "):])
        elif line.startswith("copy to "):
            copy_to = _parse_rename_value(line[len("copy to "):])
        elif line.startswith("--- "):
            old_path = _clean_diff_path(line[4:], "a/")
        elif line.startswith("+++ "):
            new_path = _clean_diff_path(line[4:], "b/")
        elif line.startswith("Binary files ") or line == "GIT binary patch":
            is_binary = True
        # "index ...", "old mode", "new mode", "similarity index" are ignored.
        index += 1

    # Work out the final paths and status.
    if status == STATUS_RENAMED:
        old_path = rename_from or old_path or header_old
        new_path = rename_to or new_path or header_new
    elif status == STATUS_ADDED or copy_from is not None:
        status = STATUS_ADDED
        old_path = None
        new_path = new_path or copy_to or header_new
    elif status == STATUS_DELETED:
        old_path = old_path or header_old
        new_path = None
    else:
        old_path = old_path or header_old
        new_path = new_path or header_new
        if old_path is None and new_path is None:
            return None  # nothing usable in this section
        if old_path is None:
            status = STATUS_ADDED
        elif new_path is None:
            status = STATUS_DELETED
        elif old_path != new_path:
            status = STATUS_RENAMED
        else:
            status = STATUS_MODIFIED

    hunks = _parse_hunks(section, index)

    added = sum(hunk.added_lines for hunk in hunks)
    removed = sum(hunk.removed_lines for hunk in hunks)
    sections: list[ChangedSection] = []
    for hunk in hunks:
        sections.extend(_changed_sections(hunk))

    return FileDiff(
        old_path=old_path,
        new_path=new_path,
        status=status,
        hunks=tuple(hunks),
        changed_sections=tuple(sections),
        added_lines=added,
        removed_lines=removed,
        is_binary=is_binary,
    )


def _parse_hunks(section: list[str], start: int) -> list[DiffHunk]:
    """Parse every hunk starting at or after ``start``."""
    hunks: list[DiffHunk] = []
    index = start
    total = len(section)

    while index < total:
        match = _HUNK_HEADER_RE.match(section[index])
        if not match:
            index += 1
            continue

        old_start = int(match.group(1))
        old_count = int(match.group(2)) if match.group(2) is not None else 1
        new_start = int(match.group(3))
        new_count = int(match.group(4)) if match.group(4) is not None else 1
        section_header = (match.group(5) or "").strip()

        old_line, new_line = old_start, new_start
        old_remaining, new_remaining = old_count, new_count
        hunk_lines: list[DiffLine] = []
        index += 1

        while index < total and (old_remaining > 0 or new_remaining > 0):
            body = section[index]
            if body.startswith("\\"):
                # "\ No newline at end of file" marker: not a line of code.
                index += 1
                continue
            if body == "":
                marker, content = " ", ""  # empty context line without its space
            else:
                marker, content = body[0], body[1:]

            if marker == " ":
                if old_remaining <= 0 or new_remaining <= 0:
                    break
                hunk_lines.append(DiffLine(LINE_CONTEXT, content, old_line, new_line))
                old_line += 1
                new_line += 1
                old_remaining -= 1
                new_remaining -= 1
            elif marker == "-":
                if old_remaining <= 0:
                    break
                hunk_lines.append(DiffLine(LINE_REMOVED, content, old_line, None))
                old_line += 1
                old_remaining -= 1
            elif marker == "+":
                if new_remaining <= 0:
                    break
                hunk_lines.append(DiffLine(LINE_ADDED, content, None, new_line))
                new_line += 1
                new_remaining -= 1
            else:
                break  # next hunk or unexpected line: stop this hunk here
            index += 1

        if old_remaining > 0 or new_remaining > 0:
            logger.warning(
                "Hunk @@ -%d,%d +%d,%d @@ ended before all lines were read (still missing old=%d, new=%d).",
                old_start,
                old_count,
                new_start,
                new_count,
                max(old_remaining, 0),
                max(new_remaining, 0),
            )

        hunks.append(
            DiffHunk(
                old_start=old_start,
                old_count=old_count,
                new_start=new_start,
                new_count=new_count,
                section_header=section_header,
                lines=tuple(hunk_lines),
            )
        )

    return hunks


def _changed_sections(hunk: DiffHunk) -> list[ChangedSection]:
    """Group consecutive added/removed lines of a hunk into sections."""
    groups: list[list[DiffLine]] = []
    current: list[DiffLine] = []
    for line in hunk.lines:
        if line.kind == LINE_CONTEXT:
            if current:
                groups.append(current)
                current = []
        else:
            current.append(line)
    if current:
        groups.append(current)

    sections: list[ChangedSection] = []
    for group in groups:
        removed = [line for line in group if line.kind == LINE_REMOVED]
        added = [line for line in group if line.kind == LINE_ADDED]
        if removed and added:
            kind = "mixed"
        elif added:
            kind = LINE_ADDED
        else:
            kind = LINE_REMOVED
        sections.append(
            ChangedSection(
                kind=kind,
                old_start=removed[0].old_line if removed else None,
                old_end=removed[-1].old_line if removed else None,
                new_start=added[0].new_line if added else None,
                new_end=added[-1].new_line if added else None,
                added_lines=len(added),
                removed_lines=len(removed),
                lines=tuple(group),
            )
        )
    return sections
