"""Review context: annotated diffs and exact line lookups.

The review agents never look at a repository directly. They receive a
``ReviewContext`` built from a Phase 2 ``CommitComparison``:

* the parsed diff analysis (files, hunks, changed sections),
* an annotated diff where every line shows its base (old) and target (new)
  line number, so a small local model can reference exact lines,
* a line index per changed file used after the model answers to verify that
  every finding points at a real changed/context line and real code,
* optional information about the test files that were inspected for the
  Test Coverage Agent.

Nothing in this module executes repository code or edits the repository.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from reviewguard.analysis.diff_analyzer import (
    LINE_ADDED,
    LINE_CONTEXT,
    LINE_REMOVED,
    DiffAnalysis,
    FileDiff,
)
from reviewguard.integrations.repository import CommitComparison

# How many characters of annotated diff we send to a local model in one prompt.
# Small local models have a limited context window; when a diff is larger it is
# truncated at a line boundary and the final review reports that limitation.
MAX_DIFF_CHARS = 18000


@dataclass(frozen=True)
class LineRecord:
    """One line of a changed file as it appears in a diff hunk."""

    content: str
    kind: str  # "context", "added" or "removed"
    old_line: int | None
    new_line: int | None


@dataclass(frozen=True)
class FileIndex:
    """Line lookup tables for one changed file (base side and target side)."""

    file_diff: FileDiff
    target_lines: dict[int, LineRecord]
    base_lines: dict[int, LineRecord]

    @property
    def path(self) -> str:
        """Current path of the file (the old path for deleted files)."""
        return self.file_diff.path

    @property
    def old_path(self) -> str | None:
        return self.file_diff.old_path

    @property
    def new_path(self) -> str | None:
        return self.file_diff.new_path

    @property
    def status(self) -> str:
        return self.file_diff.status

    def has_line_details(self) -> bool:
        return bool(self.target_lines or self.base_lines)


@dataclass(frozen=True)
class TestFileContext:
    """One existing test file that was read for the Test Coverage Agent."""

    path: str
    content: str
    line_count: int
    truncated: bool = False
    reason: str = ""


@dataclass(frozen=True)
class TestInspection:
    """Summary of which test files were inspected before the test review."""

    complete: bool = False
    repository_file_count: int = 0
    inspected_files: tuple[TestFileContext, ...] = ()
    changed_test_files: tuple[str, ...] = ()
    source_test_map: tuple[tuple[str, tuple[str, ...]], ...] = ()
    limitations: tuple[str, ...] = ()

    @property
    def inspected_paths(self) -> tuple[str, ...]:
        return tuple(test_file.path for test_file in self.inspected_files)

    def related_tests_for(self, source_path: str) -> tuple[str, ...]:
        """Test files that matched ``source_path`` (may be empty)."""
        for path, tests in self.source_test_map:
            if path == source_path:
                return tests
        return ()


@dataclass(frozen=True)
class ReviewContext:
    """Everything the review agents may know about one comparison."""

    base_sha: str
    target_sha: str
    base_label: str
    target_label: str
    base_title: str
    target_title: str
    raw_diff: str
    analysis: DiffAnalysis
    file_indexes: tuple[FileIndex, ...] = ()
    annotated_diff: str = ""
    diff_truncated: bool = False
    test_inspection: TestInspection = field(default_factory=TestInspection)
    chunk_index: int | None = None
    chunk_count: int | None = None

    @property
    def is_empty(self) -> bool:
        """True when there are no changed files with line-level detail or otherwise."""
        return self.analysis.is_empty

    @property
    def is_multi_chunk(self) -> bool:
        """True when this context is one of several diff chunks."""
        return bool(self.chunk_count and self.chunk_count > 1)

    @property
    def changed_paths(self) -> tuple[str, ...]:
        return tuple(index.path for index in self.file_indexes)

    def file_index_for_path(self, path: str) -> FileIndex | None:
        """Find a changed file by its exact current or old path."""
        for index in self.file_indexes:
            if path in (index.new_path, index.old_path):
                return index
        return None

    def with_test_inspection(self, inspection: TestInspection) -> "ReviewContext":
        """Return a copy of this context carrying a test inspection result."""
        return ReviewContext(
            base_sha=self.base_sha,
            target_sha=self.target_sha,
            base_label=self.base_label,
            target_label=self.target_label,
            base_title=self.base_title,
            target_title=self.target_title,
            raw_diff=self.raw_diff,
            analysis=self.analysis,
            file_indexes=self.file_indexes,
            annotated_diff=self.annotated_diff,
            diff_truncated=self.diff_truncated,
            test_inspection=inspection,
            chunk_index=self.chunk_index,
            chunk_count=self.chunk_count,
        )


# ---------------------------------------------------------------------------
# Building the context
# ---------------------------------------------------------------------------
def _build_file_index(file_diff: FileDiff) -> FileIndex:
    target_lines: dict[int, LineRecord] = {}
    base_lines: dict[int, LineRecord] = {}
    for hunk in file_diff.hunks:
        for line in hunk.lines:
            record = LineRecord(
                content=line.content,
                kind=line.kind,
                old_line=line.old_line,
                new_line=line.new_line,
            )
            if line.new_line is not None:
                target_lines[line.new_line] = record
            if line.old_line is not None:
                base_lines[line.old_line] = record
    return FileIndex(file_diff=file_diff, target_lines=target_lines, base_lines=base_lines)


def build_chunk_review_context(
    base_context: ReviewContext,
    analysis: DiffAnalysis,
    *,
    chunk_index: int | None = None,
    chunk_count: int | None = None,
) -> ReviewContext:
    """Build a context for one diff chunk, sharing base metadata/test inspection.

    The chunk is rendered without truncation: its size was already bounded by
    the Phase 4 chunk planner, and anything larger than the configured budget
    is deliberately shown in full and flagged instead of silently cut.
    """
    from reviewguard.analysis.chunking import rendered_size

    indexes = tuple(_build_file_index(file_diff) for file_diff in analysis.files)
    # rendered_size mirrors render_annotated_diff's accounting; a little slack
    # guarantees that a chunk is never truncated by rounding differences.
    limit = max(rendered_size(analysis) + 512, 1)
    annotated, truncated = render_annotated_diff(analysis, max_chars=limit)
    return ReviewContext(
        base_sha=base_context.base_sha,
        target_sha=base_context.target_sha,
        base_label=base_context.base_label,
        target_label=base_context.target_label,
        base_title=base_context.base_title,
        target_title=base_context.target_title,
        raw_diff=base_context.raw_diff,
        analysis=analysis,
        file_indexes=indexes,
        annotated_diff=annotated,
        diff_truncated=truncated,
        test_inspection=base_context.test_inspection,
        chunk_index=chunk_index,
        chunk_count=chunk_count,
    )


def build_review_context(
    comparison: CommitComparison,
    *,
    max_diff_chars: int = MAX_DIFF_CHARS,
    test_inspection: TestInspection | None = None,
) -> ReviewContext:
    """Build the review context from a Phase 2 commit comparison."""
    analysis = comparison.analysis
    indexes = tuple(_build_file_index(file_diff) for file_diff in analysis.files)
    annotated, truncated = render_annotated_diff(analysis, max_chars=max_diff_chars)
    return ReviewContext(
        base_sha=comparison.base.sha,
        target_sha=comparison.target.sha,
        base_label=comparison.base.short_sha,
        target_label=comparison.target.short_sha,
        base_title=comparison.base.title,
        target_title=comparison.target.title,
        raw_diff=comparison.raw_diff,
        analysis=analysis,
        file_indexes=indexes,
        annotated_diff=annotated,
        diff_truncated=truncated,
        test_inspection=test_inspection or TestInspection(),
        chunk_index=None,
        chunk_count=None,
    )


# ---------------------------------------------------------------------------
# Rendering the diff for prompts
# ---------------------------------------------------------------------------
def _format_hunk_header(old_start: int, old_count: int, new_start: int, new_count: int) -> str:
    return f"@@ -{old_start},{old_count} +{new_start},{new_count} @@"


def _format_file_lines(index: int, total: int, file_diff: FileDiff) -> list[str]:
    """Render one changed file as line-numbered prompt text."""
    lines = [
        f"=== FILE {index}/{total}: {file_diff.path} | status: {file_diff.status} "
        f"| +{file_diff.added_lines} / -{file_diff.removed_lines} ==="
    ]
    if file_diff.status == "renamed" and file_diff.old_path and file_diff.new_path:
        lines.append(f"Renamed from {file_diff.old_path} to {file_diff.new_path}")
    if file_diff.is_binary:
        lines.append("[binary file: no text diff available]")
        return lines
    if not file_diff.hunks:
        lines.append("[no line-by-line diff is available for this file]")
        return lines

    for hunk in file_diff.hunks:
        header = _format_hunk_header(hunk.old_start, hunk.old_count, hunk.new_start, hunk.new_count)
        if hunk.section_header:
            header += f" {hunk.section_header}"
        lines.append(header)
        for line in hunk.lines:
            old = str(line.old_line) if line.old_line is not None else "-"
            new = str(line.new_line) if line.new_line is not None else "-"
            if line.kind == LINE_ADDED:
                marker = "+"
            elif line.kind == LINE_REMOVED:
                marker = "-"
            elif line.kind == LINE_CONTEXT:
                marker = " "
            else:  # pragma: no cover - the analyzer only produces the three kinds
                marker = "?"
            lines.append(f"  base:{old:>4} target:{new:>4} | {marker} {line.content}")
    return lines


def render_annotated_diff(analysis: DiffAnalysis, *, max_chars: int = MAX_DIFF_CHARS) -> tuple[str, bool]:
    """Render every changed file with base/target line numbers for a prompt.

    Returns ``(text, truncated)``. When the diff is longer than ``max_chars``
    the text stops at a line boundary and a visible truncation marker is added.
    """
    if analysis.is_empty:
        return "(no changes)", False
    if max_chars <= 0:
        return "[... diff omitted ...]", True

    output: list[str] = []
    used = 0
    total = len(analysis.files)
    for number, file_diff in enumerate(analysis.files, start=1):
        for line in _format_file_lines(number, total, file_diff):
            addition = len(line) + 1
            if used + addition > max_chars:
                output.append("[... diff truncated because it is too large for the model context ...]")
                return "\n".join(output), True
            output.append(line)
            used += addition
        output.append("")
        used += 1
    return "\n".join(output).rstrip(), False


def render_change_summary(analysis: DiffAnalysis) -> str:
    """A short text summary of changed files used in the Final Review prompt."""
    if analysis.is_empty:
        return "No files changed."
    rows = []
    for file_diff in analysis.files:
        detail = f"+{file_diff.added_lines}/-{file_diff.removed_lines}"
        if file_diff.is_binary:
            detail += ", binary"
        elif not file_diff.hunks:
            detail += ", no line diff"
        path = file_diff.path
        if file_diff.status == "renamed" and file_diff.old_path:
            path = f"{file_diff.old_path} -> {file_diff.path}"
        rows.append(f"- [{file_diff.status}] {path} ({detail})")
    return "\n".join(rows)
