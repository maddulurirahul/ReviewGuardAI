"""Split a parsed diff into review-sized chunks without losing line references.

Large diffs used to be truncated before the review agents saw them, which meant
some changed files were never reviewed. This module splits the *parsed* diff
into chunks that fit inside a configurable character budget:

* whole files are kept together whenever they fit,
* otherwise whole hunks are kept together,
* a single oversized hunk is split at line boundaries, with an optional overlap
  so a problem spanning the boundary is still visible in the next chunk,
* every diff line keeps its original base/target line numbers and file path.

Nothing is silently dropped: every changed line of the original analysis ends
up in at least one chunk. ``plan_diff_chunks`` is deterministic and never
executes repository code.
"""

from __future__ import annotations

from dataclasses import dataclass

from reviewguard.analysis.diff_analyzer import (
    LINE_ADDED,
    LINE_CONTEXT,
    LINE_REMOVED,
    DiffAnalysis,
    DiffHunk,
    DiffLine,
    FileDiff,
)


@dataclass(frozen=True)
class ChunkSpan:
    """Min/max line span for one file side inside a chunk."""

    file_path: str
    side: str  # "base" or "target"
    start_line: int
    end_line: int


@dataclass(frozen=True)
class DiffChunk:
    """One independently reviewable part of a diff."""

    index: int
    analysis: DiffAnalysis
    files: tuple[str, ...]
    line_ranges: tuple[ChunkSpan, ...]
    char_count: int
    budget_exceeded: bool = False

    @property
    def file_count(self) -> int:
        return len(self.analysis.files)


@dataclass(frozen=True)
class ChunkPlan:
    """All chunks needed to cover a diff plus planning metadata."""

    chunks: tuple[DiffChunk, ...]
    total_files: int
    total_chars: int
    max_chunk_chars: int

    @property
    def chunk_count(self) -> int:
        return len(self.chunks)

    @property
    def oversized_chunks(self) -> int:
        return sum(1 for chunk in self.chunks if chunk.budget_exceeded)


# ---------------------------------------------------------------------------
# Rendering helpers (kept in sync with agents.context.render_annotated_diff)
# ---------------------------------------------------------------------------
def format_hunk_header(old_start: int, old_count: int, new_start: int, new_count: int) -> str:
    return f"@@ -{old_start},{old_count} +{new_start},{new_count} @@"


def render_file_lines(index: int, total: int, file_diff: FileDiff) -> list[str]:
    """Render one changed file exactly like the review prompt sees it."""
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
        header = format_hunk_header(hunk.old_start, hunk.old_count, hunk.new_start, hunk.new_count)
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


def rendered_size(analysis: DiffAnalysis) -> int:
    """Characters consumed by the annotated diff (same accounting as the renderer)."""
    if analysis.is_empty:
        return len("(no changes)")
    total = 0
    for number, file_diff in enumerate(analysis.files, start=1):
        for line in render_file_lines(number, len(analysis.files), file_diff):
            total += len(line) + 1
        total += 1  # blank line between files
    return total


# ---------------------------------------------------------------------------
# Building fragments
# ---------------------------------------------------------------------------
def _fragment_from_hunk(file_diff: FileDiff, hunk: DiffHunk) -> FileDiff:
    return FileDiff(
        old_path=file_diff.old_path,
        new_path=file_diff.new_path,
        status=file_diff.status,
        hunks=(hunk,),
        changed_sections=(),
        added_lines=sum(1 for line in hunk.lines if line.kind == LINE_ADDED),
        removed_lines=sum(1 for line in hunk.lines if line.kind == LINE_REMOVED),
        is_binary=file_diff.is_binary,
    )


def _hunk_from_lines(original: DiffHunk, lines: list[DiffLine]) -> DiffHunk:
    """Build a sub-hunk that preserves every line's original line numbers."""
    old_numbers = [line.old_line for line in lines if line.old_line is not None]
    new_numbers = [line.new_line for line in lines if line.new_line is not None]
    old_start = old_numbers[0] if old_numbers else original.old_start
    new_start = new_numbers[0] if new_numbers else original.new_start
    old_count = sum(1 for line in lines if line.kind in (LINE_CONTEXT, LINE_REMOVED))
    new_count = sum(1 for line in lines if line.kind in (LINE_CONTEXT, LINE_ADDED))
    return DiffHunk(
        old_start=old_start,
        old_count=old_count,
        new_start=new_start,
        new_count=new_count,
        section_header=original.section_header,
        lines=tuple(lines),
    )


def _merge_fragment(files: list[FileDiff], fragment: FileDiff) -> list[FileDiff]:
    """Append a file/hunk fragment, merging consecutive hunks of the same file."""
    if files:
        last = files[-1]
        if (
            last.path == fragment.path
            and last.old_path == fragment.old_path
            and last.new_path == fragment.new_path
            and last.status == fragment.status
            and last.is_binary == fragment.is_binary
            and not last.is_binary
        ):
            merged = FileDiff(
                old_path=last.old_path,
                new_path=last.new_path,
                status=last.status,
                hunks=last.hunks + fragment.hunks,
                changed_sections=(),
                added_lines=last.added_lines + fragment.added_lines,
                removed_lines=last.removed_lines + fragment.removed_lines,
                is_binary=False,
            )
            return files[:-1] + [merged]
    return files + [fragment]


def _chunk_span(files: list[FileDiff]) -> tuple[tuple[str, ...], tuple[ChunkSpan, ...]]:
    paths: list[str] = []
    spans: list[ChunkSpan] = []
    for file_diff in files:
        if file_diff.path not in paths:
            paths.append(file_diff.path)
        old_lines = [
            line.old_line
            for hunk in file_diff.hunks
            for line in hunk.lines
            if line.old_line is not None
        ]
        new_lines = [
            line.new_line
            for hunk in file_diff.hunks
            for line in hunk.lines
            if line.new_line is not None
        ]
        if old_lines:
            spans.append(ChunkSpan(file_diff.path, "base", min(old_lines), max(old_lines)))
        if new_lines:
            spans.append(ChunkSpan(file_diff.path, "target", min(new_lines), max(new_lines)))
    # Merge identical file/side ranges if a file appears twice in one chunk.
    merged: list[ChunkSpan] = []
    for span in spans:
        existing = next(
            (item for item in merged if item.file_path == span.file_path and item.side == span.side),
            None,
        )
        if existing is None:
            merged.append(span)
        else:
            replacement = ChunkSpan(
                span.file_path,
                span.side,
                min(existing.start_line, span.start_line),
                max(existing.end_line, span.end_line),
            )
            merged[merged.index(existing)] = replacement
    return tuple(paths), tuple(merged)


def _make_chunk(files: list[FileDiff], budget: int) -> tuple[DiffChunk, int]:
    analysis = DiffAnalysis(files=tuple(files))
    size = rendered_size(analysis)
    paths, spans = _chunk_span(files)
    chunk = DiffChunk(
        index=0,
        analysis=analysis,
        files=paths,
        line_ranges=spans,
        char_count=size,
        budget_exceeded=size > budget,
    )
    return chunk, size


# ---------------------------------------------------------------------------
# Public planner
# ---------------------------------------------------------------------------
def plan_diff_chunks(
    analysis: DiffAnalysis,
    max_chunk_chars: int = 12000,
    overlap_chars: int = 0,
) -> ChunkPlan:
    """Split ``analysis`` into chunks of at most ``max_chunk_chars`` characters.

    A single diff line longer than the whole budget cannot be split without
    corrupting its evidence, so it becomes its own chunk and is marked
    ``budget_exceeded`` (never dropped or silently truncated).
    """
    if max_chunk_chars <= 0:
        raise ValueError("max_chunk_chars must be greater than 0")
    overlap_chars = max(0, int(overlap_chars))
    total_chars = rendered_size(analysis)
    if analysis.is_empty:
        return ChunkPlan(chunks=(), total_files=0, total_chars=0, max_chunk_chars=max_chunk_chars)

    budget = max(int(max_chunk_chars), 1)
    completed_files: list[list[FileDiff]] = []
    current: list[FileDiff] = []

    def current_size_with(fragment: FileDiff | None = None) -> int:
        files = list(current)
        if fragment is not None:
            files = _merge_fragment(files, fragment)
        return rendered_size(DiffAnalysis(files=tuple(files)))

    def flush() -> None:
        nonlocal current
        if current:
            completed_files.append(current)
            current = []

    # A whole file that fits is kept as one unit; this avoids splitting logical
    # sections when the file already fits.
    for file_diff in analysis.files:
        whole_size = rendered_size(DiffAnalysis(files=(file_diff,)))
        if not current and whole_size <= budget:
            current = [file_diff]
            continue
        if current:
            merged = _merge_fragment(list(current), file_diff)
            if rendered_size(DiffAnalysis(files=tuple(merged))) <= budget:
                current = merged
                continue
            flush()
        if whole_size <= budget:
            current = [file_diff]
            continue

        # File is larger than the budget: try whole hunks, then split lines.
        if not file_diff.hunks:
            # Binary/mode-only file with an enormous path: keep intact.
            completed_files.append([file_diff])
            continue
        for hunk in file_diff.hunks:
            hunk_fragment = _fragment_from_hunk(file_diff, hunk)
            hunk_size = rendered_size(DiffAnalysis(files=(hunk_fragment,)))
            if hunk_size <= budget:
                if current and current_size_with(hunk_fragment) <= budget:
                    current = _merge_fragment(current, hunk_fragment)
                else:
                    flush()
                    current = [hunk_fragment]
                continue

            # Single hunk larger than the budget: split at line boundaries.
            flush()
            lines = list(hunk.lines)
            start = 0
            total_lines = len(lines)
            while start < total_lines:
                segment: list[DiffLine] = [lines[start]]
                end = start + 1
                while end < total_lines:
                    trial = segment + [lines[end]]
                    trial_fragment = _fragment_from_hunk(
                        file_diff, _hunk_from_lines(hunk, trial)
                    )
                    if rendered_size(DiffAnalysis(files=(trial_fragment,))) <= budget:
                        segment = trial
                        end += 1
                    else:
                        break

                segment_fragment = _fragment_from_hunk(
                    file_diff, _hunk_from_lines(hunk, segment)
                )
                completed_files.append([segment_fragment])
                if end >= total_lines:
                    break

                # Choose an overlap from the tail of this segment that still
                # leaves room for the next new line in the following chunk.
                next_line = lines[end]
                overlap_count = 0
                max_overlap = min(len(segment) - 1, len(segment))
                while overlap_count < max_overlap:
                    candidate_count = overlap_count + 1
                    overlap_lines = segment[-candidate_count:] + [next_line]
                    trial_fragment = _fragment_from_hunk(
                        file_diff, _hunk_from_lines(hunk, overlap_lines)
                    )
                    overlap_size = rendered_size(DiffAnalysis(files=(trial_fragment,)))
                    overlap_chars_used = sum(len(line.content) + 1 for line in segment[-candidate_count:])
                    if overlap_chars_used > overlap_chars or overlap_size > budget:
                        break
                    overlap_count = candidate_count
                start = end - overlap_count

    flush()

    chunks: list[DiffChunk] = []
    for number, files in enumerate(completed_files, start=1):
        chunk, _ = _make_chunk(files, budget)
        chunks.append(
            DiffChunk(
                index=number,
                analysis=chunk.analysis,
                files=chunk.files,
                line_ranges=chunk.line_ranges,
                char_count=chunk.char_count,
                budget_exceeded=chunk.budget_exceeded,
            )
        )
    return ChunkPlan(
        chunks=tuple(chunks),
        total_files=len(analysis.files),
        total_chars=total_chars,
        max_chunk_chars=budget,
    )


def describe_chunk_files(
    files: tuple[FileDiff, ...] | list[FileDiff],
) -> tuple[tuple[str, ...], tuple[ChunkSpan, ...]]:
    """Return unique file paths and base/target line spans for a list of files."""
    return _chunk_span(list(files))


def count_covered_diff_lines(plan: ChunkPlan) -> int:
    """Count line occurrences covered by chunks (used by integrity tests)."""
    return sum(
        1
        for chunk in plan.chunks
        for file_diff in chunk.analysis.files
        for hunk in file_diff.hunks
        for _ in hunk.lines
    )
