"""Unit tests for Phase 4 diff chunk planning and chunk contexts."""

from __future__ import annotations

import unittest

from reviewguard.agents.context import build_chunk_review_context, build_review_context
from reviewguard.agents.prompts import build_finding_prompt, render_comparison_header
from reviewguard.analysis.chunking import (
    count_covered_diff_lines,
    plan_diff_chunks,
    rendered_size,
)
from reviewguard.analysis.diff_analyzer import analyze_diff
from tests.agent_test_helpers import make_comparison


def added_file_diff(path: str, count: int, *, prefix: str = "value") -> str:
    """Build a unified diff adding ``count`` uniquely named lines to ``path``."""
    lines = [f"{prefix}_{index}_{path.replace('.', '_')} = {index}" for index in range(1, count + 1)]
    body = "\n".join("+" + line for line in lines)
    return (
        f"diff --git a/{path} b/{path}\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        f"+++ b/{path}\n"
        f"@@ -0,0 +1,{count} @@\n"
        f"{body}\n"
    )


def line_tokens(analysis) -> list[tuple]:
    """Every diff line with the evidence that must survive chunking."""
    tokens: list[tuple] = []
    for file_diff in analysis.files:
        for hunk in file_diff.hunks:
            for line in hunk.lines:
                tokens.append(
                    (
                        file_diff.path,
                        file_diff.status,
                        line.kind,
                        line.content,
                        line.old_line,
                        line.new_line,
                    )
                )
    return tokens


def sample_three_file_diff() -> str:
    return (
        added_file_diff("a.py", 8)
        + added_file_diff("b.py", 8)
        + added_file_diff("c.py", 8)
    )


class ChunkPlannerTests(unittest.TestCase):
    def test_small_diff_is_not_split(self) -> None:
        comparison = make_comparison(sample_three_file_diff())
        plan = plan_diff_chunks(comparison.analysis, max_chunk_chars=5000, overlap_chars=100)

        self.assertEqual(plan.chunk_count, 1)
        self.assertEqual(plan.total_files, 3)
        self.assertEqual(plan.total_chars, rendered_size(comparison.analysis))
        self.assertEqual(plan.chunks[0].files, ("a.py", "b.py", "c.py"))
        self.assertFalse(plan.chunks[0].budget_exceeded)
        self.assertEqual(line_tokens(plan.chunks[0].analysis), line_tokens(comparison.analysis))
        self.assertEqual(plan.chunks[0].line_ranges[0].file_path, "a.py")

    def test_empty_diff_plans_no_chunks(self) -> None:
        comparison = make_comparison("")
        plan = plan_diff_chunks(comparison.analysis, max_chunk_chars=500)

        self.assertEqual(plan.chunk_count, 0)
        self.assertEqual(plan.total_files, 0)
        self.assertEqual(plan.total_chars, 0)

    def test_invalid_budget_is_rejected(self) -> None:
        analysis = make_comparison(added_file_diff("a.py", 1)).analysis
        with self.assertRaises(ValueError):
            plan_diff_chunks(analysis, max_chunk_chars=0)

    def test_whole_files_are_grouped_when_they_fit(self) -> None:
        comparison = make_comparison(sample_three_file_diff())
        plan = plan_diff_chunks(comparison.analysis, max_chunk_chars=1200, overlap_chars=100)

        # a.py + b.py fit together; c.py would exceed the budget and becomes chunk 2.
        self.assertEqual(plan.chunk_count, 2)
        self.assertEqual(plan.chunks[0].files, ("a.py", "b.py"))
        self.assertEqual(plan.chunks[1].files, ("c.py",))
        self.assertTrue(all(chunk.char_count <= 1200 for chunk in plan.chunks))
        covered = {
            token
            for chunk in plan.chunks
            for token in line_tokens(chunk.analysis)
        }
        self.assertEqual(covered, set(line_tokens(comparison.analysis)))

    def test_large_file_is_split_without_losing_lines_or_numbers(self) -> None:
        diff = added_file_diff("large.py", 12)
        comparison = make_comparison(diff)
        original_tokens = line_tokens(comparison.analysis)
        plan = plan_diff_chunks(comparison.analysis, max_chunk_chars=350, overlap_chars=0)

        self.assertGreater(plan.chunk_count, 1)
        self.assertTrue(all(chunk.char_count <= 350 for chunk in plan.chunks))
        self.assertTrue(all(not chunk.budget_exceeded for chunk in plan.chunks))
        merged_tokens = [token for chunk in plan.chunks for token in line_tokens(chunk.analysis)]
        self.assertEqual(set(merged_tokens), set(original_tokens))
        self.assertEqual(len(merged_tokens), len(original_tokens))
        self.assertEqual(count_covered_diff_lines(plan), len(original_tokens))
        # Exact target line numbers from the original diff are preserved.
        seen_lines = [token[5] for token in merged_tokens]
        self.assertEqual(seen_lines, list(range(1, 13)))

    def test_overlap_repeats_boundary_lines_in_adjacent_chunks(self) -> None:
        comparison = make_comparison(added_file_diff("large.py", 8))
        plan = plan_diff_chunks(comparison.analysis, max_chunk_chars=450, overlap_chars=120)

        self.assertGreater(plan.chunk_count, 1)
        first = set(line_tokens(plan.chunks[0].analysis))
        second = set(line_tokens(plan.chunks[1].analysis))
        self.assertTrue(first & second, "adjacent chunks should share overlap lines")
        self.assertTrue(all(not chunk.budget_exceeded for chunk in plan.chunks))
        self.assertEqual(
            set().union(*(set(line_tokens(chunk.analysis)) for chunk in plan.chunks)),
            set(line_tokens(comparison.analysis)),
        )

    def test_oversized_single_line_is_kept_in_full_and_flagged(self) -> None:
        long_line = "payload = '" + ("x" * 400) + "'"
        diff = (
            "diff --git a/huge.py b/huge.py\n"
            "new file mode 100644\n"
            "--- /dev/null\n"
            "+++ b/huge.py\n"
            "@@ -0,0 +1,1 @@\n"
            f"+{long_line}\n"
        )
        comparison = make_comparison(diff)
        plan = plan_diff_chunks(comparison.analysis, max_chunk_chars=120, overlap_chars=20)

        self.assertEqual(plan.chunk_count, 1)
        chunk = plan.chunks[0]
        self.assertTrue(chunk.budget_exceeded)
        self.assertEqual(chunk.files, ("huge.py",))
        tokens = line_tokens(chunk.analysis)
        self.assertEqual(len(tokens), 1)
        self.assertEqual(tokens[0][3], long_line)

    def test_multiple_hunks_are_split_at_hunk_boundaries_when_possible(self) -> None:
        diff = (
            "diff --git a/two_hunks.py b/two_hunks.py\n"
            "--- a/two_hunks.py\n"
            "+++ b/two_hunks.py\n"
            "@@ -1,3 +1,3 @@\n"
            " line one\n"
            "-old two\n"
            "+new two\n"
            " line three\n"
            "@@ -40,3 +40,3 @@\n"
            " line forty\n"
            "-old forty-one\n"
            "+new forty-one\n"
            " line forty-two\n"
        )
        analysis = analyze_diff(diff)
        whole = rendered_size(analysis)
        one_hunk = rendered_size(
            type(analysis)(files=(type(analysis.files[0])(
                old_path="two_hunks.py",
                new_path="two_hunks.py",
                status="modified",
                hunks=(analysis.files[0].hunks[0],),
                added_lines=1,
                removed_lines=1,
            ),))
        )
        budget = max(whole - 10, one_hunk + 5)
        plan = plan_diff_chunks(analysis, max_chunk_chars=budget, overlap_chars=0)

        self.assertGreater(plan.chunk_count, 1)
        covered = {
            token
            for chunk in plan.chunks
            for token in line_tokens(chunk.analysis)
        }
        self.assertEqual(covered, set(line_tokens(analysis)))
        # Both hunks' exact old/new line numbers survive.
        self.assertIn(("two_hunks.py", "modified", "added", "new forty-one", None, 41), covered)
        self.assertIn(("two_hunks.py", "modified", "removed", "old forty-one", 41, None), covered)

    def test_binary_and_header_only_files_are_not_dropped(self) -> None:
        diff = (
            "diff --git a/logo.bin b/logo.bin\n"
            "index 111..222 100644\n"
            "Binary files a/logo.bin and b/logo.bin differ\n"
            "diff --git a/run.sh b/run.sh\n"
            "old mode 100644\n"
            "new mode 100755\n"
        )
        comparison = make_comparison(diff)
        plan = plan_diff_chunks(comparison.analysis, max_chunk_chars=50, overlap_chars=0)

        paths = [path for chunk in plan.chunks for path in chunk.files]
        self.assertIn("logo.bin", paths)
        self.assertIn("run.sh", paths)
        self.assertTrue(any(chunk.budget_exceeded for chunk in plan.chunks))

    def test_line_ranges_describe_files_and_sides(self) -> None:
        comparison = make_comparison(added_file_diff("a.py", 5))
        plan = plan_diff_chunks(comparison.analysis, max_chunk_chars=5000)
        ranges = plan.chunks[0].line_ranges

        self.assertTrue(any(item.file_path == "a.py" and item.side == "target" for item in ranges))
        target = next(item for item in ranges if item.file_path == "a.py" and item.side == "target")
        self.assertEqual((target.start_line, target.end_line), (1, 5))


class ChunkContextTests(unittest.TestCase):
    def setUp(self) -> None:
        self.comparison = make_comparison(sample_three_file_diff())
        self.base_context = build_review_context(self.comparison, max_diff_chars=100_000)
        self.plan = plan_diff_chunks(self.comparison.analysis, max_chunk_chars=600, overlap_chars=60)

    def test_chunk_context_is_not_truncated_and_keeps_metadata(self) -> None:
        chunk = self.plan.chunks[1]
        context = build_chunk_review_context(
            self.base_context,
            chunk.analysis,
            chunk_index=chunk.index,
            chunk_count=len(self.plan.chunks),
        )

        self.assertFalse(context.diff_truncated)
        self.assertEqual(context.chunk_index, 2)
        self.assertEqual(context.chunk_count, 3)
        self.assertTrue(context.is_multi_chunk)
        self.assertEqual(context.changed_paths, ("b.py",))
        self.assertEqual(context.base_sha, self.base_context.base_sha)
        self.assertEqual(context.target_label, self.base_context.target_label)
        self.assertIn("=== FILE 1/1: b.py", context.annotated_diff)
        self.assertNotIn("a.py", context.annotated_diff)
        for token in line_tokens(chunk.analysis):
            self.assertIn(token[3], context.annotated_diff)
        self.assertNotIn("diff truncated", context.annotated_diff)

    def test_oversized_chunk_context_is_shown_without_truncation(self) -> None:
        long_line = "x" * 600
        diff = (
            "diff --git a/huge.py b/huge.py\n"
            "new file mode 100644\n"
            "--- /dev/null\n"
            "+++ b/huge.py\n"
            "@@ -0,0 +1,1 @@\n"
            f"+{long_line}\n"
        )
        comparison = make_comparison(diff)
        base = build_review_context(comparison, max_diff_chars=100_000)
        chunk = plan_diff_chunks(comparison.analysis, max_chunk_chars=120).chunks[0]
        context = build_chunk_review_context(base, chunk.analysis, chunk_index=1, chunk_count=1)

        self.assertTrue(chunk.budget_exceeded)
        self.assertFalse(context.diff_truncated)
        self.assertIn(long_line, context.annotated_diff)

    def test_multi_chunk_prompt_has_chunk_marker_but_single_chunk_prompt_does_not(self) -> None:
        multi_context = build_chunk_review_context(
            self.base_context, self.plan.chunks[0].analysis, chunk_index=1, chunk_count=3
        )
        header = render_comparison_header(multi_context)
        self.assertIn("Diff chunk: 1 of 3", header)
        prompt = build_finding_prompt(multi_context, None)
        self.assertIn("Diff chunk: 1 of 3", prompt)

        single_header = render_comparison_header(self.base_context)
        self.assertNotIn("Diff chunk:", single_header)
        single_prompt = build_finding_prompt(self.base_context, None)
        self.assertNotIn("Diff chunk:", single_prompt)


if __name__ == "__main__":
    unittest.main()
