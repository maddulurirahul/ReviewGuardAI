"""Tests for reviewguard.analysis.diff_analyzer (pure text parsing, no git needed)."""

from __future__ import annotations

import unittest

from reviewguard.analysis.diff_analyzer import (
    LINE_ADDED,
    LINE_CONTEXT,
    LINE_REMOVED,
    DiffAnalysis,
    analyze_diff,
)


def lines_of(diff: str, file_index: int = 0):
    """Flatten all hunk lines of one file into (kind, content, old_line, new_line)."""
    file_diff = analyze_diff(diff).files[file_index]
    return [(line.kind, line.content, line.old_line, line.new_line) for hunk in file_diff.hunks for line in hunk.lines]


MODIFIED_DIFF = """\
diff --git a/app.py b/app.py
index 1111111..2222222 100644
--- a/app.py
+++ b/app.py
@@ -1,5 +1,6 @@
 def greet(name):
-    return "Hello " + name
+    greeting = "Hello " + name
+    return greeting
 
 print(greet("World"))
 # end
"""

ADDED_DIFF = """\
diff --git a/new_file.py b/new_file.py
new file mode 100644
index 0000000..abc1234
--- /dev/null
+++ b/new_file.py
@@ -0,0 +1,4 @@
+line one
+line two
+line three
+line four
"""

DELETED_DIFF = """\
diff --git a/old.py b/old.py
deleted file mode 100644
index abc1234..0000000
--- a/old.py
+++ /dev/null
@@ -1,3 +0,0 @@
-first
-second
-third
"""

RENAMED_DIFF = """\
diff --git a/old_name.py b/new_name.py
similarity index 70%
rename from old_name.py
rename to new_name.py
index abc1234..def5678 100644
--- a/old_name.py
+++ b/new_name.py
@@ -1,4 +1,5 @@
 import os
-x = 1
+x = 2
+y = 3
 print(x)
 return
"""


class AddedFileTests(unittest.TestCase):
    def test_added_file_metadata(self) -> None:
        analysis = analyze_diff(ADDED_DIFF)
        self.assertEqual(len(analysis.files), 1)
        file_diff = analysis.files[0]

        self.assertEqual(file_diff.status, "added")
        self.assertIsNone(file_diff.old_path)
        self.assertEqual(file_diff.new_path, "new_file.py")
        self.assertEqual(file_diff.path, "new_file.py")
        self.assertEqual(file_diff.added_lines, 4)
        self.assertEqual(file_diff.removed_lines, 0)
        self.assertEqual(len(analysis.added_files), 1)
        self.assertEqual(analysis.modified_files, ())
        self.assertEqual(analysis.deleted_files, ())
        self.assertEqual(analysis.renamed_files, ())

    def test_added_file_line_numbers(self) -> None:
        self.assertEqual(
            lines_of(ADDED_DIFF),
            [
                (LINE_ADDED, "line one", None, 1),
                (LINE_ADDED, "line two", None, 2),
                (LINE_ADDED, "line three", None, 3),
                (LINE_ADDED, "line four", None, 4),
            ],
        )

    def test_added_file_section(self) -> None:
        file_diff = analyze_diff(ADDED_DIFF).files[0]
        self.assertEqual(len(file_diff.changed_sections), 1)
        section = file_diff.changed_sections[0]
        self.assertEqual(section.kind, "added")
        self.assertIsNone(section.old_start)
        self.assertIsNone(section.old_end)
        self.assertEqual((section.new_start, section.new_end), (1, 4))
        self.assertEqual((section.added_lines, section.removed_lines), (4, 0))


class DeletedFileTests(unittest.TestCase):
    def test_deleted_file_metadata(self) -> None:
        analysis = analyze_diff(DELETED_DIFF)
        file_diff = analysis.files[0]

        self.assertEqual(file_diff.status, "deleted")
        self.assertEqual(file_diff.old_path, "old.py")
        self.assertIsNone(file_diff.new_path)
        self.assertEqual(file_diff.path, "old.py")
        self.assertEqual(file_diff.added_lines, 0)
        self.assertEqual(file_diff.removed_lines, 3)
        self.assertEqual(len(analysis.deleted_files), 1)
        self.assertEqual(analysis.total_removed_lines, 3)

    def test_deleted_file_line_numbers(self) -> None:
        self.assertEqual(
            lines_of(DELETED_DIFF),
            [
                (LINE_REMOVED, "first", 1, None),
                (LINE_REMOVED, "second", 2, None),
                (LINE_REMOVED, "third", 3, None),
            ],
        )

    def test_deleted_file_section(self) -> None:
        section = analyze_diff(DELETED_DIFF).files[0].changed_sections[0]
        self.assertEqual(section.kind, "removed")
        self.assertEqual((section.old_start, section.old_end), (1, 3))
        self.assertIsNone(section.new_start)
        self.assertIsNone(section.new_end)


class ModifiedFileTests(unittest.TestCase):
    def test_modified_file_metadata(self) -> None:
        analysis = analyze_diff(MODIFIED_DIFF)
        file_diff = analysis.files[0]

        self.assertEqual(file_diff.status, "modified")
        self.assertEqual(file_diff.old_path, "app.py")
        self.assertEqual(file_diff.new_path, "app.py")
        self.assertEqual(file_diff.added_lines, 2)
        self.assertEqual(file_diff.removed_lines, 1)
        self.assertEqual(len(analysis.modified_files), 1)
        self.assertEqual(file_diff.hunks[0].old_start, 1)
        self.assertEqual(file_diff.hunks[0].old_count, 5)
        self.assertEqual(file_diff.hunks[0].new_start, 1)
        self.assertEqual(file_diff.hunks[0].new_count, 6)

    def test_modified_file_line_numbers_are_accurate(self) -> None:
        self.assertEqual(
            lines_of(MODIFIED_DIFF),
            [
                (LINE_CONTEXT, "def greet(name):", 1, 1),
                (LINE_REMOVED, '    return "Hello " + name', 2, None),
                (LINE_ADDED, '    greeting = "Hello " + name', None, 2),
                (LINE_ADDED, "    return greeting", None, 3),
                (LINE_CONTEXT, "", 3, 4),
                (LINE_CONTEXT, 'print(greet("World"))', 4, 5),
                (LINE_CONTEXT, "# end", 5, 6),
            ],
        )

    def test_modified_file_changed_section(self) -> None:
        file_diff = analyze_diff(MODIFIED_DIFF).files[0]
        self.assertEqual(len(file_diff.changed_sections), 1)
        section = file_diff.changed_sections[0]
        self.assertEqual(section.kind, "mixed")
        self.assertEqual((section.old_start, section.old_end), (2, 2))
        self.assertEqual((section.new_start, section.new_end), (2, 3))
        self.assertEqual((section.added_lines, section.removed_lines), (2, 1))
        self.assertEqual([line.content for line in section.lines], [
            '    return "Hello " + name',
            '    greeting = "Hello " + name',
            "    return greeting",
        ])

    def test_counts_only_added_and_removed_lines(self) -> None:
        file_diff = analyze_diff(MODIFIED_DIFF).files[0]
        self.assertEqual(file_diff.added_lines, 2)
        self.assertEqual(file_diff.removed_lines, 1)


class RenamedFileTests(unittest.TestCase):
    def test_renamed_file_with_edits(self) -> None:
        analysis = analyze_diff(RENAMED_DIFF)
        file_diff = analysis.files[0]

        self.assertEqual(file_diff.status, "renamed")
        self.assertEqual(file_diff.old_path, "old_name.py")
        self.assertEqual(file_diff.new_path, "new_name.py")
        self.assertEqual(file_diff.path, "new_name.py")
        self.assertTrue(file_diff.is_renamed)
        self.assertEqual(len(analysis.renamed_files), 1)
        self.assertEqual((file_diff.added_lines, file_diff.removed_lines), (2, 1))
        self.assertEqual(
            lines_of(RENAMED_DIFF),
            [
                (LINE_CONTEXT, "import os", 1, 1),
                (LINE_REMOVED, "x = 1", 2, None),
                (LINE_ADDED, "x = 2", None, 2),
                (LINE_ADDED, "y = 3", None, 3),
                (LINE_CONTEXT, "print(x)", 3, 4),
                (LINE_CONTEXT, "return", 4, 5),
            ],
        )

    def test_pure_rename_without_content_changes(self) -> None:
        diff = (
            "diff --git a/a.txt b/b.txt\n"
            "similarity index 100%\n"
            "rename from a.txt\n"
            "rename to b.txt\n"
        )
        file_diff = analyze_diff(diff).files[0]

        self.assertEqual(file_diff.status, "renamed")
        self.assertEqual((file_diff.old_path, file_diff.new_path), ("a.txt", "b.txt"))
        self.assertEqual(file_diff.hunks, ())
        self.assertEqual((file_diff.added_lines, file_diff.removed_lines), (0, 0))
        self.assertFalse(file_diff.has_line_details)
        self.assertFalse(file_diff.is_binary)


class LineNumberAccuracyTests(unittest.TestCase):
    # Valid diff: hunk 1 covers old lines 1-5 / new lines 1-4, hunk 2 covers
    # old lines 20-22 / new lines 19-23 (the new file is one line shorter).
    MULTI_HUNK_DIFF = """\
diff --git a/mod.py b/mod.py
index 1111111..2222222 100644
--- a/mod.py
+++ b/mod.py
@@ -1,5 +1,4 @@
 import sys
-
-def one():
-    return 1
+def one():
+    return 2
 # end
@@ -20,3 +19,5 @@ def two():
     x = 1
+    y = 2
+    z = 3
     return x
     # done
"""

    def test_multiple_hunks_keep_their_own_line_numbers(self) -> None:
        file_diff = analyze_diff(self.MULTI_HUNK_DIFF).files[0]
        self.assertEqual(len(file_diff.hunks), 2)

        first, second = file_diff.hunks
        self.assertEqual((first.old_start, first.old_count, first.new_start, first.new_count), (1, 5, 1, 4))
        self.assertEqual((second.old_start, second.old_count, second.new_start, second.new_count), (20, 3, 19, 5))
        self.assertEqual(second.section_header, "def two():")

        self.assertEqual(
            [(line.kind, line.content, line.old_line, line.new_line) for line in first.lines],
            [
                (LINE_CONTEXT, "import sys", 1, 1),
                (LINE_REMOVED, "", 2, None),
                (LINE_REMOVED, "def one():", 3, None),
                (LINE_REMOVED, "    return 1", 4, None),
                (LINE_ADDED, "def one():", None, 2),
                (LINE_ADDED, "    return 2", None, 3),
                (LINE_CONTEXT, "# end", 5, 4),
            ],
        )

        self.assertEqual(
            [(line.kind, line.content, line.old_line, line.new_line) for line in second.lines],
            [
                (LINE_CONTEXT, "    x = 1", 20, 19),
                (LINE_ADDED, "    y = 2", None, 20),
                (LINE_ADDED, "    z = 3", None, 21),
                (LINE_CONTEXT, "    return x", 21, 22),
                (LINE_CONTEXT, "    # done", 22, 23),
            ],
        )

    def test_changed_sections_do_not_include_context_lines(self) -> None:
        file_diff = analyze_diff(self.MULTI_HUNK_DIFF).files[0]
        self.assertEqual(len(file_diff.changed_sections), 2)

        first, second = file_diff.changed_sections
        self.assertEqual(first.kind, "mixed")
        self.assertEqual((first.old_start, first.old_end), (2, 4))
        self.assertEqual((first.new_start, first.new_end), (2, 3))
        self.assertEqual(second.kind, "added")
        self.assertIsNone(second.old_start)
        self.assertEqual((second.new_start, second.new_end), (20, 21))
        self.assertEqual((file_diff.added_lines, file_diff.removed_lines), (4, 3))

    def test_single_line_hunk_without_counts(self) -> None:
        diff = (
            "diff --git a/a.txt b/a.txt\n"
            "index 111..222 100644\n"
            "--- a/a.txt\n"
            "+++ b/a.txt\n"
            "@@ -1 +1 @@\n"
            "-hi\n"
            "+hello\n"
        )
        hunk = analyze_diff(diff).files[0].hunks[0]
        self.assertEqual((hunk.old_start, hunk.old_count, hunk.new_start, hunk.new_count), (1, 1, 1, 1))
        self.assertEqual(
            [(line.kind, line.content, line.old_line, line.new_line) for line in hunk.lines],
            [(LINE_REMOVED, "hi", 1, None), (LINE_ADDED, "hello", None, 1)],
        )

    def test_no_newline_marker_is_not_counted_as_a_line(self) -> None:
        diff = (
            "diff --git a/note.txt b/note.txt\n"
            "index 111..222 100644\n"
            "--- a/note.txt\n"
            "+++ b/note.txt\n"
            "@@ -1,2 +1,2 @@\n"
            " line one\n"
            "-line two\n"
            "\\ No newline at end of file\n"
            "+line two updated\n"
            "\\ No newline at end of file\n"
        )
        file_diff = analyze_diff(diff).files[0]
        self.assertEqual(
            lines_of(diff),
            [
                (LINE_CONTEXT, "line one", 1, 1),
                (LINE_REMOVED, "line two", 2, None),
                (LINE_ADDED, "line two updated", None, 2),
            ],
        )
        self.assertEqual((file_diff.added_lines, file_diff.removed_lines), (1, 1))

    def test_added_file_hunk_starting_at_zero(self) -> None:
        hunk = analyze_diff(ADDED_DIFF).files[0].hunks[0]
        self.assertEqual((hunk.old_start, hunk.old_count), (0, 0))
        self.assertEqual((hunk.new_start, hunk.new_count), (1, 4))

    def test_deleted_file_hunk_ending_at_zero(self) -> None:
        hunk = analyze_diff(DELETED_DIFF).files[0].hunks[0]
        self.assertEqual((hunk.new_start, hunk.new_count), (0, 0))
        self.assertEqual((hunk.old_start, hunk.old_count), (1, 3))

    def test_empty_context_line_without_leading_space(self) -> None:
        diff = (
            "diff --git a/a.txt b/a.txt\n"
            "--- a/a.txt\n"
            "+++ b/a.txt\n"
            "@@ -1,3 +1,3 @@\n"
            " first\n"
            "\n"
            "-third\n"
            "+THIRD\n"
        )
        self.assertEqual(
            lines_of(diff),
            [
                (LINE_CONTEXT, "first", 1, 1),
                (LINE_CONTEXT, "", 2, 2),
                (LINE_REMOVED, "third", 3, None),
                (LINE_ADDED, "THIRD", None, 3),
            ],
        )


class SpecialFileTests(unittest.TestCase):
    def test_path_with_spaces_and_unicode(self) -> None:
        diff = (
            "diff --git a/my folder/caf\u00e9 file.txt b/my folder/caf\u00e9 file.txt\n"
            "index 111..222 100644\n"
            "--- a/my folder/caf\u00e9 file.txt\n"
            "+++ b/my folder/caf\u00e9 file.txt\n"
            "@@ -1 +1 @@\n"
            "-hi\n"
            "+hello\n"
        )
        file_diff = analyze_diff(diff).files[0]
        self.assertEqual(file_diff.path, "my folder/caf\u00e9 file.txt")
        self.assertEqual((file_diff.added_lines, file_diff.removed_lines), (1, 1))

    def test_quoted_path_is_decoded(self) -> None:
        diff = (
            'diff --git "a/we\\"ird.txt" "b/we\\"ird.txt"\n'
            "index 111..222 100644\n"
            '--- "a/we\\"ird.txt"\n'
            '+++ "b/we\\"ird.txt"\n'
            "@@ -1 +1 @@\n"
            "-a\n"
            "+b\n"
        )
        file_diff = analyze_diff(diff).files[0]
        self.assertEqual(file_diff.old_path, 'we"ird.txt')
        self.assertEqual(file_diff.new_path, 'we"ird.txt')
        self.assertEqual(file_diff.status, "modified")

    def test_quoted_octal_path_in_binary_file_header(self) -> None:
        diff = (
            'diff --git "a/caf\\303\\251.bin" "b/caf\\303\\251.bin"\n'
            "index 111..222 100644\n"
            'Binary files "a/caf\\303\\251.bin" and "b/caf\\303\\251.bin" differ\n'
        )
        file_diff = analyze_diff(diff).files[0]
        self.assertEqual(file_diff.old_path, "caf\u00e9.bin")
        self.assertEqual(file_diff.new_path, "caf\u00e9.bin")
        self.assertTrue(file_diff.is_binary)
        self.assertEqual(file_diff.hunks, ())

    def test_binary_modified_file(self) -> None:
        diff = (
            "diff --git a/logo.png b/logo.png\n"
            "index 1111111..2222222 100644\n"
            "Binary files a/logo.png and b/logo.png differ\n"
        )
        file_diff = analyze_diff(diff).files[0]
        self.assertEqual(file_diff.status, "modified")
        self.assertEqual(file_diff.path, "logo.png")
        self.assertTrue(file_diff.is_binary)
        self.assertFalse(file_diff.has_line_details)
        self.assertEqual((file_diff.added_lines, file_diff.removed_lines), (0, 0))

    def test_binary_added_file(self) -> None:
        diff = (
            "diff --git a/img.png b/img.png\n"
            "new file mode 100644\n"
            "index 0000000..1111111\n"
            "Binary files /dev/null and b/img.png differ\n"
        )
        file_diff = analyze_diff(diff).files[0]
        self.assertEqual(file_diff.status, "added")
        self.assertIsNone(file_diff.old_path)
        self.assertEqual(file_diff.new_path, "img.png")
        self.assertTrue(file_diff.is_binary)

    def test_binary_file_with_spaces_in_name(self) -> None:
        diff = (
            "diff --git a/my image.png b/my image.png\n"
            "index 111..222 100644\n"
            "Binary files a/my image.png and b/my image.png differ\n"
        )
        file_diff = analyze_diff(diff).files[0]
        self.assertEqual(file_diff.path, "my image.png")
        self.assertTrue(file_diff.is_binary)

    def test_mode_only_change(self) -> None:
        diff = (
            "diff --git a/run.sh b/run.sh\n"
            "old mode 100644\n"
            "new mode 100755\n"
        )
        file_diff = analyze_diff(diff).files[0]
        self.assertEqual(file_diff.status, "modified")
        self.assertEqual(file_diff.path, "run.sh")
        self.assertEqual(file_diff.hunks, ())
        self.assertFalse(file_diff.is_binary)
        self.assertFalse(file_diff.has_line_details)

    def test_header_only_section_without_hunks(self) -> None:
        file_diff = analyze_diff("diff --git a/big.txt b/big.txt\n").files[0]
        self.assertEqual(file_diff.status, "modified")
        self.assertEqual(file_diff.path, "big.txt")
        self.assertEqual(file_diff.hunks, ())
        self.assertEqual(len(analyze_diff("diff --git a/big.txt b/big.txt\n").files_without_line_details), 1)


class MixedDiffTests(unittest.TestCase):
    COMBINED_DIFF = (
        ADDED_DIFF
        + MODIFIED_DIFF
        + DELETED_DIFF
        + RENAMED_DIFF
        + "diff --git a/logo.png b/logo.png\n"
        + "index 111..222 100644\n"
        + "Binary files a/logo.png and b/logo.png differ\n"
    )

    def test_files_are_grouped_by_status(self) -> None:
        analysis = analyze_diff(self.COMBINED_DIFF)

        self.assertEqual([f.path for f in analysis.files], [
            "new_file.py",
            "app.py",
            "old.py",
            "new_name.py",
            "logo.png",
        ])
        self.assertEqual([f.path for f in analysis.added_files], ["new_file.py"])
        self.assertEqual([f.path for f in analysis.modified_files], ["app.py", "logo.png"])
        self.assertEqual([f.path for f in analysis.deleted_files], ["old.py"])
        self.assertEqual([f.path for f in analysis.renamed_files], ["new_name.py"])

    def test_totals(self) -> None:
        analysis = analyze_diff(self.COMBINED_DIFF)
        # added: 4; modified: 2 added / 1 removed; deleted: 3 removed; renamed: 2 added / 1 removed
        self.assertEqual(analysis.total_added_lines, 8)
        self.assertEqual(analysis.total_removed_lines, 5)
        self.assertEqual(analysis.total_changed_sections, 4)
        self.assertEqual(len(analysis.files_without_line_details), 1)

    def test_empty_input(self) -> None:
        for text in ("", "   \n\n"):
            analysis = analyze_diff(text)
            self.assertIsInstance(analysis, DiffAnalysis)
            self.assertTrue(analysis.is_empty)
            self.assertEqual(analysis.files, ())
            self.assertEqual(analysis.total_added_lines, 0)
            self.assertEqual(analysis.total_removed_lines, 0)


class MalformedInputTests(unittest.TestCase):
    def test_hunk_that_ends_early_keeps_the_lines_it_read(self) -> None:
        diff = (
            "diff --git a/a.txt b/a.txt\n"
            "--- a/a.txt\n"
            "+++ b/a.txt\n"
            "@@ -1,5 +1,5 @@\n"
            " only one line\n"
            "@@ -10,2 +10,2 @@\n"
            "-old\n"
            "+new\n"
        )
        with self.assertLogs("reviewguard.analysis.diff_analyzer", level="WARNING"):
            file_diff = analyze_diff(diff).files[0]

        self.assertEqual(len(file_diff.hunks), 2)
        self.assertEqual(file_diff.hunks[0].lines[0].content, "only one line")
        self.assertEqual(
            [(line.kind, line.old_line, line.new_line) for line in file_diff.hunks[1].lines],
            [(LINE_REMOVED, 10, None), (LINE_ADDED, None, 10)],
        )

    def test_section_without_any_path_is_ignored(self) -> None:
        self.assertTrue(analyze_diff("diff --git \nindex 111..222 100644\n").is_empty)


if __name__ == "__main__":
    unittest.main()
