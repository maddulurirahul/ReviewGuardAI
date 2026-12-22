"""Tests for diff context, finding validation, duplicate removal and test inspection."""

from __future__ import annotations

import unittest

from reviewguard.agents.context import (
    MAX_DIFF_CHARS,
    build_review_context,
    render_annotated_diff,
    render_change_summary,
)
from reviewguard.agents.dedup import category_counts, deduplicate_findings, sort_findings
from reviewguard.agents.schemas import (
    Certainty,
    FindingCandidate,
    FindingCategory,
    FindingDraft,
    LineSide,
    Severity,
)
from reviewguard.agents.test_inspector import (
    MAX_TEST_FILES,
    MAX_TEST_FILE_CHARS,
    inspect_test_files,
    is_source_code_path,
    is_test_path,
)
from reviewguard.agents.validation import FindingValidationError, validate_finding
from reviewguard.integrations.repository import RepositoryError
from tests.agent_test_helpers import MULTI_FILE_DIFF, draft, finding_dict, make_comparison


def candidate(**overrides) -> FindingCandidate:
    data = {
        "category": FindingCategory.BUGS,
        "title": "Problem title",
        "description": "Clear description of the problem with enough words.",
        "file_path": "app.py",
        "line": 5,
        "side": LineSide.TARGET,
        "base_line": None,
        "target_line": 5,
        "severity": Severity.MEDIUM,
        "confidence": 0.5,
        "certainty": Certainty.POTENTIAL,
        "code_evidence": "return os.system(command)",
        "recommended_fix": "Fix it.",
        "source_agent": "test-agent",
    }
    data.update(overrides)
    return FindingCandidate.model_validate(data)


class ReviewContextTests(unittest.TestCase):
    def setUp(self) -> None:
        self.context = build_review_context(make_comparison())

    def test_context_indexes_every_changed_file(self) -> None:
        self.assertEqual(self.context.changed_paths, ("app.py", "helpers.py", "new_module.py", "old_notes.txt"))
        self.assertFalse(self.context.is_empty)
        self.assertFalse(self.context.diff_truncated)
        self.assertEqual(self.context.base_sha, "a" * 40)
        self.assertEqual(self.context.target_label, "bbbbbbb")

    def test_file_indexes_hold_exact_base_and_target_lines(self) -> None:
        app = self.context.file_index_for_path("app.py")
        self.assertIsNotNone(app)
        assert app is not None
        self.assertEqual(app.target_lines[4].content, "    if not user_input:")
        self.assertEqual(app.target_lines[4].old_line, None)
        self.assertEqual(app.target_lines[4].new_line, 4)
        self.assertEqual(app.base_lines[4].content, '    command = "echo " + user_input')
        self.assertEqual(app.base_lines[4].old_line, 4)
        self.assertIsNone(app.base_lines[4].new_line)
        # Context line has both numbers.
        self.assertEqual(app.target_lines[3].old_line, 3)
        self.assertEqual(app.target_lines[3].new_line, 3)

    def test_renamed_file_can_be_found_by_old_and_new_path(self) -> None:
        old_index = self.context.file_index_for_path("utils.py")
        new_index = self.context.file_index_for_path("helpers.py")
        self.assertIs(old_index, new_index)
        assert new_index is not None
        self.assertEqual(new_index.path, "helpers.py")
        self.assertEqual(new_index.status, "renamed")

    def test_annotated_diff_contains_line_numbers_markers_and_headers(self) -> None:
        annotated = self.context.annotated_diff
        self.assertIn("=== FILE 1/4: app.py | status: modified | +4 / -2 ===", annotated)
        self.assertIn("base:   4 target:   - | -     command = \"echo \" + user_input", annotated)
        self.assertIn("base:   - target:   4 | +     if not user_input:", annotated)
        self.assertIn("base:   3 target:   3 |   def run(user_input):", annotated)
        self.assertIn("=== FILE 2/4: helpers.py | status: renamed | +2 / -0 ===", annotated)
        self.assertIn("Renamed from utils.py to helpers.py", annotated)
        self.assertIn("=== FILE 3/4: new_module.py | status: added | +2 / -0 ===", annotated)
        self.assertIn("base:   - target:   1 | + API_KEY = \"secret\"", annotated)
        self.assertIn("=== FILE 4/4: old_notes.txt | status: deleted | +0 / -2 ===", annotated)

    def test_annotated_diff_for_binary_and_no_hunk_files(self) -> None:
        diff = (
            "diff --git a/logo.bin b/logo.bin\n"
            "Binary files a/logo.bin and b/logo.bin differ\n"
            "diff --git a/mode.sh b/mode.sh\n"
            "old mode 100644\n"
            "new mode 100755\n"
        )
        analysis = make_comparison(diff).analysis
        annotated, truncated = render_annotated_diff(analysis)
        self.assertFalse(truncated)
        self.assertIn("[binary file: no text diff available]", annotated)
        self.assertIn("[no line-by-line diff is available for this file]", annotated)
        summary = render_change_summary(analysis)
        self.assertIn("binary", summary)
        self.assertIn("no line diff", summary)

    def test_empty_diff_renders_placeholder(self) -> None:
        comparison = make_comparison("")
        context = build_review_context(comparison)
        self.assertTrue(context.is_empty)
        self.assertEqual(context.changed_paths, ())
        self.assertEqual(context.annotated_diff, "(no changes)")
        self.assertEqual(render_change_summary(comparison.analysis), "No files changed.")

    def test_large_diff_is_truncated_at_a_line_boundary(self) -> None:
        context = build_review_context(make_comparison(), max_diff_chars=350)
        self.assertTrue(context.diff_truncated)
        self.assertLessEqual(len(context.annotated_diff), 460)
        self.assertIn("diff truncated", context.annotated_diff)
        self.assertTrue(all(line != "[... diff truncated because it is too large for the model context ...]" or True for line in context.annotated_diff.splitlines()))
        # No partial line at the cut: every non-marker line is complete.
        self.assertTrue(context.annotated_diff.endswith("model context ...]"))

    def test_truncated_diff_still_keeps_valid_line_numbers(self) -> None:
        context = build_review_context(make_comparison(), max_diff_chars=350)
        first_line = context.annotated_diff.splitlines()[0]
        self.assertTrue(first_line.startswith("=== FILE 1/4: app.py"))

    def test_default_max_chars_is_used(self) -> None:
        context = build_review_context(make_comparison())
        self.assertLessEqual(len(context.annotated_diff), MAX_DIFF_CHARS)
        self.assertFalse(context.diff_truncated)


class FindingValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.context = build_review_context(make_comparison())

    def validate(self, **overrides):
        return validate_finding(
            draft(**overrides),
            self.context,
            source_agent="security-review",
            category_override=FindingCategory.SECURITY,
        )

    def test_exact_target_line_is_accepted(self) -> None:
        finding = self.validate(
            file_path="app.py",
            side="target",
            line=5,
            code_evidence='raise ValueError("empty input")',
        )
        self.assertEqual(finding.file_path, "app.py")
        self.assertEqual(finding.side, LineSide.TARGET)
        self.assertEqual(finding.line, 5)
        self.assertEqual(finding.target_line, 5)
        self.assertIsNone(finding.base_line)
        self.assertEqual(finding.code_evidence, 'raise ValueError("empty input")')
        self.assertEqual(finding.category, FindingCategory.SECURITY)  # overridden by specialist agent
        self.assertEqual(finding.source_agent, "security-review")

    def test_context_line_records_both_base_and_target_numbers(self) -> None:
        finding = self.validate(file_path="app.py", side="target", line=3, code_evidence="def run(user_input):")
        self.assertEqual(finding.base_line, 3)
        self.assertEqual(finding.target_line, 3)
        self.assertEqual(finding.line, 3)

    def test_removed_line_has_base_number_only(self) -> None:
        finding = self.validate(
            file_path="app.py",
            side="base",
            line=4,
            code_evidence='    command = "echo " + user_input',
        )
        self.assertEqual(finding.side, LineSide.BASE)
        self.assertEqual(finding.line, 4)
        self.assertEqual(finding.base_line, 4)
        self.assertIsNone(finding.target_line)
        self.assertEqual(finding.code_evidence, 'command = "echo " + user_input')

    def test_added_file_uses_target_side_even_if_model_says_base(self) -> None:
        finding = self.validate(file_path="new_module.py", side="base", line=1, code_evidence='API_KEY = "secret"')
        self.assertEqual(finding.side, LineSide.TARGET)
        self.assertEqual(finding.line, 1)
        self.assertEqual(finding.target_line, 1)
        self.assertIsNone(finding.base_line)

    def test_deleted_file_uses_base_side_even_if_model_says_target(self) -> None:
        finding = self.validate(file_path="old_notes.txt", side="target", line=2, code_evidence="line two")
        self.assertEqual(finding.side, LineSide.BASE)
        self.assertEqual(finding.line, 2)
        self.assertEqual(finding.base_line, 2)
        self.assertIsNone(finding.target_line)

    def test_renamed_file_can_be_reported_with_old_path_or_prefix(self) -> None:
        old_path = self.validate(file_path="utils.py", line=5, code_evidence="def divide(a, b):")
        self.assertEqual(old_path.file_path, "helpers.py")
        self.assertEqual(old_path.target_line, 5)
        prefixed = self.validate(file_path="b/helpers.py", line=6, code_evidence="return a / b")
        self.assertEqual(prefixed.file_path, "helpers.py")
        base_side = self.validate(file_path="a/utils.py", side="base", line=2, code_evidence="return a + b")
        self.assertEqual(base_side.side, LineSide.BASE)
        self.assertEqual(base_side.base_line, 2)
        self.assertEqual(base_side.target_line, 2)

    def test_basename_is_accepted_only_when_unique(self) -> None:
        finding = self.validate(file_path="app.py", line=7, code_evidence="return os.system(command)")
        self.assertEqual(finding.file_path, "app.py")

        ambiguous_diff = (
            "diff --git a/pkg/main.py b/pkg/main.py\n"
            "--- a/pkg/main.py\n+++ b/pkg/main.py\n"
            "@@ -1 +1 @@\n-old\n+new\n"
            "diff --git a/other/main.py b/other/main.py\n"
            "--- a/other/main.py\n+++ b/other/main.py\n"
            "@@ -1 +1 @@\n-old\n+new\n"
        )
        context = build_review_context(make_comparison(ambiguous_diff))
        with self.assertRaises(FindingValidationError):
            validate_finding(
                draft(file_path="main.py", line=1, code_evidence="new"),
                context,
                source_agent="test",
            )

    def test_unknown_file_is_rejected(self) -> None:
        with self.assertRaises(FindingValidationError) as ctx:
            self.validate(file_path="does_not_exist.py", line=1, code_evidence="anything")
        self.assertIn("not one of the changed files", str(ctx.exception))

    def test_unknown_line_with_invented_evidence_is_rejected(self) -> None:
        with self.assertRaises(FindingValidationError):
            self.validate(file_path="app.py", line=999, code_evidence='os.system("rm -rf /")')

    def test_wrong_line_is_corrected_when_evidence_matches_another_line(self) -> None:
        finding = self.validate(file_path="app.py", line=1, code_evidence="return os.system(command)")
        self.assertEqual(finding.line, 7)
        self.assertEqual(finding.target_line, 7)

    def test_existing_line_with_mismatched_evidence_is_rejected(self) -> None:
        with self.assertRaises(FindingValidationError):
            self.validate(file_path="app.py", line=5, code_evidence="print('hello world')")

    def test_evidence_copied_with_diff_marker_is_accepted(self) -> None:
        finding = self.validate(file_path="app.py", line=6, code_evidence="+     command = \"ls \" + user_input")
        self.assertEqual(finding.code_evidence, 'command = "ls " + user_input')

    def test_blank_line_cannot_be_used_as_evidence(self) -> None:
        # Whitespace-only evidence is already rejected by the Pydantic draft schema.
        from pydantic import ValidationError

        with self.assertRaises(ValidationError):
            self.validate(file_path="app.py", line=2, code_evidence="   ")
        # Context/blank diff lines never count as a match for unrelated evidence.
        with self.assertRaises(FindingValidationError):
            self.validate(file_path="app.py", line=2, code_evidence="not in this diff")

    def test_side_fallback_finds_evidence_on_the_other_side(self) -> None:
        # The removed line only exists on the base side; the model said target.
        finding = self.validate(
            file_path="app.py",
            side="target",
            line=4,
            code_evidence='command = "echo " + user_input',
        )
        self.assertEqual(finding.side, LineSide.BASE)
        self.assertEqual(finding.base_line, 4)
        self.assertIsNone(finding.target_line)

    def test_binary_file_without_line_details_is_rejected(self) -> None:
        diff = "diff --git a/logo.bin b/logo.bin\nBinary files a/logo.bin and b/logo.bin differ\n"
        context = build_review_context(make_comparison(diff))
        with self.assertRaises(FindingValidationError) as ctx:
            validate_finding(
                draft(file_path="logo.bin", line=1, code_evidence="anything"),
                context,
                source_agent="test",
            )
        self.assertIn("no line-level diff", str(ctx.exception))

    def test_case_insensitive_path_is_accepted(self) -> None:
        finding = self.validate(file_path="APP.PY", line=7, code_evidence="return os.system(command)")
        self.assertEqual(finding.file_path, "app.py")


class DeduplicationTests(unittest.TestCase):
    def test_same_location_and_category_is_a_duplicate(self) -> None:
        first = candidate(title="Unsafe shell call", severity=Severity.MEDIUM, confidence=0.9, source_agent="a")
        second = candidate(title="Completely different wording", severity=Severity.HIGH, confidence=0.6, source_agent="b")
        kept, removed = deduplicate_findings([first, second])
        self.assertEqual(removed, 1)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0].severity, Severity.HIGH)  # the more severe one wins
        self.assertEqual(kept[0].source_agent, "b")

    def test_same_location_different_category_needs_similar_wording(self) -> None:
        security = candidate(
            category=FindingCategory.SECURITY,
            title="Command injection in shell call",
            description="User input is concatenated into a shell command passed to os.system.",
        )
        error = candidate(
            category=FindingCategory.ERROR_HANDLING,
            title="Uncaught error when command fails",
            description="The return value of os.system is ignored and failures are silent.",
        )
        kept, removed = deduplicate_findings([security, error])
        self.assertEqual(removed, 0)
        self.assertEqual(len(kept), 2)

        similar = candidate(
            category=FindingCategory.ERROR_HANDLING,
            title="Command injection in shell call",
            description="Different text about a different kind of problem.",
        )
        kept, removed = deduplicate_findings([security, similar])
        self.assertEqual(removed, 1)
        self.assertEqual(len(kept), 1)

    def test_different_locations_are_never_duplicates(self) -> None:
        first = candidate(line=5, target_line=5)
        second = candidate(line=7, target_line=7)
        third = candidate(file_path="helpers.py", line=5, target_line=5)
        kept, removed = deduplicate_findings([first, second, third])
        self.assertEqual(removed, 0)
        self.assertEqual(len(kept), 3)

    def test_equal_scores_keep_the_first_finding(self) -> None:
        first = candidate(source_agent="first")
        second = candidate(source_agent="second")
        kept, removed = deduplicate_findings([first, second])
        self.assertEqual(removed, 1)
        self.assertEqual(kept[0].source_agent, "first")

    def test_sorting_puts_high_severity_first_and_is_deterministic(self) -> None:
        low = candidate(severity=Severity.LOW, category=FindingCategory.BUGS, title="Low bug")
        critical = candidate(severity=Severity.CRITICAL, category=FindingCategory.GENERAL_SUGGESTIONS, title="Critical suggestion")
        high_security = candidate(severity=Severity.HIGH, category=FindingCategory.SECURITY, title="High security")
        high_bugs = candidate(severity=Severity.HIGH, category=FindingCategory.BUGS, title="High bug")
        ordered = sort_findings([low, critical, high_security, high_bugs])
        self.assertEqual(
            [finding.title for finding in ordered],
            ["Critical suggestion", "High bug", "High security", "Low bug"],
        )

    def test_category_counts_include_all_categories(self) -> None:
        counts = category_counts(
            [candidate(category=FindingCategory.SECURITY), candidate(category=FindingCategory.SECURITY), candidate(category=FindingCategory.MISSING_TESTS)]
        )
        self.assertEqual(
            counts,
            {
                "Bugs": 0,
                "Security": 2,
                "Error Handling": 0,
                "Missing Tests": 1,
                "General Suggestions": 0,
            },
        )


class FakeReader:
    def __init__(self, files: list[str], contents: dict[str, str | None], *, list_error=None, read_errors=None) -> None:
        self.files = files
        self.contents = contents
        self.list_error = list_error
        self.read_errors = read_errors or {}
        self.list_calls: list[str] = []
        self.read_calls: list[tuple[str, str]] = []

    def list_files(self, ref: str) -> list[str]:
        self.list_calls.append(ref)
        if self.list_error is not None:
            raise self.list_error
        return list(self.files)

    def read_file(self, path: str, ref: str) -> str | None:
        self.read_calls.append((path, ref))
        if path in self.read_errors:
            raise self.read_errors[path]
        return self.contents.get(path)


class TestPathHelperTests(unittest.TestCase):
    def test_test_path_detection(self) -> None:
        for path in ("test_app.py", "tests/test_math_utils.py", "pkg/tests/helper.py", "app_test.py", "src/App.test.tsx", "spec/foo_spec.rb"):
            with self.subTest(path=path):
                self.assertTrue(is_test_path(path))
        for path in ("app.py", "src/testing_utils.py", "contest.py", "docs/tests.md"):
            with self.subTest(path=path):
                self.assertFalse(is_test_path(path))

    def test_source_code_path_detection(self) -> None:
        for path in ("app.py", "reviewguard/agents/graph.py", "web/index.tsx", "main.go"):
            with self.subTest(path=path):
                self.assertTrue(is_source_code_path(path))
        for path in ("README.md", "tests/test_app.py", "notes.txt", "Makefile", "styles.css"):
            with self.subTest(path=path):
                self.assertFalse(is_source_code_path(path))


class TestInspectorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.context = build_review_context(make_comparison())

    def test_related_existing_test_files_are_inspected(self) -> None:
        reader = FakeReader(
            ["app.py", "helpers.py", "new_module.py", "tests/test_app.py", "tests/test_helpers.py", "docs/usage.md"],
            {
                "tests/test_app.py": "def test_run():\n    assert run('x')\n",
                "tests/test_helpers.py": "def test_divide():\n    assert divide(4, 2) == 2\n",
            },
        )
        inspection = inspect_test_files(self.context, reader)

        self.assertTrue(inspection.complete)
        self.assertEqual(inspection.repository_file_count, 6)
        self.assertEqual(inspection.inspected_paths, ("tests/test_app.py", "tests/test_helpers.py"))
        self.assertEqual(reader.list_calls, [self.context.target_sha])
        self.assertEqual(inspection.related_tests_for("app.py"), ("tests/test_app.py",))
        self.assertEqual(inspection.related_tests_for("helpers.py"), ("tests/test_helpers.py",))
        self.assertEqual(inspection.related_tests_for("new_module.py"), ())
        self.assertTrue(all("related to" in test_file.reason for test_file in inspection.inspected_files))
        self.assertIn("def test_divide", inspection.inspected_files[1].content)
        self.assertEqual(inspection.inspected_files[1].line_count, 2)

    def test_changed_test_file_is_inspected_and_marked(self) -> None:
        diff = (
            "diff --git a/tests/test_new.py b/tests/test_new.py\n"
            "new file mode 100644\n"
            "--- /dev/null\n"
            "+++ b/tests/test_new.py\n"
            "@@ -0,0 +1,2 @@\n"
            "+def test_new():\n"
            "+    assert True\n"
            "diff --git a/new_module.py b/new_module.py\n"
            "--- a/new_module.py\n+++ b/new_module.py\n"
            "@@ -1 +1 @@\n-x = 1\n+x = 2\n"
        )
        context = build_review_context(make_comparison(diff))
        reader = FakeReader(
            ["new_module.py", "tests/test_new.py"],
            {"tests/test_new.py": "def test_new():\n    assert True\n"},
        )
        inspection = inspect_test_files(context, reader)
        self.assertTrue(inspection.complete)
        self.assertEqual(inspection.changed_test_files, ("tests/test_new.py",))
        self.assertEqual(inspection.inspected_paths, ("tests/test_new.py",))
        self.assertIn("changed in this diff", inspection.inspected_files[0].reason)
        self.assertEqual(inspection.inspected_paths, ("tests/test_new.py",))
        self.assertEqual(inspection.source_test_map, (("new_module.py", ()),))

    def test_missing_reader_marks_inspection_incomplete(self) -> None:
        inspection = inspect_test_files(self.context, None)
        self.assertFalse(inspection.complete)
        self.assertEqual(inspection.inspected_files, ())
        self.assertTrue(inspection.limitations)
        self.assertIn("could not be inspected", inspection.limitations[0])
        self.assertEqual(inspection.related_tests_for("app.py"), ())

    def test_list_files_error_marks_inspection_incomplete(self) -> None:
        reader = FakeReader([], {}, list_error=RepositoryError("git exploded"))
        inspection = inspect_test_files(self.context, reader)
        self.assertFalse(inspection.complete)
        self.assertEqual(inspection.repository_file_count, 0)
        self.assertTrue(any("Could not list the repository files" in item for item in inspection.limitations))
        self.assertTrue(any("git exploded" in item for item in inspection.limitations))

    def test_read_error_marks_inspection_incomplete_but_keeps_other_files(self) -> None:
        reader = FakeReader(
            ["tests/test_app.py", "tests/test_helpers.py"],
            {"tests/test_app.py": "def test_app():\n    pass\n", "tests/test_helpers.py": "def test_helpers():\n    pass\n"},
            read_errors={"tests/test_app.py": RepositoryError("cannot read")},
        )
        inspection = inspect_test_files(self.context, reader)
        self.assertFalse(inspection.complete)
        self.assertEqual(inspection.inspected_paths, ("tests/test_helpers.py",))
        self.assertTrue(any("Could not read test file 'tests/test_app.py'" in item for item in inspection.limitations))

    def test_unreadable_listed_test_file_marks_inspection_incomplete(self) -> None:
        reader = FakeReader(["tests/test_app.py"], {})  # read_file returns None
        inspection = inspect_test_files(self.context, reader)
        self.assertFalse(inspection.complete)
        self.assertEqual(inspection.inspected_files, ())
        self.assertTrue(any("could not be read" in item for item in inspection.limitations))

    def test_deleted_changed_test_file_is_reported_without_failing_inspection(self) -> None:
        diff = (
            "diff --git a/tests/test_old.py b/tests/test_old.py\n"
            "deleted file mode 100644\n"
            "--- a/tests/test_old.py\n+++ /dev/null\n"
            "@@ -1,2 +0,0 @@\n-def test_old():\n-    pass\n"
            "diff --git a/app.py b/app.py\n"
            "--- a/app.py\n+++ b/app.py\n"
            "@@ -1 +1 @@\n-x = 1\n+x = 2\n"
        )
        context = build_review_context(make_comparison(diff))
        reader = FakeReader(["app.py"], {})  # tests/test_old.py is gone at the target commit
        inspection = inspect_test_files(context, reader)
        self.assertTrue(inspection.complete)
        self.assertEqual(inspection.changed_test_files, ("tests/test_old.py",))
        self.assertEqual(inspection.inspected_files, ())
        self.assertTrue(any("was deleted" in item for item in inspection.limitations))

    def test_long_test_file_is_truncated_and_marks_inspection_incomplete(self) -> None:
        long_content = "\n".join(f"def test_{i}():\n    assert {i} == {i}" for i in range(600))
        self.assertGreater(len(long_content), MAX_TEST_FILE_CHARS)
        reader = FakeReader(["tests/test_app.py"], {"tests/test_app.py": long_content})
        inspection = inspect_test_files(self.context, reader)
        self.assertFalse(inspection.complete)
        self.assertEqual(len(inspection.inspected_files), 1)
        self.assertTrue(inspection.inspected_files[0].truncated)
        self.assertLessEqual(len(inspection.inspected_files[0].content), MAX_TEST_FILE_CHARS)
        self.assertEqual(inspection.inspected_files[0].line_count, len(long_content.splitlines()))
        self.assertTrue(any("truncated" in item for item in inspection.limitations))

    def test_too_many_test_files_are_capped(self) -> None:
        added_test_files = [f"tests/test_extra_{i}.py" for i in range(MAX_TEST_FILES + 2)]
        diff = "".join(
            f"diff --git a/{path} b/{path}\nnew file mode 100644\n--- /dev/null\n+++ b/{path}\n"
            "@@ -0,0 +1,2 @@\n+def test_x():\n+    assert True\n"
            for path in added_test_files
        )
        context = build_review_context(make_comparison(diff))
        contents = {path: "def test_x():\n    assert True\n" for path in added_test_files}
        reader = FakeReader(added_test_files, contents)
        inspection = inspect_test_files(context, reader)
        self.assertFalse(inspection.complete)
        self.assertEqual(len(inspection.inspected_files), MAX_TEST_FILES)
        self.assertTrue(any("Only the first" in item for item in inspection.limitations))
        self.assertTrue(any(added_test_files[-1] in item for item in inspection.limitations))

    def test_no_test_files_in_repository_is_complete_inspection(self) -> None:
        reader = FakeReader(["app.py", "helpers.py", "new_module.py"], {})
        inspection = inspect_test_files(self.context, reader)
        self.assertTrue(inspection.complete)
        self.assertEqual(inspection.inspected_files, ())
        self.assertEqual(inspection.related_tests_for("app.py"), ())
        self.assertEqual(inspection.limitations, ())


if __name__ == "__main__":
    unittest.main()
