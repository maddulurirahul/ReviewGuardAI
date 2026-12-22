"""Phase 8 tests for safe pasted-code validation and synthetic diff building.

No LLM, network or code execution is involved in these tests.
"""

from __future__ import annotations

import unittest

from reviewguard.analysis.code_loader import (
    DEFAULT_LANGUAGE,
    LANGUAGE_SPECS,
    MAX_PASTED_CODE_CHARS,
    MAX_PASTED_CODE_LINES,
    PASTED_BASE_SHA,
    PastedCodeError,
    build_added_file_diff,
    build_pasted_code_comparison,
    language_extension,
    language_label,
    load_changes,
    normalize_language,
    normalize_pasted_path,
    pasted_code_target_sha,
    supported_languages,
    validate_pasted_code,
)


class LanguageTests(unittest.TestCase):
    def test_supported_languages_include_common_languages(self) -> None:
        languages = supported_languages()
        for expected in ("text", "python", "javascript", "typescript", "java", "go", "rust", "sql"):
            self.assertIn(expected, languages)
        self.assertEqual(languages[0], DEFAULT_LANGUAGE)

    def test_aliases_resolve_to_canonical_languages(self) -> None:
        self.assertEqual(normalize_language("PY"), "python")
        self.assertEqual(normalize_language("js"), "javascript")
        self.assertEqual(normalize_language("c++"), "cpp")
        self.assertEqual(normalize_language("yml"), "yaml")
        self.assertEqual(normalize_language("pwsh"), "powershell")
        self.assertEqual(normalize_language(None), "text")
        self.assertEqual(normalize_language("   "), "text")

    def test_unsupported_language_is_rejected(self) -> None:
        with self.assertRaises(PastedCodeError) as ctx:
            normalize_language("cobol")
        self.assertIn("Unsupported language", str(ctx.exception))
        self.assertIn("python", str(ctx.exception))

    def test_labels_and_extensions(self) -> None:
        self.assertEqual(language_label("py"), "Python")
        self.assertEqual(language_extension("py"), ".py")
        self.assertEqual(language_label("js"), "JavaScript")
        self.assertEqual(language_extension("typescript"), ".ts")
        for key, (label, extension) in LANGUAGE_SPECS.items():
            self.assertTrue(label)
            self.assertTrue(extension.startswith("."))
            self.assertEqual(normalize_language(key), key)


class PathNormalizationTests(unittest.TestCase):
    def test_default_name_uses_language_extension(self) -> None:
        self.assertEqual(normalize_pasted_path(None, "python"), "pasted_code.py")
        self.assertEqual(normalize_pasted_path("", "javascript"), "pasted_code.js")
        self.assertEqual(normalize_pasted_path("src/app", "python"), "src/app.py")
        self.assertEqual(normalize_pasted_path("app", "python"), "app.py")

    def test_unsafe_characters_are_replaced_and_slashes_normalized(self) -> None:
        self.assertEqual(normalize_pasted_path("dir\\sub\\app.py", "python"), "dir/sub/app.py")
        self.assertEqual(normalize_pasted_path("my file (1).py", "python"), "my_file_1_.py")
        self.assertEqual(normalize_pasted_path("/leading/app.py", "python"), "leading/app.py")
        self.assertEqual(normalize_pasted_path("./app.py", "python"), "app.py")

    def test_parent_traversal_is_rejected(self) -> None:
        for name in ("../secret.py", "src/../../secret.py", "..\\secret.py", ".."):
            with self.subTest(name=name):
                with self.assertRaises(PastedCodeError) as ctx:
                    normalize_pasted_path(name, "python")
                self.assertIn("..", str(ctx.exception))

    def test_overlong_path_is_rejected(self) -> None:
        with self.assertRaises(PastedCodeError) as ctx:
            normalize_pasted_path("a" * 250 + ".py", "python")
        self.assertIn("too long", str(ctx.exception))


class PastedValidationTests(unittest.TestCase):
    def test_empty_and_missing_input_is_rejected(self) -> None:
        with self.assertRaises(PastedCodeError) as ctx:
            validate_pasted_code(None)
        self.assertIn("paste some code", str(ctx.exception).lower())
        for value in ("", "   ", "\n\n\t \n"):
            with self.subTest(value=value):
                with self.assertRaises(PastedCodeError) as ctx:
                    validate_pasted_code(value)
                self.assertIn("empty", str(ctx.exception).lower())

    def test_null_bytes_are_rejected(self) -> None:
        with self.assertRaises(PastedCodeError) as ctx:
            validate_pasted_code("print(1)\x00")
        self.assertIn("null bytes", str(ctx.exception))

    def test_oversized_character_input_is_rejected_before_analysis(self) -> None:
        too_big = "a" * (MAX_PASTED_CODE_CHARS + 1)
        with self.assertRaises(PastedCodeError) as ctx:
            validate_pasted_code(too_big)
        message = str(ctx.exception)
        self.assertIn("too large", message)
        self.assertIn("characters", message)

    def test_oversized_line_count_is_rejected(self) -> None:
        too_many_lines = "\n".join("x" for _ in range(MAX_PASTED_CODE_LINES + 1))
        self.assertLess(len(too_many_lines), MAX_PASTED_CODE_CHARS)
        with self.assertRaises(PastedCodeError) as ctx:
            validate_pasted_code(too_many_lines)
        message = str(ctx.exception)
        self.assertIn("too large", message)
        self.assertIn("lines", message)

    def test_exact_limits_are_accepted(self) -> None:
        code = "\n".join("x" for _ in range(MAX_PASTED_CODE_LINES))
        change = validate_pasted_code(code, language="python")
        self.assertEqual(change.line_count, MAX_PASTED_CODE_LINES)

    def test_newlines_are_normalized_and_lines_counted_exactly(self) -> None:
        change = validate_pasted_code("a\r\nb\rc\n", language="python", file_name="app")
        self.assertEqual(change.content, "a\nb\nc\n")
        self.assertEqual(change.lines, ["a", "b", "c"])
        self.assertEqual(change.line_count, 3)
        self.assertEqual(change.file_path, "app.py")
        self.assertEqual(change.language, "python")

    def test_trailing_blank_line_is_preserved(self) -> None:
        change = validate_pasted_code("a\nb\n\n", language="text")
        self.assertEqual(change.lines, ["a", "b", ""])

    def test_unsupported_language_raises_pasted_code_error(self) -> None:
        with self.assertRaises(PastedCodeError):
            validate_pasted_code("print(1)", language="brainfuck")

    def test_load_changes_returns_single_validated_change(self) -> None:
        changes = load_changes("print(1)\n", language="python", file_name="demo")
        self.assertEqual(len(changes), 1)
        self.assertEqual(changes[0].file_path, "demo.py")
        self.assertEqual(changes[0].content, "print(1)\n")


class SyntheticComparisonTests(unittest.TestCase):
    CODE = "import os\n\ndef run(cmd):\n    return os.system(cmd)\n"

    def test_added_file_diff_has_expected_headers_and_line_numbers(self) -> None:
        diff = build_added_file_diff("src/app.py", "one\ntwo\n")
        self.assertIn("diff --git a/src/app.py b/src/app.py", diff)
        self.assertIn("new file mode 100644", diff)
        self.assertIn("--- /dev/null", diff)
        self.assertIn("+++ b/src/app.py", diff)
        self.assertIn("@@ -0,0 +1,2 @@", diff)
        self.assertTrue(diff.endswith("+one\n+two\n"))

    def test_comparison_analyzes_every_pasted_line_as_added(self) -> None:
        change, comparison = build_pasted_code_comparison(
            self.CODE, language="python", file_name="src/app"
        )
        self.assertEqual(change.file_path, "src/app.py")
        self.assertEqual(len(comparison.analysis.files), 1)
        file_diff = comparison.analysis.files[0]
        self.assertEqual(file_diff.path, "src/app.py")
        self.assertEqual(file_diff.status, "added")
        self.assertEqual(len(file_diff.hunks), 1)
        lines = file_diff.hunks[0].lines
        self.assertEqual([line.new_line for line in lines], [1, 2, 3, 4])
        self.assertEqual([line.kind for line in lines], ["added"] * 4)
        self.assertTrue(all(line.old_line is None for line in lines))
        self.assertEqual([line.content for line in lines], self.CODE.splitlines())
        self.assertEqual(list(comparison.analysis.files_without_line_details), [])
        self.assertEqual(comparison.analysis.total_added_lines, 4)
        self.assertEqual(comparison.analysis.total_removed_lines, 0)

    def test_comparison_metadata_never_embeds_raw_source(self) -> None:
        change, comparison = build_pasted_code_comparison(
            self.CODE, language="python", file_name="app.py"
        )
        self.assertEqual(comparison.base.sha, PASTED_BASE_SHA)
        self.assertEqual(comparison.base.sha, "0" * 40)
        expected_sha = pasted_code_target_sha(change.file_path, change.content, change.language)
        self.assertEqual(comparison.target.sha, expected_sha)
        self.assertEqual(len(expected_sha), 64)
        int(expected_sha, 16)  # hex digest
        self.assertEqual(comparison.base.title, "Pasted code baseline")
        self.assertEqual(comparison.target.title, "Pasted code review: app.py")
        for value in (
            comparison.base.sha,
            comparison.base.title,
            comparison.base.message,
            comparison.base.author,
            comparison.target.sha,
            comparison.target.title,
            comparison.target.message,
            comparison.target.author,
        ):
            self.assertNotIn("os.system", value)
            self.assertNotIn("import os", value)

    def test_target_sha_is_deterministic_and_content_sensitive(self) -> None:
        first = build_pasted_code_comparison(self.CODE, language="python", file_name="app.py")
        second = build_pasted_code_comparison(self.CODE, language="python", file_name="app.py")
        changed = build_pasted_code_comparison(
            "print('other')\n", language="python", file_name="app.py"
        )
        self.assertEqual(first[1].target.sha, second[1].target.sha)
        self.assertNotEqual(first[1].target.sha, changed[1].target.sha)
        self.assertNotEqual(first[1].target.sha, first[1].base.sha)

    def test_empty_input_fails_before_comparison_is_built(self) -> None:
        with self.assertRaises(PastedCodeError):
            build_pasted_code_comparison("   ", language="python")

    def test_traversal_filename_is_rejected(self) -> None:
        with self.assertRaises(PastedCodeError):
            build_pasted_code_comparison("print(1)", language="python", file_name="../escape.py")


if __name__ == "__main__":
    unittest.main()
