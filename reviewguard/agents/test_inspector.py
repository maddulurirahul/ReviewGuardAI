"""Inspect existing test files before the Test Coverage Agent runs.

The Test Coverage Agent must not claim that tests are missing without looking
at the relevant test files. This module lists the repository files at the
target commit, finds test files that are changed or related to changed source
files, reads their content (read-only) and stores a short report in the
``ReviewContext``. The report is shown to the model and also used to limit
"missing test" claims when inspection was incomplete.
"""

from __future__ import annotations

import logging
from typing import Any, Protocol

from reviewguard.agents.context import ReviewContext, TestFileContext, TestInspection
from reviewguard.analysis.diff_analyzer import STATUS_DELETED

logger = logging.getLogger(__name__)

MAX_TEST_FILES = 8
MAX_TEST_FILE_CHARS = 6000

CODE_EXTENSIONS = frozenset(
    {
        ".py", ".js", ".jsx", ".ts", ".tsx", ".java", ".kt", ".kts", ".go", ".rb", ".rs",
        ".c", ".h", ".cc", ".cpp", ".hpp", ".cs", ".php", ".swift", ".scala", ".sh",
        ".bash", ".sql", ".vue", ".svelte",
    }
)
_TEST_DIR_NAMES = frozenset({"tests", "test", "__tests__", "spec", "specs"})


class RepositoryFileReader(Protocol):
    """Read-only file access needed by the test inspector."""

    def list_files(self, ref: str) -> list[str]: ...

    def read_file(self, path: str, ref: str) -> str | None: ...


def is_test_path(path: str) -> bool:
    """Return True when ``path`` looks like a test file."""
    normalised = (path or "").replace("\\", "/").lower()
    parts = [part for part in normalised.split("/") if part]
    if not parts:
        return False
    name = parts[-1]
    if any(part in _TEST_DIR_NAMES for part in parts[:-1]):
        return True
    if name.startswith("test_") or name.endswith(("_test.py", "_test.js", "_test.ts", "_test.go", "_test.rb")):
        return True
    if ".test." in name or ".spec." in name:
        return True
    return False


def is_source_code_path(path: str) -> bool:
    """Return True for changed code files (not tests, not docs/config)."""
    if not path or is_test_path(path):
        return False
    name = path.replace("\\", "/").rsplit("/", 1)[-1].lower()
    dot = name.rfind(".")
    if dot == -1:
        return False
    return name[dot:] in CODE_EXTENSIONS


def _file_stem(path: str) -> str:
    """``tests/test_math_utils.py`` -> ``math_utils``; ``foo.test.ts`` -> ``foo``."""
    name = (path or "").replace("\\", "/").rsplit("/", 1)[-1].lower()
    for marker in (".test.", ".spec."):
        if marker in name:
            name = name.split(marker, 1)[0]
            break
    else:
        if "." in name:
            name = name.rsplit(".", 1)[0]
    if name.startswith("test_"):
        name = name[len("test_"):]
    elif name.endswith("_test"):
        name = name[: -len("_test")]
    return name


def _looks_related(test_path: str, source_path: str) -> bool:
    """True when the test file name clearly belongs to the source file name."""
    source_stem = _file_stem(source_path)
    test_stem = _file_stem(test_path)
    if not source_stem or not test_stem:
        return False
    if source_stem == "__init__":
        return False
    return test_stem == source_stem


def _truncate_content(content: str, limit: int) -> tuple[str, bool]:
    if len(content) <= limit:
        return content, False
    cut = content.rfind("\n", 0, limit)
    if cut < limit // 2:
        cut = limit
    return content[:cut].rstrip("\n"), True


def _has_file_reader(source: Any) -> bool:
    return callable(getattr(source, "list_files", None)) and callable(getattr(source, "read_file", None))


def inspect_test_files(context: ReviewContext, source: Any | None) -> TestInspection:
    """Read relevant test files at the target commit (never executes code)."""
    analysis = context.analysis
    changed_test_paths = sorted(
        {file_diff.path for file_diff in analysis.files if file_diff.path and is_test_path(file_diff.path)}
    )
    changed_test_set = set(changed_test_paths)

    if source is None or not _has_file_reader(source):
        logger.info("Test file inspection skipped: repository source offers no list_files/read_file.")
        return TestInspection(
            complete=False,
            changed_test_files=tuple(changed_test_paths),
            source_test_map=tuple(
                (file_diff.path, ())
                for file_diff in analysis.files
                if is_source_code_path(file_diff.path) and file_diff.status != STATUS_DELETED
            ),
            limitations=(
                "No repository file reader was available, so existing test files could not be inspected. "
                "Missing-test claims are limited to potential suggestions based on the diff only.",
            ),
        )

    limitations: list[str] = []
    complete = True
    repository_files: list[str] = []

    try:
        raw_files = source.list_files(context.target_sha)
        repository_files = sorted({str(path).replace("\\", "/") for path in raw_files if isinstance(path, str) and path})
    except Exception as exc:  # network/GitHub/Git errors: report, never crash the review
        logger.warning("Could not list repository files for test inspection: %s", exc)
        complete = False
        limitations.append(
            f"Could not list the repository files at the target commit ({exc}). "
            "Only test files changed in this diff could be inspected."
        )

    repository_test_files = [path for path in repository_files if is_test_path(path)]

    # Map every changed source file to existing test files that look related.
    source_test_map: list[tuple[str, tuple[str, ...]]] = []
    for file_diff in analysis.files:
        if file_diff.status == STATUS_DELETED or not is_source_code_path(file_diff.path):
            continue
        related = tuple(
            sorted(test_path for test_path in repository_test_files if _looks_related(test_path, file_diff.path))
        )
        source_test_map.append((file_diff.path, related))

    # Test files to open: changed tests first, then related existing tests.
    to_inspect: list[str] = []
    for test_path in changed_test_paths:
        if test_path not in to_inspect:
            to_inspect.append(test_path)
    for _, related in source_test_map:
        for test_path in related:
            if test_path not in to_inspect:
                to_inspect.append(test_path)

    if len(to_inspect) > MAX_TEST_FILES:
        complete = False
        skipped = to_inspect[MAX_TEST_FILES:]
        limitations.append(
            f"Only the first {MAX_TEST_FILES} relevant test files were inspected; not inspected: {', '.join(skipped)}."
        )
        to_inspect = to_inspect[:MAX_TEST_FILES]

    repository_file_set = set(repository_files)
    source_for_test: dict[str, list[str]] = {}
    for source_path, related in source_test_map:
        for test_path in related:
            source_for_test.setdefault(test_path, []).append(source_path)

    inspected: list[TestFileContext] = []
    for test_path in to_inspect:
        try:
            content = source.read_file(test_path, context.target_sha)
        except Exception as exc:
            logger.warning("Could not read test file '%s': %s", test_path, exc)
            complete = False
            limitations.append(f"Could not read test file '{test_path}': {exc}")
            continue

        if content is None:
            if test_path in changed_test_set and test_path not in repository_file_set:
                # The test file was deleted (or added then removed) in this diff.
                limitations.append(
                    f"Changed test file '{test_path}' does not exist at the target commit (it was deleted)."
                )
            else:
                complete = False
                limitations.append(f"Test file '{test_path}' could not be read at the target commit.")
            continue

        truncated = False
        text = content
        if len(text) > MAX_TEST_FILE_CHARS:
            text, truncated = _truncate_content(text, MAX_TEST_FILE_CHARS)
            complete = False
            limitations.append(
                f"Test file '{test_path}' was truncated after {MAX_TEST_FILE_CHARS} characters; "
                "later tests in that file were not inspected."
            )

        reasons: list[str] = []
        if test_path in changed_test_set:
            reasons.append("changed in this diff")
        if source_for_test.get(test_path):
            reasons.append("related to " + ", ".join(source_for_test[test_path]))
        inspected.append(
            TestFileContext(
                path=test_path,
                content=text,
                line_count=len(content.splitlines()) or 1,
                truncated=truncated,
                reason="; ".join(reasons) or "related test file",
            )
        )

    if repository_files and not repository_test_files and not changed_test_paths:
        logger.info("Test inspection found no test files in a repository with %d files.", len(repository_files))

    logger.info(
        "Test file inspection: %d file(s) inspected, complete=%s, limitations=%d",
        len(inspected),
        complete,
        len(limitations),
    )
    return TestInspection(
        complete=complete,
        repository_file_count=len(repository_files),
        inspected_files=tuple(inspected),
        changed_test_files=tuple(changed_test_paths),
        source_test_map=tuple(source_test_map),
        limitations=tuple(limitations),
    )
