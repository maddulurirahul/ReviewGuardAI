"""Tests for reviewguard.integrations.git_manager using real (temporary) git repositories."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from reviewguard.integrations.git_manager import LocalGitRepository, is_git_repository
from reviewguard.integrations.repository import (
    InvalidCommitError,
    InvalidRepositoryError,
    RepositoryError,
    compare_commits,
)

GIT_EXE = shutil.which("git")

APP_V1 = 'def greet(name):\n    return "Hello " + name\n\n\nprint(greet("World"))\n'
APP_V2 = (
    "from utils import add\n"
    "\n"
    "\n"
    "def greet(name):\n"
    '    message = "Hello " + name\n'
    "    return message\n"
    "\n"
    "\n"
    'print(greet("World"), add(1, 2))\n'
)
UTILS_V1 = "def add(a, b):\n    return a + b\n\n\ndef subtract(a, b):\n    return a - b\n"
UTILS_V2 = (
    "def add(a, b):\n"
    "    # Add two numbers together.\n"
    "    return a + b\n"
    "\n"
    "\n"
    "def subtract(a, b):\n"
    "    return a - b\n"
    "\n"
    "\n"
    "def multiply(a, b):\n"
    "    return a * b\n"
)
HELPERS_V3 = UTILS_V2 + "\n\ndef divide(a, b):\n    return a / b\n"
NEW_FILE_V1 = "VALUE = 42\nprint(VALUE)\n"
NOTES_V1 = "line one\nline two\nline three\n"
OLD_TXT_V1 = "old one\nold two\n"
LOGO_V1 = b"\x89PNG\r\n\x1a\nfirst-version\x00\xff"
LOGO_V2 = b"\x89PNG\r\n\x1a\nsecond-version\x00\xfe\x01"

DATE_1 = "2026-01-01T10:00:00+00:00"
DATE_2 = "2026-01-02T11:30:00+00:00"
DATE_3 = "2026-01-03T12:45:00+00:00"


def run_git(repo: Path, *args: str, date: str | None = None) -> str:
    """Run a git command in a test repository and return its stdout."""
    env = os.environ.copy()
    env.update(
        {
            "GIT_AUTHOR_NAME": "Test User",
            "GIT_AUTHOR_EMAIL": "test@example.com",
            "GIT_COMMITTER_NAME": "Test User",
            "GIT_COMMITTER_EMAIL": "test@example.com",
            "GIT_TERMINAL_PROMPT": "0",
        }
    )
    if date is not None:
        env["GIT_AUTHOR_DATE"] = date
        env["GIT_COMMITTER_DATE"] = date
    result = subprocess.run(
        [GIT_EXE, "-C", str(repo), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        check=True,
    )
    return result.stdout.strip()


def write_text(path: Path, text: str) -> None:
    """Write text with LF line endings so diffs are identical on every OS."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))


def init_repo(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    run_git(path, "init", "-b", "main")
    run_git(path, "config", "user.name", "Test User")
    run_git(path, "config", "user.email", "test@example.com")
    run_git(path, "config", "core.autocrlf", "false")
    run_git(path, "config", "commit.gpgsign", "false")


def commit(repo: Path, message: str, date: str) -> str:
    """Stage everything and create a commit; return the full SHA."""
    run_git(repo, "add", "-A")
    args = ["-c", "commit.gpgsign=false", "commit", "-m", message[0]]
    for extra in message[1:]:
        args += ["-m", extra]
    run_git(repo, *args, date=date)
    return run_git(repo, "rev-parse", "HEAD")


def build_sample_history(repo: Path) -> dict[str, str]:
    """Create three commits that exercise added, modified, deleted, renamed and binary files."""
    shas: dict[str, str] = {}

    write_text(repo / "app.py", APP_V1)
    write_text(repo / "utils.py", UTILS_V1)
    write_text(repo / "notes.txt", NOTES_V1)
    write_text(repo / "old.txt", OLD_TXT_V1)
    (repo / "logo.bin").write_bytes(LOGO_V1)
    shas["c1"] = commit(repo, ["Initial commit"], DATE_1)

    write_text(repo / "app.py", APP_V2)
    write_text(repo / "utils.py", UTILS_V2)
    write_text(repo / "new_file.py", NEW_FILE_V1)
    shas["c2"] = commit(repo, ["Update greeting and add helper module", "Adds multiply helper."], DATE_2)

    run_git(repo, "mv", "utils.py", "helpers.py")
    write_text(repo / "helpers.py", HELPERS_V3)
    run_git(repo, "mv", "old.txt", "renamed.txt")
    run_git(repo, "rm", "--quiet", "notes.txt")
    (repo / "logo.bin").write_bytes(LOGO_V2)
    shas["c3"] = commit(repo, ["Rename utils module and clean up files"], DATE_3)

    return shas


@unittest.skipUnless(GIT_EXE, "git must be installed to run these tests")
class GitTestCase(unittest.TestCase):
    """Base class that gives every test an empty temporary repository."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.repo_path = Path(self._tmp.name) / "demo-repo"
        init_repo(self.repo_path)


class RepositoryValidationTests(GitTestCase):
    def test_valid_repository(self) -> None:
        repo = LocalGitRepository(self.repo_path)
        self.assertEqual(repo.root, self.repo_path.resolve())

    def test_path_wrapped_in_quotes_is_accepted(self) -> None:
        repo = LocalGitRepository(f'"{self.repo_path}"')
        self.assertEqual(repo.root, self.repo_path.resolve())

    def test_subfolder_of_a_repository_resolves_to_the_root(self) -> None:
        subfolder = self.repo_path / "src" / "package"
        subfolder.mkdir(parents=True)
        repo = LocalGitRepository(subfolder)
        self.assertEqual(repo.root, self.repo_path.resolve())

    def _chdir_to(self, folder: Path) -> None:
        """Change into ``folder`` for one test and restore the old directory afterwards.

        A relative path is only meaningful from a specific working directory,
        so the tests step into the temporary folder (which may be on another
        drive than the project).
        """
        previous = Path.cwd()
        os.chdir(folder)
        self.addCleanup(os.chdir, previous)

    def test_relative_path_is_accepted(self) -> None:
        self._chdir_to(self.repo_path.parent)
        repo = LocalGitRepository("demo-repo")
        self.assertEqual(repo.root, self.repo_path.resolve())
        self.assertEqual(repo.list_commits(), [])

    def test_relative_subfolder_path_is_accepted(self) -> None:
        subfolder = self.repo_path / "src"
        subfolder.mkdir()
        self._chdir_to(self.repo_path)
        self.assertEqual(LocalGitRepository("src").root, self.repo_path.resolve())

    def test_non_existent_path_is_rejected(self) -> None:
        missing = Path(self._tmp.name) / "does-not-exist"
        with self.assertRaises(InvalidRepositoryError) as ctx:
            LocalGitRepository(missing)
        self.assertIn("does not exist", str(ctx.exception))

    def test_plain_directory_is_rejected(self) -> None:
        plain_dir = Path(self._tmp.name) / "just-a-folder"
        plain_dir.mkdir()
        with self.assertRaises(InvalidRepositoryError) as ctx:
            LocalGitRepository(plain_dir)
        self.assertIn("not a Git repository", str(ctx.exception))

    def test_file_path_is_rejected(self) -> None:
        some_file = Path(self._tmp.name) / "file.txt"
        some_file.write_text("hello", encoding="utf-8")
        with self.assertRaises(InvalidRepositoryError) as ctx:
            LocalGitRepository(some_file)
        self.assertIn("not a folder", str(ctx.exception))

    def test_empty_path_is_rejected(self) -> None:
        with self.assertRaises(InvalidRepositoryError):
            LocalGitRepository("   ")

    def test_missing_git_executable_raises_repository_error(self) -> None:
        with self.assertRaises(RepositoryError) as ctx:
            LocalGitRepository(self.repo_path, git_executable="git-that-does-not-exist-xyz")
        self.assertIn("Git is not installed", str(ctx.exception))

    def test_is_git_repository_helper(self) -> None:
        self.assertTrue(is_git_repository(self.repo_path))
        plain_dir = Path(self._tmp.name) / "plain"
        plain_dir.mkdir()
        self.assertFalse(is_git_repository(plain_dir))
        self.assertFalse(is_git_repository(Path(self._tmp.name) / "missing"))


class RepositoryInfoTests(GitTestCase):
    def test_info_of_repository_with_commits(self) -> None:
        build_sample_history(self.repo_path)
        info = LocalGitRepository(self.repo_path).get_info()

        self.assertEqual(info.name, "demo-repo")
        self.assertEqual(info.source, "local")
        self.assertEqual(info.location, str(self.repo_path.resolve()))
        self.assertEqual(info.default_branch, "main")

    def test_empty_repository_is_handled_gracefully(self) -> None:
        repo = LocalGitRepository(self.repo_path)

        info = repo.get_info()
        self.assertEqual(info.default_branch, "main")  # the unborn branch name
        self.assertEqual(repo.list_commits(), [])
        self.assertEqual(repo.list_branches(), [])
        with self.assertRaises(InvalidCommitError):
            repo.resolve_commit("HEAD")

    def test_empty_repository_lists_no_commits_for_its_unborn_branch(self) -> None:
        """The Repository page asks for commits of the unborn branch by name."""
        repo = LocalGitRepository(self.repo_path)

        self.assertEqual(repo.list_commits(branch="main"), [])
        with self.assertRaises(RepositoryError):
            repo.list_commits(branch="does-not-exist")


class BranchTests(GitTestCase):
    def test_branches_are_listed_with_default_first(self) -> None:
        shas = build_sample_history(self.repo_path)
        run_git(self.repo_path, "branch", "feature/login", shas["c2"])
        run_git(self.repo_path, "branch", "alpha")

        branches = LocalGitRepository(self.repo_path).list_branches()

        self.assertEqual([b.name for b in branches], ["main", "alpha", "feature/login"])
        by_name = {b.name: b for b in branches}
        self.assertTrue(by_name["main"].is_default)
        self.assertEqual(by_name["main"].commit_sha, shas["c3"])
        self.assertFalse(by_name["feature/login"].is_default)
        self.assertEqual(by_name["feature/login"].commit_sha, shas["c2"])

    def test_checked_out_branch_is_marked_default(self) -> None:
        shas = build_sample_history(self.repo_path)
        run_git(self.repo_path, "branch", "feature/login", shas["c2"])
        run_git(self.repo_path, "checkout", "--quiet", "feature/login")

        branches = LocalGitRepository(self.repo_path).list_branches()
        self.assertEqual([b.name for b in branches], ["feature/login", "main"])
        self.assertTrue(branches[0].is_default)
        self.assertFalse(branches[1].is_default)
        self.assertEqual(LocalGitRepository(self.repo_path).get_info().default_branch, "feature/login")


class CommitHistoryTests(GitTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.shas = build_sample_history(self.repo_path)
        self.repo = LocalGitRepository(self.repo_path)

    def test_recent_commits_are_returned_newest_first(self) -> None:
        commits = self.repo.list_commits()

        self.assertEqual([c.sha for c in commits], [self.shas["c3"], self.shas["c2"], self.shas["c1"]])
        self.assertEqual(commits[0].title, "Rename utils module and clean up files")
        self.assertEqual(commits[1].title, "Update greeting and add helper module")
        self.assertEqual(commits[2].title, "Initial commit")
        for c in commits:
            self.assertEqual(len(c.sha), 40)
            self.assertEqual(c.short_sha, c.sha[:7])
            self.assertEqual(c.author, "Test User")
        # Some git versions write UTC as "Z" and others as "+00:00".
        self.assertEqual(commits[0].date.replace("Z", "+00:00"), DATE_3)
        self.assertEqual(commits[1].date.replace("Z", "+00:00"), DATE_2)
        self.assertEqual(commits[2].date.replace("Z", "+00:00"), DATE_1)

    def test_commit_message_and_title(self) -> None:
        commits = self.repo.list_commits()
        self.assertEqual(commits[1].title, "Update greeting and add helper module")
        self.assertEqual(commits[1].message, "Update greeting and add helper module\n\nAdds multiply helper.")

    def test_limit_and_branch_parameters(self) -> None:
        self.assertEqual([c.sha for c in self.repo.list_commits(limit=1)], [self.shas["c3"]])
        self.assertEqual([c.sha for c in self.repo.list_commits(limit=2)], [self.shas["c3"], self.shas["c2"]])
        self.assertEqual(self.repo.list_commits(limit=0), [])
        self.assertEqual(len(self.repo.list_commits(limit=100)), 3)
        self.assertEqual([c.sha for c in self.repo.list_commits(branch="main")], [self.shas["c3"], self.shas["c2"], self.shas["c1"]])
        self.assertEqual([c.sha for c in self.repo.list_commits(branch=self.shas["c1"])], [self.shas["c1"]])

    def test_unknown_branch_raises(self) -> None:
        with self.assertRaises(RepositoryError) as ctx:
            self.repo.list_commits(branch="no-such-branch")
        self.assertIn("no-such-branch", str(ctx.exception))

    def test_resolve_commit_accepts_full_sha_short_sha_branch_and_head(self) -> None:
        self.assertEqual(self.repo.resolve_commit(self.shas["c1"]).sha, self.shas["c1"])
        self.assertEqual(self.repo.resolve_commit(self.shas["c2"][:7]).sha, self.shas["c2"])
        self.assertEqual(self.repo.resolve_commit("main").sha, self.shas["c3"])
        self.assertEqual(self.repo.resolve_commit("HEAD").sha, self.shas["c3"])
        self.assertEqual(self.repo.resolve_commit("HEAD~2").sha, self.shas["c1"])

    def test_resolve_commit_rejects_invalid_references(self) -> None:
        bad_refs = ["", "   ", "deadbeefdeadbeef", "no-such-branch", "HEAD~10", "--all", "-n 1", "HEAD main"]
        for ref in bad_refs:
            with self.subTest(ref=ref):
                with self.assertRaises(InvalidCommitError):
                    self.repo.resolve_commit(ref)


class CommitComparisonTests(GitTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.shas = build_sample_history(self.repo_path)
        self.repo = LocalGitRepository(self.repo_path)

    def test_compare_initial_commit_with_second_commit(self) -> None:
        comparison = compare_commits(self.repo, self.shas["c1"], self.shas["c2"])
        analysis = comparison.analysis

        self.assertEqual(comparison.base.sha, self.shas["c1"])
        self.assertEqual(comparison.target.sha, self.shas["c2"])
        self.assertGreater(len(comparison.raw_diff), 0)
        self.assertEqual([f.path for f in analysis.added_files], ["new_file.py"])
        self.assertEqual(sorted(f.path for f in analysis.modified_files), ["app.py", "utils.py"])
        self.assertEqual(analysis.deleted_files, ())
        self.assertEqual(analysis.renamed_files, ())
        self.assertEqual(len(analysis.files), 3)

    def test_added_file_has_accurate_new_line_numbers(self) -> None:
        file_diff = compare_commits(self.repo, self.shas["c1"], self.shas["c2"]).analysis.added_files[0]

        self.assertIsNone(file_diff.old_path)
        self.assertEqual(file_diff.new_path, "new_file.py")
        self.assertEqual((file_diff.added_lines, file_diff.removed_lines), (2, 0))
        self.assertEqual(
            [(line.kind, line.content, line.old_line, line.new_line) for line in file_diff.hunks[0].lines],
            [("added", "VALUE = 42", None, 1), ("added", "print(VALUE)", None, 2)],
        )
        section = file_diff.changed_sections[0]
        self.assertEqual((section.new_start, section.new_end), (1, 2))

    def test_modified_file_has_accurate_old_and_new_line_numbers(self) -> None:
        analysis = compare_commits(self.repo, self.shas["c1"], self.shas["c2"]).analysis
        utils = next(f for f in analysis.modified_files if f.path == "utils.py")

        self.assertEqual((utils.added_lines, utils.removed_lines), (5, 0))
        self.assertEqual(len(utils.hunks), 1)
        self.assertEqual(
            [(line.kind, line.content, line.old_line, line.new_line) for line in utils.hunks[0].lines],
            [
                ("context", "def add(a, b):", 1, 1),
                ("added", "    # Add two numbers together.", None, 2),
                ("context", "    return a + b", 2, 3),
                ("context", "", 3, 4),
                ("context", "", 4, 5),
                ("context", "def subtract(a, b):", 5, 6),
                ("context", "    return a - b", 6, 7),
                ("added", "", None, 8),
                ("added", "", None, 9),
                ("added", "def multiply(a, b):", None, 10),
                ("added", "    return a * b", None, 11),
            ],
        )
        self.assertEqual(len(utils.changed_sections), 2)
        first, second = utils.changed_sections
        self.assertEqual((first.kind, first.old_start, first.new_start, first.new_end), ("added", None, 2, 2))
        self.assertEqual((second.kind, second.old_start, second.new_start, second.new_end), ("added", None, 8, 11))

    def test_modified_file_app_py_line_numbers(self) -> None:
        analysis = compare_commits(self.repo, self.shas["c1"], self.shas["c2"]).analysis
        app = next(f for f in analysis.modified_files if f.path == "app.py")

        # Every changed line number must match the real files.
        old_lines = APP_V1.splitlines()
        new_lines = APP_V2.splitlines()
        for hunk in app.hunks:
            for line in hunk.lines:
                if line.kind in ("context", "removed"):
                    self.assertEqual(old_lines[line.old_line - 1], line.content)
                if line.kind in ("context", "added"):
                    self.assertEqual(new_lines[line.new_line - 1], line.content)
        self.assertEqual(app.removed_lines, 2)
        self.assertEqual(app.added_lines, 6)
        self.assertEqual((app.old_path, app.new_path), ("app.py", "app.py"))

    def test_compare_second_with_third_commit_detects_all_change_types(self) -> None:
        comparison = compare_commits(self.repo, self.shas["c2"], self.shas["c3"])
        analysis = comparison.analysis

        self.assertEqual([f.path for f in analysis.added_files], [])
        self.assertEqual([f.path for f in analysis.deleted_files], ["notes.txt"])
        self.assertEqual([(f.old_path, f.new_path) for f in analysis.renamed_files], [
            ("utils.py", "helpers.py"),
            ("old.txt", "renamed.txt"),
        ])
        self.assertEqual([f.path for f in analysis.modified_files], ["logo.bin"])
        self.assertEqual(len(analysis.files), 4)

    def test_deleted_file_lines(self) -> None:
        analysis = compare_commits(self.repo, self.shas["c2"], self.shas["c3"]).analysis
        notes = analysis.deleted_files[0]

        self.assertEqual(notes.old_path, "notes.txt")
        self.assertIsNone(notes.new_path)
        self.assertEqual((notes.added_lines, notes.removed_lines), (0, 3))
        self.assertEqual(
            [(line.kind, line.content, line.old_line, line.new_line) for line in notes.hunks[0].lines],
            [("removed", "line one", 1, None), ("removed", "line two", 2, None), ("removed", "line three", 3, None)],
        )
        self.assertEqual((notes.changed_sections[0].old_start, notes.changed_sections[0].old_end), (1, 3))

    def test_renamed_file_with_edits_keeps_paths_and_line_numbers(self) -> None:
        analysis = compare_commits(self.repo, self.shas["c2"], self.shas["c3"]).analysis
        helpers = next(f for f in analysis.renamed_files if f.new_path == "helpers.py")

        self.assertEqual(helpers.old_path, "utils.py")
        self.assertEqual(helpers.status, "renamed")
        self.assertGreater(helpers.added_lines, 0)
        old_lines = UTILS_V2.splitlines()
        new_lines = HELPERS_V3.splitlines()
        for hunk in helpers.hunks:
            for line in hunk.lines:
                if line.kind in ("context", "removed"):
                    self.assertEqual(old_lines[line.old_line - 1], line.content)
                if line.kind in ("context", "added"):
                    self.assertEqual(new_lines[line.new_line - 1], line.content)
        self.assertEqual(helpers.added_lines, 4)
        self.assertEqual(helpers.changed_sections[0].kind, "added")
        self.assertEqual((helpers.changed_sections[0].new_start, helpers.changed_sections[0].new_end), (12, 15))

    def test_pure_rename_has_no_hunks(self) -> None:
        analysis = compare_commits(self.repo, self.shas["c2"], self.shas["c3"]).analysis
        renamed = next(f for f in analysis.renamed_files if f.new_path == "renamed.txt")

        self.assertEqual(renamed.old_path, "old.txt")
        self.assertEqual(renamed.hunks, ())
        self.assertEqual((renamed.added_lines, renamed.removed_lines), (0, 0))

    def test_binary_file_is_reported_without_hunks(self) -> None:
        analysis = compare_commits(self.repo, self.shas["c2"], self.shas["c3"]).analysis
        binary = analysis.modified_files[0]

        self.assertEqual(binary.path, "logo.bin")
        self.assertTrue(binary.is_binary)
        self.assertEqual(binary.hunks, ())
        self.assertFalse(binary.has_line_details)

    def test_total_counts(self) -> None:
        analysis = compare_commits(self.repo, self.shas["c2"], self.shas["c3"]).analysis
        # helpers.py: +4 lines (two blank lines, "def divide", "return"),
        # notes.txt: -3 lines, logo.bin: binary (no line counts).
        self.assertEqual(analysis.total_added_lines, 4)
        self.assertEqual(analysis.total_removed_lines, 3)

    def test_compare_commit_with_itself_is_empty(self) -> None:
        comparison = compare_commits(self.repo, self.shas["c2"], self.shas["c2"])
        self.assertEqual(comparison.raw_diff, "")
        self.assertTrue(comparison.analysis.is_empty)

    def test_get_diff_rejects_invalid_references(self) -> None:
        with self.assertRaises(InvalidCommitError):
            self.repo.get_diff("no-such-ref", self.shas["c2"])
        with self.assertRaises(InvalidCommitError):
            self.repo.get_diff(self.shas["c1"], "no-such-ref")

    def test_compare_commits_rejects_invalid_references(self) -> None:
        with self.assertRaises(InvalidCommitError):
            compare_commits(self.repo, "bad-base", self.shas["c2"])
        with self.assertRaises(InvalidCommitError):
            compare_commits(self.repo, self.shas["c1"], "bad-target")

    def test_repository_diff_tools_are_not_executed(self) -> None:
        """External diff drivers/textconv helpers configured in the repo must never run."""
        marker = self.repo_path / "external-diff-ran.txt"
        write_text(self.repo_path / ".gitattributes", "*.txt diff=evil\n")
        run_git(self.repo_path, "config", "diff.evil.command", f'cmd /c echo ran > "{marker}"')
        run_git(self.repo_path, "config", "diff.evil.textconv", "echo TEXTCONV_RAN")
        write_text(self.repo_path / "story.txt", "line one\nline two\n")
        before = commit(self.repo_path, ["Add a story file"], "2026-01-04T09:00:00+00:00")
        write_text(self.repo_path / "story.txt", "line one\nline two\nline three\n")
        after = commit(self.repo_path, ["Add a third line"], "2026-01-05T09:00:00+00:00")

        comparison = compare_commits(self.repo, before, after)

        self.assertFalse(marker.exists(), "The external diff command from the repository was executed!")
        self.assertNotIn("TEXTCONV_RAN", comparison.raw_diff)
        self.assertNotIn("external-diff-ran", comparison.raw_diff)
        story = comparison.analysis.modified_files[0]
        self.assertEqual(story.path, "story.txt")
        self.assertEqual(story.added_lines, 1)
        added = story.hunks[0].lines[-1]
        self.assertEqual((added.kind, added.content, added.old_line, added.new_line), ("added", "line three", None, 3))


class RepositoryFileReadingTests(GitTestCase):
    """Read-only list_files()/read_file() used by the Phase 3 test inspector."""

    def setUp(self) -> None:
        super().setUp()
        self.shas = build_sample_history(self.repo_path)
        self.repo = LocalGitRepository(self.repo_path)

    def test_list_files_at_a_commit(self) -> None:
        self.assertEqual(
            sorted(self.repo.list_files(self.shas["c1"])),
            ["app.py", "logo.bin", "notes.txt", "old.txt", "utils.py"],
        )
        self.assertEqual(
            sorted(self.repo.list_files(self.shas["c3"])),
            ["app.py", "helpers.py", "logo.bin", "new_file.py", "renamed.txt"],
        )

    def test_read_file_at_base_and_target_commit(self) -> None:
        self.assertEqual(self.repo.read_file("app.py", self.shas["c1"]), APP_V1)
        self.assertEqual(self.repo.read_file("app.py", self.shas["c2"]), APP_V2)
        self.assertEqual(self.repo.read_file("helpers.py", self.shas["c3"]), HELPERS_V3)
        # The same path before it existed is not available.
        self.assertIsNone(self.repo.read_file("new_file.py", self.shas["c1"]))
        self.assertIsNone(self.repo.read_file("missing.py", self.shas["c3"]))

    def test_read_file_does_not_use_the_working_tree(self) -> None:
        # Uncommitted edits must not leak into the committed content.
        write_text(self.repo_path / "app.py", "# dirty working tree\n")
        self.assertEqual(self.repo.read_file("app.py", self.shas["c2"]), APP_V2)

    def test_read_file_defaults_to_head(self) -> None:
        self.assertEqual(self.repo.read_file("app.py"), APP_V2)  # c3 did not touch app.py
        self.assertEqual(sorted(self.repo.list_files()), sorted(self.repo.list_files("HEAD")))

    def test_unsafe_paths_are_rejected(self) -> None:
        for path in ("../outside.txt", "/etc/passwd", "C:/Windows/win.ini", "..\\outside.txt", "a/../../b", ""):
            with self.subTest(path=path):
                self.assertIsNone(self.repo.read_file(path, self.shas["c3"]))

    def test_unknown_ref_raises_invalid_commit_error(self) -> None:
        with self.assertRaises(InvalidCommitError):
            self.repo.list_files("no-such-ref")
        with self.assertRaises(InvalidCommitError):
            self.repo.read_file("app.py", "no-such-ref")

    def test_reading_files_does_not_run_repository_code(self) -> None:
        marker = self.repo_path / "ran.txt"
        write_text(self.repo_path / "hook.py", f'open(r"{marker}", "w").write("ran")\n')
        commit(self.repo_path, ["Add hook-like script"], "2026-01-04T09:00:00+00:00")
        content = self.repo.read_file("hook.py", "HEAD")
        self.assertIn("ran.txt", content or "")
        self.assertFalse(marker.exists())


if __name__ == "__main__":
    unittest.main()
