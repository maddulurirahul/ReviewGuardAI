"""Deterministic historical benchmark repository builder.

The repository is rebuilt from fixed source files and fixed author/committer
dates. No shell commands from the generated repository are ever executed.
"""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
from dataclasses import dataclass
from pathlib import Path

BENCH_AUTHOR_NAME = "ReviewGuard Benchmark"
BENCH_AUTHOR_EMAIL = "benchmark@reviewguard.local"

README_C0 = "# Local history benchmark\n\nSynthetic demo repository for ReviewGuard AI benchmarks.\n"

CALCULATOR_BUG = 'def divide(a, b):\n    return a / b\n'
CALCULATOR_FIX = 'def divide(a, b):\n    if b == 0:\n        raise ValueError("b must not be zero")\n    return a / b\n'

SHELL_BUG = (
    "import os\n"
    "\n"
    "\n"
    "def run_shell(user_input):\n"
    '    return os.system("echo " + user_input)\n'
)
SHELL_FIX = (
    "import subprocess\n"
    "\n"
    "\n"
    "def run_shell(user_input):\n"
    '    return subprocess.run(["echo", user_input], shell=False, check=True)\n'
)

PAGINATION_BUG = (
    "def page_items(items, start, page_size):\n"
    "    end = start + page_size\n"
    "    return items[start:end + 1]\n"
)
PAGINATION_FIX = (
    "def page_items(items, start, page_size):\n"
    "    end = start + page_size\n"
    "    return items[start:end]\n"
)

# (message, date, {path: content}) after C0
COMMITS: tuple[tuple[str, str, dict[str, str]], ...] = (
    (
        "Introduce division helper without zero handling",
        "2026-01-10T10:00:00+00:00",
        {"calculator.py": CALCULATOR_BUG},
    ),
    (
        "Handle division by zero in divide",
        "2026-01-11T10:00:00+00:00",
        {"calculator.py": CALCULATOR_FIX},
    ),
    (
        "Add shell runner with unsafe command construction",
        "2026-01-12T10:00:00+00:00",
        {"shell_runner.py": SHELL_BUG},
    ),
    (
        "Use subprocess argument list in shell runner",
        "2026-01-13T10:00:00+00:00",
        {"shell_runner.py": SHELL_FIX},
    ),
    (
        "Add pagination helper with off-by-one end index",
        "2026-01-14T10:00:00+00:00",
        {"pagination.py": PAGINATION_BUG},
    ),
    (
        "Fix pagination end index",
        "2026-01-15T10:00:00+00:00",
        {"pagination.py": PAGINATION_FIX},
    ),
)


@dataclass(frozen=True)
class BuiltHistory:
    """SHAs produced by the deterministic repository builder."""

    base_commit: str  # C0
    div_zero_base: str
    div_zero_bug: str
    div_zero_fix: str
    shell_base: str
    shell_bug: str
    shell_fix: str
    pagination_base: str
    pagination_bug: str
    pagination_fix: str


def _git_env(date: str | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "GIT_AUTHOR_NAME": BENCH_AUTHOR_NAME,
            "GIT_AUTHOR_EMAIL": BENCH_AUTHOR_EMAIL,
            "GIT_COMMITTER_NAME": BENCH_AUTHOR_NAME,
            "GIT_COMMITTER_EMAIL": BENCH_AUTHOR_EMAIL,
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_CONFIG_NOSYSTEM": "1",
            # Ignore the machine's global Git configuration so the same commits
            # are produced on every machine (hooks, autocrlf, signing, ...).
            "GIT_CONFIG_GLOBAL": os.devnull,
        }
    )
    if date is not None:
        env["GIT_AUTHOR_DATE"] = date
        env["GIT_COMMITTER_DATE"] = date
    return env


def _run_git(repo: Path, *args: str, date: str | None = None, git_executable: str = "git") -> str:
    result = subprocess.run(
        [git_executable, "-C", str(repo), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=_git_env(date),
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"git {' '.join(args)} failed in {repo}: {result.stderr.strip() or result.stdout.strip()}"
        )
    return result.stdout.strip()


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content.encode("utf-8"))


def _remove_readonly_tree(path: Path) -> None:
    """Remove a tree even when Git objects are read-only (Windows)."""

    def handle_error(func, target, exc_info) -> None:  # type: ignore[no-untyped-def]
        os.chmod(target, stat.S_IWRITE | stat.S_IREAD)
        func(target)

    shutil.rmtree(path, onerror=handle_error)


def _commit(repo: Path, message: str, date: str, git_executable: str = "git") -> str:
    _run_git(repo, "add", "-A", git_executable=git_executable)
    _run_git(
        repo,
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-m",
        message,
        date=date,
        git_executable=git_executable,
    )
    return _run_git(repo, "rev-parse", "HEAD", git_executable=git_executable)


def build_local_history_repo(
    destination: str | Path,
    *,
    force: bool = False,
    git_executable: str = "git",
) -> BuiltHistory:
    """Create the deterministic synthetic benchmark repository.

    Args:
        destination: Folder to create. It must not exist unless ``force`` is
            true, in which case it is removed and rebuilt.
        force: Rebuild the folder from scratch.
        git_executable: Git executable to use.
    """
    repo = Path(destination).expanduser().resolve()
    if repo.exists():
        if not force:
            raise FileExistsError(f"Benchmark repository already exists: {repo} (pass force=True to rebuild)")
        _remove_readonly_tree(repo)
    repo.mkdir(parents=True, exist_ok=True)

    _run_git(repo, "init", "-b", "main", git_executable=git_executable)
    _run_git(repo, "config", "user.name", BENCH_AUTHOR_NAME, git_executable=git_executable)
    _run_git(repo, "config", "user.email", BENCH_AUTHOR_EMAIL, git_executable=git_executable)
    _run_git(repo, "config", "core.autocrlf", "false", git_executable=git_executable)
    _run_git(repo, "config", "commit.gpgsign", "false", git_executable=git_executable)

    _write(repo / "README.md", README_C0)
    c0 = _commit(repo, "Initial benchmark repository", "2026-01-09T10:00:00+00:00", git_executable)

    shas: list[str] = []
    for message, date, files in COMMITS:
        for rel_path, content in files.items():
            _write(repo / rel_path, content)
        shas.append(_commit(repo, message, date, git_executable))

    return BuiltHistory(
        base_commit=c0,
        div_zero_base=c0,
        div_zero_bug=shas[0],
        div_zero_fix=shas[1],
        shell_base=shas[1],
        shell_bug=shas[2],
        shell_fix=shas[3],
        pagination_base=shas[3],
        pagination_bug=shas[4],
        pagination_fix=shas[5],
    )
