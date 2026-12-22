"""Create a small, deterministic Git repository for trying out the Repository page.

Usage (from the project root):

    .venv\\Scripts\\python.exe examples\\create_demo_repo.py

By default the repository is created in ``examples/demo_repo``. If that folder
already exists the script stops, unless you pass ``--force`` to rebuild it.

The demo history has four commits:

  1. Initial commit                  - app.py, utils.py, old_notes.txt, README.md
  2. Add input validation to greet   - app.py and README.md modified
  3. Add multiply helper and docs    - utils.py, app.py and docs/usage.md
  4. Rename utils.py, add divide,    - utils.py -> math_utils.py (with edits),
     tests and clean up                 old_notes.txt deleted, app.py modified,
                                        tests/test_math_utils.py added

The default comparison on the Repository page (second-newest -> newest commit)
therefore shows an added, a deleted, a modified and a renamed file - every kind
of change the diff analyzer understands.

The commits use fixed author names and timestamps, so rebuilding the repo
produces the same history every time.
"""

from __future__ import annotations

import argparse
import os
import shutil
import stat
import subprocess
from pathlib import Path

AUTHOR_NAME = "ReviewGuard Demo"
AUTHOR_EMAIL = "demo@reviewguard.local"

APP_V1 = '''"""Tiny demo application used by ReviewGuard AI's Repository page."""


def greet(name):
    return "Hello " + name


if __name__ == "__main__":
    print(greet("World"))
'''

APP_V2 = '''"""Tiny demo application used by ReviewGuard AI's Repository page."""


def greet(name):
    if not name:
        raise ValueError("name must not be empty")
    return "Hello " + name


if __name__ == "__main__":
    print(greet("World"))
'''

APP_V3 = '''"""Tiny demo application used by ReviewGuard AI's Repository page."""

from utils import add


def greet(name):
    if not name:
        raise ValueError("name must not be empty")
    return "Hello " + name


if __name__ == "__main__":
    print(greet("World"), add(1, 2))
'''

APP_V4 = '''"""Tiny demo application used by ReviewGuard AI's Repository page."""

from math_utils import add, divide


def greet(name):
    if not name:
        raise ValueError("name must not be empty")
    return "Hello " + name


if __name__ == "__main__":
    print(greet("World"), add(1, 2), divide(10, 2))
'''

README_V1 = """# Demo project

A tiny example repository for ReviewGuard AI.
"""

README_V2 = """# Demo project

A tiny example repository for ReviewGuard AI.

## Usage

Run `python app.py` to print a greeting.
"""

UTILS_V1 = '''"""Small math helpers."""


def add(a, b):
    return a + b


def subtract(a, b):
    return a - b
'''

UTILS_V2 = '''"""Small math helpers."""


def add(a, b):
    return a + b


def subtract(a, b):
    return a - b


def multiply(a, b):
    return a * b
'''

MATH_UTILS_V3 = '''"""Small math helpers."""


def add(a, b):
    return a + b


def subtract(a, b):
    return a - b


def multiply(a, b):
    return a * b


def divide(a, b):
    if b == 0:
        raise ZeroDivisionError("cannot divide by zero")
    return a / b
'''

OLD_NOTES_V1 = """Old notes
---------

- line one
- line two
- line three
"""

USAGE_V1 = """# Usage

1. Install Python 3.10 or newer.
2. Run `python app.py`.
3. Import helpers from `math_utils.py` when you need them.
"""

TESTS_V1 = '''"""Tests for math_utils."""

from math_utils import add, divide


def test_add():
    assert add(1, 2) == 3


def test_divide_by_zero():
    try:
        divide(1, 0)
    except ZeroDivisionError:
        return
    raise AssertionError("expected ZeroDivisionError")
'''

COMMITS = (
    ("Initial commit", "2026-01-10T09:00:00+00:00"),
    ("Add input validation to greet", "2026-01-11T10:30:00+00:00"),
    ("Add multiply helper and usage docs", "2026-01-12T14:15:00+00:00"),
    ("Rename utils.py to math_utils.py, add divide and tests", "2026-01-13T16:45:00+00:00"),
)


def run_git(repo: Path, *args: str, date: str | None = None) -> str:
    """Run git inside ``repo`` with deterministic author/committer settings."""
    env = os.environ.copy()
    env.update(
        {
            "GIT_AUTHOR_NAME": AUTHOR_NAME,
            "GIT_AUTHOR_EMAIL": AUTHOR_EMAIL,
            "GIT_COMMITTER_NAME": AUTHOR_NAME,
            "GIT_COMMITTER_EMAIL": AUTHOR_EMAIL,
            "GIT_TERMINAL_PROMPT": "0",
        }
    )
    if date is not None:
        env["GIT_AUTHOR_DATE"] = date
        env["GIT_COMMITTER_DATE"] = date
    result = subprocess.run(
        [shutil.which("git") or "git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
    )
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed:\n{result.stderr.strip()}")
    return result.stdout.strip()


def write_text(path: Path, text: str) -> None:
    """Write a UTF-8 file with LF line endings so diffs look the same everywhere."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))


def commit(repo: Path, message: str, date: str) -> str:
    run_git(repo, "add", "-A")
    run_git(repo, "-c", "commit.gpgsign=false", "commit", "-m", message, date=date)
    return run_git(repo, "rev-parse", "HEAD")


def build_demo_repo(target: Path) -> list[tuple[str, str]]:
    """Create the demo repository in ``target`` and return (label, sha) pairs."""
    if not shutil.which("git"):
        raise SystemExit("Git is not installed or not on PATH. Install Git first, then run this script again.")

    target = target.resolve()
    target.mkdir(parents=True, exist_ok=True)
    run_git(target, "init", "-b", "main")
    run_git(target, "config", "user.name", AUTHOR_NAME)
    run_git(target, "config", "user.email", AUTHOR_EMAIL)
    run_git(target, "config", "core.autocrlf", "false")
    run_git(target, "config", "commit.gpgsign", "false")

    history: list[tuple[str, str]] = []

    # Commit 1: initial project files
    write_text(target / "app.py", APP_V1)
    write_text(target / "utils.py", UTILS_V1)
    write_text(target / "old_notes.txt", OLD_NOTES_V1)
    write_text(target / "README.md", README_V1)
    history.append((COMMITS[0][0], commit(target, COMMITS[0][0], COMMITS[0][1])))

    # Commit 2: validation in app.py, README updated
    write_text(target / "app.py", APP_V2)
    write_text(target / "README.md", README_V2)
    history.append((COMMITS[1][0], commit(target, COMMITS[1][0], COMMITS[1][1])))

    # Commit 3: multiply helper, app.py uses utils, docs added
    write_text(target / "utils.py", UTILS_V2)
    write_text(target / "app.py", APP_V3)
    write_text(target / "docs" / "usage.md", USAGE_V1)
    history.append((COMMITS[2][0], commit(target, COMMITS[2][0], COMMITS[2][1])))

    # Commit 4: rename utils.py (with divide helper), delete old notes, add tests
    run_git(target, "mv", "utils.py", "math_utils.py")
    write_text(target / "math_utils.py", MATH_UTILS_V3)
    write_text(target / "app.py", APP_V4)
    run_git(target, "rm", "--quiet", "old_notes.txt")
    write_text(target / "tests" / "test_math_utils.py", TESTS_V1)
    history.append((COMMITS[3][0], commit(target, COMMITS[3][0], COMMITS[3][1])))

    return history


def remove_tree(path: Path) -> None:
    """Delete a folder even when it contains read-only files (common inside .git on Windows)."""

    def handle_readonly_error(func, failed_path, exc_info) -> None:  # noqa: ANN001 - callback signature
        os.chmod(failed_path, stat.S_IWRITE)
        func(failed_path)

    shutil.rmtree(path, onerror=handle_readonly_error)


def main() -> None:
    default_target = Path(__file__).resolve().parent / "demo_repo"
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--target", type=Path, default=default_target, help="Folder for the demo repository")
    parser.add_argument("--force", action="store_true", help="Delete the target folder first if it already exists")
    args = parser.parse_args()

    target: Path = args.target
    if target.exists():
        if not args.force:
            raise SystemExit(f"{target} already exists. Pass --force to delete and rebuild it.")
        remove_tree(target)

    history = build_demo_repo(target)
    print(f"Created demo repository at {target}")
    for message, sha in history:
        print(f"  {sha[:7]}  {message}")


if __name__ == "__main__":
    main()
