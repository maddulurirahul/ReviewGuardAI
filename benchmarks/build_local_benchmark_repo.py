"""Rebuild and verify the deterministic synthetic benchmark Git repository.

Usage (from the project root):

    .venv\\Scripts\\python.exe benchmarks\\build_local_benchmark_repo.py
    .venv\\Scripts\\python.exe benchmarks\\build_local_benchmark_repo.py --force

The repository is created in ``benchmarks/repositories/local_history_benchmark``
from fixed source files, fixed author/committer identity and fixed timestamps.
The script verifies that the dataset's base, evaluated and fixing commit SHAs
match the rebuilt history. No code from the generated repository is executed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from reviewguard.benchmarking import load_dataset  # noqa: E402
from reviewguard.benchmarking.repository_builder import (  # noqa: E402
    BuiltHistory,
    build_local_history_repo,
)

DEFAULT_DESTINATION = PROJECT_ROOT / "benchmarks" / "repositories" / "local_history_benchmark"
DEFAULT_DATASET = PROJECT_ROOT / "benchmarks" / "datasets" / "local_bug_benchmark.json"

_CASE_HISTORY = {
    "division-by-zero": ("div_zero_base", "div_zero_bug", "div_zero_fix"),
    "unsafe-shell-command": ("shell_base", "shell_bug", "shell_fix"),
    "off-by-one-indexing": ("pagination_base", "pagination_bug", "pagination_fix"),
}


def verify_dataset(dataset_path: Path, built: BuiltHistory) -> list[str]:
    """Return mismatch messages between the dataset and rebuilt history."""
    issues: list[str] = []
    loaded = load_dataset(dataset_path)
    for case in loaded.dataset.cases:
        keys = _CASE_HISTORY.get(case.id)
        if keys is None:
            issues.append(f"Case {case.id!r} has no known history mapping.")
            continue
        expected_base = getattr(built, keys[0])
        expected_target = getattr(built, keys[1])
        expected_fix = getattr(built, keys[2])
        if case.review_input.base_commit != expected_base:
            issues.append(
                f"{case.id}: base_commit {case.review_input.base_commit} != rebuilt {expected_base}"
            )
        if case.review_input.target_commit != expected_target:
            issues.append(
                f"{case.id}: target_commit {case.review_input.target_commit} != rebuilt {expected_target}"
            )
        if case.ground_truth.fix_commit != expected_fix:
            issues.append(
                f"{case.id}: fix_commit {case.ground_truth.fix_commit} != rebuilt {expected_fix}"
            )
    return issues


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=DEFAULT_DESTINATION)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--force", action="store_true", help="Remove and rebuild an existing folder.")
    parser.add_argument("--git-executable", default="git")
    args = parser.parse_args(argv)

    built = build_local_history_repo(
        args.destination,
        force=args.force,
        git_executable=args.git_executable,
    )
    print(json.dumps(built.__dict__, indent=2))
    issues = verify_dataset(args.dataset, built)
    if issues:
        print("Dataset verification failed:", file=sys.stderr)
        for issue in issues:
            print(f"- {issue}", file=sys.stderr)
        return 1
    print(f"Dataset SHAs verified: {args.dataset}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
