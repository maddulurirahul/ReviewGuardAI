"""Shared setup helpers for the Phase 7 UI tests.

Temporary SQLite databases and temporary benchmark JSON result folders are used
for every test; the production database and benchmark results folder are never
touched. No live Ollama model is called.
"""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

from reviewguard.agents.schemas import (  # noqa: F401  (re-exported for tests)
    FinalReview,
    ReviewFinding,
    ReviewStatus,
)
from reviewguard.benchmarking import (
    BenchmarkCaseStatus,
    BenchmarkMetrics,
    BenchmarkRun,
    BenchmarkRunStatus,
    compute_metrics,
)
from reviewguard.config import PROJECT_ROOT, Settings
from reviewguard.storage import BenchmarkRepository, Database, ReviewRepository
from tests.agent_test_helpers import make_comparison
from tests.test_storage import (
    make_benchmark_run,
    make_case,
    make_finding,
    make_review,
    make_settings,
)

DATASET_PATH = PROJECT_ROOT / "benchmarks" / "datasets" / "local_bug_benchmark.json"

UI_SECRET_TOKEN = "ghp_UI_TEST_SECRET_TOKEN_NEVER_SHOWN"


def ui_settings(tmp: Path, *, name: str = "phase7-ui.db", include_token: bool = False) -> Settings:
    settings = make_settings(
        tmp,
        database_path=tmp / name,
        benchmark_results_dir=tmp / "benchmark-results",
        benchmark_dataset_path=DATASET_PATH,
    )
    if include_token:
        settings = replace(settings, github_token=UI_SECRET_TOKEN)
    return settings


def settings_script_expr(tmp: Path, *, name: str = "phase7-ui.db", include_token: bool = False) -> str:
    """Return Python source constructing a Settings object for an AppTest script."""
    token = f"github_token={UI_SECRET_TOKEN!r}" if include_token else "github_token=None"
    return (
        "from pathlib import Path\n"
        "from reviewguard.config import PROJECT_ROOT, Settings\n"
        f"settings = Settings(app_env='testing', log_level='INFO', log_dir=Path({str(tmp / 'logs')!r}), "
        "ollama_host='http://localhost:11434', ollama_model='test-model', ollama_timeout=5.0, "
        "ollama_review_timeout=30.0, "
        "benchmark_dataset_path=PROJECT_ROOT / 'benchmarks' / 'datasets' / 'local_bug_benchmark.json', "
        f"benchmark_results_dir=Path({str(tmp / 'benchmark-results')!r}), "
        f"database_path=Path({str(tmp / name)!r}), {token})\n"
    )


def seed_review(
    tmp: Path,
    *,
    name: str = "phase7-ui.db",
    summary: str = "Review summary.",
    repo_name: str = "alpha-repo",
    status: ReviewStatus = ReviewStatus.COMPLETE,
    complete: bool = True,
    started_at: str = "2026-12-19T10:00:00+00:00",
    target_sha: str | None = None,
    findings: list[ReviewFinding] | None = None,
    empty_diff: bool = False,
) -> str:
    """Insert one review directly into a temporary SQLite database."""
    settings = ui_settings(tmp, name=name)
    database = Database(settings.database_path)
    try:
        repository = ReviewRepository(database)
        comparison = make_comparison()
        sha = target_sha or hashlib.sha1(
            f"{repo_name}|{started_at}|{summary}|{status.value}".encode("utf-8")
        ).hexdigest()
        comparison = replace(
            comparison,
            target=replace(comparison.target, sha=sha),
        )
        review = make_review(
            status=status,
            complete=complete,
            findings=findings,
            summary=summary,
            empty_diff=empty_diff,
        )
        source = type("Source", (), {"root": tmp / repo_name})()
        record = repository.save_review(
            comparison,
            review,
            settings=settings,
            source=source,
            started_at=started_at,
            completed_at=started_at,
        )
        return record.review_id
    finally:
        database.close()


def seed_benchmark(
    tmp: Path,
    *,
    name: str = "phase7-ui.db",
    run_id: str,
    started_at: str = "2026-12-19T10:00:00+00:00",
    complete: bool = True,
    status: BenchmarkRunStatus | None = None,
    dataset_id: str = "ds",
    dataset_name: str = "UI Persisted Dataset",
    model: str = "test-model",
    case_id: str = "case-ok",
    metrics: BenchmarkMetrics | None = None,
    error_message: str | None = None,
) -> BenchmarkRun:
    """Insert one benchmark run directly into a temporary SQLite database."""
    settings = ui_settings(tmp, name=name)
    database = Database(settings.database_path)
    try:
        repository = BenchmarkRepository(database)
        run_status = status or (BenchmarkRunStatus.COMPLETE if complete else BenchmarkRunStatus.FAILED)
        if metrics is None:
            metrics = compute_metrics(1, 0, 0, 1) if complete else BenchmarkMetrics()
        if complete:
            case = make_case(case_id).model_copy(update={"metrics": metrics})
            cases = [case]
            scored = [case_id]
            errors: list[str] = []
            run_metrics = metrics
        else:
            case = make_case(case_id).model_copy(
                update={
                    "status": BenchmarkCaseStatus.FAILED,
                    "complete": False,
                    "metrics": BenchmarkMetrics(),
                    "findings": [],
                    "error_message": error_message or "Simulated failure",
                }
            )
            cases = [case]
            scored = []
            errors = [error_message or "Simulated failure"]
            run_metrics = BenchmarkMetrics()
        run = make_benchmark_run(
            run_id,
            started_at,
            complete=complete,
            cases=cases,
        ).model_copy(
            update={
                "status": run_status,
                "metrics": run_metrics,
                "scored_case_ids": scored,
                "errors": errors,
                "dataset_id": dataset_id,
                "dataset_name": dataset_name,
                "model": model,
            }
        )
        return repository.save(run)
    finally:
        database.close()
