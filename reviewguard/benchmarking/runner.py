"""Historical bug benchmark runner for Phase 6.

The runner is intentionally split into two phases per case:

1. ``_run_review_phase`` receives only a ``BenchmarkReviewInput`` (repository,
   base commit and evaluated commit). The default implementation opens the
   local Git repository read-only, compares those two commits and invokes the
   existing five-agent ``run_review`` pipeline.
2. ``build_case_result`` combines the finished review with the case's
   ``BenchmarkGroundTruth`` (including the fixing commit and explanation) to
   compute matching decisions and metrics.

Ground-truth fields are never included in review prompts or review context.
Each case is isolated so one failure cannot stop the remaining cases, and an
incomplete review is never reported as a completed benchmark case.
"""

from __future__ import annotations

import logging
import platform
import re
import subprocess
import time
import uuid
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from reviewguard import __version__
from reviewguard.agents.graph import run_review
from reviewguard.agents.schemas import FinalReview, ReviewStatus
from reviewguard.benchmarking.dataset_loader import (
    BenchmarkDatasetError,
    LoadedBenchmarkDataset,
    load_dataset,
)
from reviewguard.benchmarking.matcher import match_findings
from reviewguard.benchmarking.metrics import aggregate_metrics, calculate_case_metrics
from reviewguard.benchmarking.models import (
    METRIC_LIMITATIONS,
    BenchmarkCase,
    BenchmarkCaseResult,
    BenchmarkCaseStatus,
    BenchmarkMetrics,
    BenchmarkReviewInput,
    BenchmarkRun,
    BenchmarkRunStatus,
    MatchingConfig,
)
from reviewguard.benchmarking.result_store import JsonBenchmarkResultStore
from reviewguard.config import Settings, get_settings
from reviewguard.integrations.git_manager import LocalGitRepository
from reviewguard.integrations.repository import CommitComparison, compare_commits

logger = logging.getLogger(__name__)

_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")

ReviewFunction = Callable[..., tuple[FinalReview, CommitComparison]]
LLMFactory = Callable[[BenchmarkReviewInput], Any]


class BenchmarkRunnerError(ValueError):
    """Invalid benchmark runner input (selection, run ID, dependencies)."""


def utc_now() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _safe_error_message(exc: BaseException, limit: int = 1500) -> str:
    """Turn an exception into a bounded, readable message."""
    message = str(exc).strip() or exc.__class__.__name__
    return message[:limit]


def _git_version(git_executable: str = "git") -> str:
    """Best-effort Git version string for reproducibility metadata."""
    try:
        result = subprocess.run(
            [git_executable, "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
        )
    except OSError:
        return "unavailable"
    except subprocess.SubprocessError:
        return "unavailable"
    output = (result.stdout or result.stderr).strip().splitlines()
    return output[0].strip() if result.returncode == 0 and output else "unavailable"


def _review_settings_metadata(settings: Settings) -> dict[str, Any]:
    """Return non-secret review settings recorded for reproducibility."""
    return {
        "ollama_model": settings.ollama_model,
        "ollama_review_timeout_seconds": settings.ollama_review_timeout,
        "review_chunk_chars": settings.review_chunk_chars,
        "review_chunk_overlap_chars": settings.review_chunk_overlap_chars,
        "review_chunk_max_retries": settings.review_chunk_max_retries,
        "review_max_chunks": settings.review_max_chunks,
        "review_min_confidence": settings.review_min_confidence,
        "review_max_findings": settings.review_max_findings,
    }


# ---------------------------------------------------------------------------
# Case selection
# ---------------------------------------------------------------------------
def resolve_cases(
    loaded: LoadedBenchmarkDataset,
    *,
    case_id: str | None = None,
    case_ids: Sequence[str] | None = None,
) -> list[BenchmarkCase]:
    """Resolve a single case, selected cases or all enabled cases.

    Explicitly selected disabled cases are returned too so the runner can record
    them as ``skipped`` instead of silently dropping them.
    """
    if case_id is not None and case_ids is not None:
        raise BenchmarkRunnerError("Pass either case_id or case_ids, not both.")

    requested: list[str] | None
    if case_id is not None:
        requested = [case_id]
    elif case_ids is not None:
        requested = [str(item) for item in case_ids]
    else:
        requested = None

    if requested is None:
        selected = [case for case in loaded.dataset.cases if case.enabled]
        if not selected:
            raise BenchmarkRunnerError("The benchmark dataset has no enabled cases.")
        return selected

    if not requested:
        raise BenchmarkRunnerError("No benchmark cases were selected.")
    by_id = {case.id: case for case in loaded.dataset.cases}
    unknown = sorted({item for item in requested if item not in by_id})
    if unknown:
        raise BenchmarkDatasetError(
            f"Unknown benchmark case ID(s): {', '.join(unknown)}"
        )

    ordered: list[BenchmarkCase] = []
    seen: set[str] = set()
    for item in requested:
        if item in seen:
            continue
        seen.add(item)
        ordered.append(by_id[item])
    return ordered


# ---------------------------------------------------------------------------
# Review phase (receives review input only)
# ---------------------------------------------------------------------------
def _default_review_fn(
    review_input: BenchmarkReviewInput,
    *,
    settings: Settings,
    model: str | None,
    llm: Any | None,
) -> tuple[FinalReview, CommitComparison]:
    """Run the existing five-agent review for a leak-free benchmark input.

    Only the repository path, base commit and evaluated commit reach this
    function. Ground truth is not part of ``BenchmarkReviewInput``.
    """
    source = LocalGitRepository(review_input.repository)
    comparison = compare_commits(source, review_input.base_commit, review_input.target_commit)
    review = run_review(
        comparison,
        settings=settings,
        model=model,
        llm=llm,
        source=source,
    )
    return review, comparison


def _run_review_phase(
    review_input: BenchmarkReviewInput,
    *,
    review_fn: ReviewFunction,
    settings: Settings,
    model: str | None,
    llm: Any | None,
) -> tuple[FinalReview, CommitComparison]:
    """Execute the review phase with only the case's review input."""
    review, comparison = review_fn(
        review_input,
        settings=settings,
        model=model,
        llm=llm,
    )
    if not isinstance(review, FinalReview):
        raise TypeError(
            f"review_fn must return a FinalReview, got {type(review).__name__}"
        )
    if not isinstance(comparison, CommitComparison):
        raise TypeError(
            f"review_fn must return (FinalReview, CommitComparison), got {type(comparison).__name__} as second value"
        )
    return review, comparison


# ---------------------------------------------------------------------------
# Scoring phase (ground truth is used only here, after the review finished)
# ---------------------------------------------------------------------------
def build_case_result(
    case: BenchmarkCase,
    review: FinalReview,
    comparison: CommitComparison,
    *,
    repository: str | None = None,
    model: str = "",
    default_matching: MatchingConfig | None = None,
    started_at: str = "",
    completed_at: str = "",
    duration_seconds: float = 0.0,
) -> BenchmarkCaseResult:
    """Score a finished review against one case's ground truth.

    This is the only place ground truth, including the fixing commit, is used.
    Incomplete reviews are scored transparently but remain incomplete and are
    excluded from aggregate benchmark metrics.
    """
    truth = case.ground_truth
    matching = match_findings(
        review.findings,
        [truth],
        default_config=default_matching,
    )
    metrics, total_lines, eligible_non_gt, flagged = calculate_case_metrics(
        matching=matching,
        findings=review.findings,
        ground_truths=[truth],
        analysis=comparison.analysis,
    )

    limitations = list(review.limitations)
    if review.empty_diff or review.review_status == ReviewStatus.EMPTY:
        status = BenchmarkCaseStatus.INCOMPLETE
        complete = False
        limitations.append(
            "The review returned an empty diff, so there was no benchmark change to score."
        )
    elif not review.complete or review.review_status != ReviewStatus.COMPLETE:
        status = BenchmarkCaseStatus.INCOMPLETE
        complete = False
        missing = list(review.failed_agents) + list(review.skipped_agents)
        missing_text = ", ".join(missing) if missing else "unknown agent or chunk"
        limitations.append(
            f"Review is incomplete (review_status={review.review_status.value}); "
            f"unfinished agents/chunks: {missing_text}. Case metrics are partial and "
            "this case is not counted as completed."
        )
    else:
        status = BenchmarkCaseStatus.COMPLETED
        complete = True

    return BenchmarkCaseResult(
        case_id=case.id,
        name=case.name,
        description=case.description,
        status=status,
        complete=complete,
        repository=repository if repository is not None else case.review_input.repository,
        base_commit=case.review_input.base_commit,
        evaluated_commit=case.review_input.target_commit,
        fix_commit=truth.fix_commit,
        model=review.model or model,
        metrics=metrics,
        matching=matching,
        findings=[finding.model_dump(mode="json") for finding in review.findings],
        rejected_details=list(review.rejected_details),
        review_status=review.review_status.value,
        review_summary=review.summary,
        ground_truth_file=truth.file_path,
        ground_truth_line_start=truth.line_start,
        ground_truth_line_end=truth.line_end,
        ground_truth_category=truth.category.value,
        ground_truth_severity=truth.severity.value,
        ground_truth_explanation=truth.explanation,
        changed_lines_total=total_lines,
        eligible_non_ground_truth_lines=eligible_non_gt,
        flagged_eligible_lines=flagged,
        error_type="",
        error_message="",
        limitations=limitations,
        started_at=started_at,
        completed_at=completed_at,
        duration_seconds=round(duration_seconds, 4),
    )


def _failed_case_result(
    case: BenchmarkCase,
    review_input: BenchmarkReviewInput,
    resolved_model: str,
    exc: BaseException,
    *,
    started_at: str,
    completed_at: str,
    duration_seconds: float,
) -> BenchmarkCaseResult:
    message = _safe_error_message(exc)
    return BenchmarkCaseResult(
        case_id=case.id,
        name=case.name,
        description=case.description,
        status=BenchmarkCaseStatus.FAILED,
        complete=False,
        repository=str(review_input.repository),
        base_commit=review_input.base_commit,
        evaluated_commit=review_input.target_commit,
        fix_commit=case.ground_truth.fix_commit,
        model=resolved_model,
        metrics=BenchmarkMetrics(),
        matching=None,
        findings=[],
        rejected_details=[],
        review_status="",
        review_summary="",
        ground_truth_file=case.ground_truth.file_path,
        ground_truth_line_start=case.ground_truth.line_start,
        ground_truth_line_end=case.ground_truth.line_end,
        ground_truth_category=case.ground_truth.category.value,
        ground_truth_severity=case.ground_truth.severity.value,
        ground_truth_explanation=case.ground_truth.explanation,
        error_type=exc.__class__.__name__,
        error_message=message,
        limitations=[
            "The benchmark case failed before a review result could be scored; "
            "it is not included in aggregate metrics."
        ],
        started_at=started_at,
        completed_at=completed_at,
        duration_seconds=round(duration_seconds, 4),
    )


def _skipped_case_result(
    case: BenchmarkCase,
    review_input: BenchmarkReviewInput,
    resolved_model: str,
    *,
    started_at: str,
) -> BenchmarkCaseResult:
    return BenchmarkCaseResult(
        case_id=case.id,
        name=case.name,
        description=case.description,
        status=BenchmarkCaseStatus.SKIPPED,
        complete=False,
        repository=str(review_input.repository),
        base_commit=review_input.base_commit,
        evaluated_commit=review_input.target_commit,
        fix_commit=case.ground_truth.fix_commit,
        model=resolved_model,
        metrics=BenchmarkMetrics(),
        matching=None,
        findings=[],
        rejected_details=[],
        review_status="",
        review_summary="",
        ground_truth_file=case.ground_truth.file_path,
        ground_truth_line_start=case.ground_truth.line_start,
        ground_truth_line_end=case.ground_truth.line_end,
        ground_truth_category=case.ground_truth.category.value,
        ground_truth_severity=case.ground_truth.severity.value,
        ground_truth_explanation=case.ground_truth.explanation,
        error_type="",
        error_message="Case is disabled in the benchmark dataset.",
        limitations=[
            "The case is disabled in the benchmark dataset and was skipped; "
            "it is not included in aggregate metrics."
        ],
        started_at=started_at,
        completed_at=started_at,
        duration_seconds=0.0,
    )


def _persist_benchmark_sqlite(
    run: BenchmarkRun, settings: Settings, *, allow_implicit_default: bool = True
) -> None:
    """Save the run to the Phase 7 SQLite database without changing its outcome."""
    from reviewguard.config import is_default_production_database, is_test_process

    if (
        not allow_implicit_default
        and is_test_process()
        and is_default_production_database(settings.database_path)
    ):
        logger.info(
            "Skipping implicit benchmark persistence to the default production database during tests."
        )
        return
    try:
        from reviewguard.storage import BenchmarkRepository, Database

        database = Database(settings.database_path)
        try:
            repository = BenchmarkRepository(database)
            repository.save(run, saved_path=run.saved_path)
        finally:
            database.close()
        run.database_saved = True
        run.database_error = ""
        logger.info(
            "Persisted benchmark run %s to SQLite database %s",
            run.run_id,
            settings.database_path,
        )
    except Exception as exc:  # persistence failure must never change the result
        message = f"{exc.__class__.__name__}: {exc}"[:500]
        run.database_saved = False
        run.database_error = message
        logger.error("Could not persist benchmark run %s to SQLite: %s", run.run_id, message)


# ---------------------------------------------------------------------------
# Public runner
# ---------------------------------------------------------------------------
def run_benchmark(
    dataset: LoadedBenchmarkDataset | str | Path,
    *,
    case_id: str | None = None,
    case_ids: Sequence[str] | None = None,
    settings: Settings | None = None,
    model: str | None = None,
    llm: Any | None = None,
    llm_factory: LLMFactory | None = None,
    review_fn: ReviewFunction | None = None,
    default_matching: MatchingConfig | None = None,
    store: JsonBenchmarkResultStore | None = None,
    save: bool = True,
    run_id: str | None = None,
) -> BenchmarkRun:
    """Run a full, selected or single-case historical bug benchmark.

    Args:
        dataset: Loaded dataset or path to a benchmark dataset JSON file.
        case_id: Convenience selector for one case ID.
        case_ids: Optional selected case IDs, in execution order.
        settings: Application settings (defaults to ``get_settings()``).
        model: Optional Ollama model override for every case.
        llm: Optional single ``StructuredGenerator`` shared by all cases.
        llm_factory: Optional callable receiving only a ``BenchmarkReviewInput``
            and returning a fresh ``StructuredGenerator`` per case.
        review_fn: Optional dependency-injected review function with signature
            ``(review_input, *, settings, model, llm) -> (FinalReview, CommitComparison)``.
            It never receives ground truth.
        default_matching: Matching rules used when a ground truth does not define
            its own ``matching`` configuration.
        store: JSON result store (defaults to ``settings.benchmark_results_dir``).
        save: Whether to persist the JSON result.
        run_id: Optional explicit run ID (useful for reproducible tests).

    Returns:
        A ``BenchmarkRun``. Case failures are isolated; an incomplete or failed
        run has ``complete=False`` and is never reported as complete.
    """
    if llm is not None and llm_factory is not None:
        raise BenchmarkRunnerError("Pass either llm or llm_factory, not both.")

    loaded = dataset if isinstance(dataset, LoadedBenchmarkDataset) else load_dataset(dataset)
    cases = resolve_cases(loaded, case_id=case_id, case_ids=case_ids)

    effective_settings = settings or get_settings()
    resolved_model = (model or "").strip() or effective_settings.ollama_model
    resolved_run_id = (
        run_id.strip()
        if run_id is not None and run_id.strip()
        else f"bench-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
    )
    if not _RUN_ID_RE.match(resolved_run_id):
        raise BenchmarkRunnerError(
            "run_id must start with a letter or digit and contain only letters, "
            "digits, '_', '-' or '.'."
        )

    matching_default = default_matching or MatchingConfig()
    effective_review_fn = review_fn or _default_review_fn
    result_store = store
    if save and result_store is None:
        result_store = JsonBenchmarkResultStore(effective_settings.benchmark_results_dir)

    started_at = utc_now()
    run_started = time.perf_counter()
    results: list[BenchmarkCaseResult] = []

    for case in cases:
        case_started_at = utc_now()
        case_started = time.perf_counter()
        review_input = loaded.review_input(case)

        if not case.enabled:
            results.append(
                _skipped_case_result(
                    case,
                    review_input,
                    resolved_model,
                    started_at=case_started_at,
                )
            )
            logger.info("Benchmark case %s skipped: disabled in dataset.", case.id)
            continue

        try:
            case_llm = llm_factory(review_input) if llm_factory is not None else llm
            review, comparison = _run_review_phase(
                review_input,
                review_fn=effective_review_fn,
                settings=effective_settings,
                model=resolved_model,
                llm=case_llm,
            )
            case_result = build_case_result(
                case,
                review,
                comparison,
                repository=str(review_input.repository),
                model=resolved_model,
                default_matching=matching_default,
                started_at=case_started_at,
                completed_at=utc_now(),
                duration_seconds=time.perf_counter() - case_started,
            )
        except Exception as exc:  # isolate every case failure
            logger.error(
                "Benchmark case %s failed: %s: %s",
                case.id,
                exc.__class__.__name__,
                _safe_error_message(exc),
                exc_info=True,
            )
            case_result = _failed_case_result(
                case,
                review_input,
                resolved_model,
                exc,
                started_at=case_started_at,
                completed_at=utc_now(),
                duration_seconds=time.perf_counter() - case_started,
            )
        results.append(case_result)
        logger.info(
            "Benchmark case %s finished: status=%s complete=%s TP=%d FP=%d FN=%d TN=%d",
            case_result.case_id,
            case_result.status.value,
            case_result.complete,
            case_result.metrics.tp,
            case_result.metrics.fp,
            case_result.metrics.fn,
            case_result.metrics.tn,
        )

    completed_results = [
        item
        for item in results
        if item.status == BenchmarkCaseStatus.COMPLETED and item.complete
    ]
    aggregate = aggregate_metrics([item.metrics for item in completed_results])

    failed_count = sum(1 for item in results if item.status == BenchmarkCaseStatus.FAILED)
    skipped_count = sum(1 for item in results if item.status == BenchmarkCaseStatus.SKIPPED)
    incomplete_count = sum(1 for item in results if item.status == BenchmarkCaseStatus.INCOMPLETE)
    all_completed = bool(results) and len(completed_results) == len(results)
    if all_completed:
        run_status = BenchmarkRunStatus.COMPLETE
        complete = True
    else:
        complete = False
        attempted = [
            item
            for item in results
            if item.status != BenchmarkCaseStatus.SKIPPED
        ]
        if attempted and all(item.status == BenchmarkCaseStatus.FAILED for item in attempted):
            run_status = BenchmarkRunStatus.FAILED
        else:
            run_status = BenchmarkRunStatus.INCOMPLETE

    errors = [
        f"{item.case_id} ({item.error_type or 'Error'}): {item.error_message}"
        for item in results
        if item.status == BenchmarkCaseStatus.FAILED
    ]
    limitations = list(METRIC_LIMITATIONS)
    if not complete:
        limitations.append(
            "This benchmark run is not complete; aggregate metrics cover completed "
            "cases only and must not be reported as a full benchmark result."
        )
        if incomplete_count:
            limitations.append(
                f"{incomplete_count} case(s) returned an incomplete review and are "
                "excluded from aggregate metrics."
            )
        if failed_count:
            limitations.append(
                f"{failed_count} case(s) failed and are excluded from aggregate metrics."
            )
        if skipped_count:
            limitations.append(
                f"{skipped_count} case(s) were skipped and are excluded from aggregate metrics."
            )

    completed_at = utc_now()
    duration_seconds = round(time.perf_counter() - run_started, 4)
    config = {
        "requested_case_ids": [case.id for case in cases],
        "executed_case_ids": [
            item.case_id for item in results if item.status != BenchmarkCaseStatus.SKIPPED
        ],
        "scored_case_ids": [item.case_id for item in completed_results],
        "model": resolved_model,
        "matching_default": matching_default.model_dump(mode="json"),
        "review_settings": _review_settings_metadata(effective_settings),
    }
    reproducibility = {
        "run_id": resolved_run_id,
        "dataset_id": loaded.dataset.dataset_id,
        "dataset_name": loaded.dataset.name,
        "dataset_schema_version": loaded.dataset.schema_version,
        "dataset_path": str(loaded.path),
        "dataset_fingerprint": loaded.fingerprint,
        "app_version": __version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "git_version": _git_version(),
        "model": resolved_model,
        "matching_default": matching_default.model_dump(mode="json"),
        "review_settings": _review_settings_metadata(effective_settings),
        "started_at": started_at,
        "completed_at": completed_at,
    }

    run = BenchmarkRun(
        run_id=resolved_run_id,
        dataset_id=loaded.dataset.dataset_id,
        dataset_name=loaded.dataset.name,
        dataset_fingerprint=loaded.fingerprint,
        dataset_path=str(loaded.path),
        model=resolved_model,
        status=run_status,
        complete=complete,
        metrics=aggregate,
        scored_case_ids=[item.case_id for item in completed_results],
        cases=results,
        config=config,
        reproducibility=reproducibility,
        errors=errors,
        limitations=limitations,
        started_at=started_at,
        completed_at=completed_at,
        duration_seconds=duration_seconds,
    )

    if save and result_store is not None:
        try:
            target = result_store.result_path(resolved_run_id)
            run.saved_path = str(target)
            saved_to = result_store.save(run)
            run.saved_path = str(saved_to)
        except Exception as exc:  # persistence failures must never change the review result
            run.saved_path = ""
            run.persistence_error = _safe_error_message(exc)
            logger.error(
                "Could not save benchmark run %s: %s",
                resolved_run_id,
                run.persistence_error,
            )

    if save and settings is not None:
        _persist_benchmark_sqlite(run, effective_settings, allow_implicit_default=True)
    elif save:
        _persist_benchmark_sqlite(run, effective_settings, allow_implicit_default=False)

    logger.info(
        "Benchmark run %s finished: status=%s complete=%s completed=%d/%d "
        "TP=%d FP=%d FN=%d TN=%d precision=%.4f recall=%.4f F1=%.4f FPR=%.4f",
        run.run_id,
        run.status.value,
        run.complete,
        run.completed_cases,
        run.total_cases,
        run.metrics.tp,
        run.metrics.fp,
        run.metrics.fn,
        run.metrics.tn,
        run.metrics.precision,
        run.metrics.recall,
        run.metrics.f1,
        run.metrics.fpr,
    )
    return run
