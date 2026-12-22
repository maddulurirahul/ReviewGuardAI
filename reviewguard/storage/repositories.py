"""Repositories for reviews, benchmark runs and persisted application settings.

All SQL uses parameter placeholders (``?``) and every write runs in a
transaction. Review and benchmark saves are idempotent: a stable key/run ID
updates the existing record instead of creating duplicates.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from reviewguard.agents.schemas import (
    AgentError,
    AgentRun,
    ChunkLineRange,
    ChunkRun,
    FinalReview,
    QualityDecision,
    RejectedFinding,
    ReviewFinding,
    ReviewStatus,
)
from reviewguard.benchmarking.models import (
    BenchmarkCaseResult,
    BenchmarkMetrics,
    BenchmarkRun,
    BenchmarkRunStatus,
    MatchingResult,
)
from reviewguard.config import Settings
from reviewguard.integrations.repository import CommitComparison, CommitInfo, RepositoryInfo
from reviewguard.storage.database import (
    Database,
    DatabaseUnavailableError,
    StorageError,
    StorageValidationError,
)
from reviewguard.storage.models import (
    SEVERITY_ORDER,
    DashboardStats,
    PersistedReview,
    ReviewListItem,
    empty_commit,
    utc_now_iso,
)

logger = logging.getLogger(__name__)

_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


# ---------------------------------------------------------------------------
# Serialisation helpers
# ---------------------------------------------------------------------------
def _json(value: Any) -> str:
    """Serialise a JSON-compatible value deterministically."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def _loads(value: Any, default: Any) -> Any:
    """Parse a JSON column, returning ``default`` for NULL/empty/invalid text."""
    if value is None:
        return default
    if isinstance(value, (dict, list)):
        return value
    text = str(value).strip()
    if not text:
        return default
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        logger.warning("Ignoring malformed JSON stored in the database.")
        return default


def review_settings_metadata(settings: Settings | None) -> dict[str, Any]:
    """Return non-secret settings recorded with a persisted review."""
    if settings is None:
        return {}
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


def _resolve_repository_metadata(
    comparison: CommitComparison,
    source: Any = None,
    repository_info: RepositoryInfo | None = None,
) -> tuple[str, str, str]:
    """Best-effort repository name/source/location without network access."""
    if repository_info is not None:
        return (
            str(repository_info.name or ""),
            str(repository_info.source or ""),
            str(repository_info.location or ""),
        )
    if source is not None:
        root = getattr(source, "root", None)
        if root is not None:
            return Path(root).name, "local", str(root)
        slug = getattr(source, "slug", None)
        if slug:
            location = getattr(source, "repo_url", None) or getattr(source, "url", None) or str(slug)
            return str(slug), "github", str(location)
        info = getattr(source, "info", None)
        if isinstance(info, RepositoryInfo):
            return info.name, info.source, info.location
    return "unknown", "unknown", ""


def review_idempotency_key(
    comparison: CommitComparison,
    *,
    model: str,
    repository_name: str = "",
    repository_source: str = "",
    repository_location: str = "",
    settings_metadata: dict[str, Any] | None = None,
) -> str:
    """Build a stable key for retries of the same review configuration."""
    payload = {
        "repository_name": repository_name,
        "repository_source": repository_source,
        "repository_location": repository_location,
        "base_sha": comparison.base.sha,
        "target_sha": comparison.target.sha,
        "model": model,
        "settings": settings_metadata or {},
    }
    return hashlib.sha256(_json(payload).encode("utf-8")).hexdigest()


def _validate_review_record(record: PersistedReview) -> None:
    if not record.review_id or not _SAFE_ID.match(record.review_id):
        raise StorageValidationError(
            "review_id must start with a letter or digit and contain only letters, "
            "digits, '_', '-' or '.'."
        )
    if not record.idempotency_key or not _SAFE_ID.match(record.idempotency_key):
        raise StorageValidationError("A valid non-empty idempotency_key is required.")
    if record.duration_seconds < 0:
        raise StorageValidationError("duration_seconds must be greater than or equal to 0.")
    for name in (
        "duplicates_removed",
        "rejected_findings",
        "quality_rejected_findings",
        "trimmed_findings",
    ):
        if getattr(record, name) < 0:
            raise StorageValidationError(f"{name} must be greater than or equal to 0.")
    for name, count in record.category_counts.items():
        if not isinstance(count, int) or count < 0:
            raise StorageValidationError("category_counts values must be non-negative integers.")
    if not isinstance(record.settings, dict):
        raise StorageValidationError("settings must be a JSON object.")
    # Ensure every nested value serialises before opening a transaction.
    try:
        _json(record.model_dump(mode="json"))
    except (TypeError, ValueError) as exc:
        raise StorageValidationError(f"Review record is not JSON serialisable: {exc}") from exc


def _validate_benchmark_run(run: BenchmarkRun) -> None:
    if not run.run_id or not _SAFE_ID.match(run.run_id):
        raise StorageValidationError(
            "run_id must start with a letter or digit and contain only letters, "
            "digits, '_', '-' or '.'."
        )
    if run.duration_seconds < 0:
        raise StorageValidationError("duration_seconds must be greater than or equal to 0.")
    seen: set[str] = set()
    for case in run.cases:
        if not case.case_id or case.case_id in seen:
            raise StorageValidationError("Benchmark case IDs must be non-empty and unique.")
        seen.add(case.case_id)
        if case.duration_seconds < 0:
            raise StorageValidationError("Case duration_seconds must be non-negative.")
    try:
        _json(run.model_dump(mode="json"))
    except (TypeError, ValueError) as exc:
        raise StorageValidationError(f"Benchmark run is not JSON serialisable: {exc}") from exc


# ---------------------------------------------------------------------------
# Review repository
# ---------------------------------------------------------------------------
class ReviewRepository:
    """Persist and query review results and their child records."""

    _SORT_COLUMNS = {
        "started_at": "r.started_at",
        "completed_at": "r.completed_at",
        "repository_name": "r.repository_name",
        "status": "r.status",
        "duration_seconds": "r.duration_seconds",
        "model": "r.model",
        "finding_count": "finding_count",
    }

    def __init__(self, database: Database) -> None:
        self.database = database

    # -- building / saving --------------------------------------------------
    def build_record(
        self,
        comparison: CommitComparison,
        review: FinalReview,
        *,
        settings: Settings | None = None,
        repository_info: RepositoryInfo | None = None,
        source: Any = None,
        started_at: str | None = None,
        completed_at: str | None = None,
        review_id: str | None = None,
    ) -> PersistedReview:
        """Convert a finished review + comparison into a validated record."""
        if not isinstance(comparison, CommitComparison):
            raise StorageValidationError("comparison must be a CommitComparison.")
        if not isinstance(review, FinalReview):
            raise StorageValidationError("review must be a FinalReview.")
        repo_name, repo_source, repo_location = _resolve_repository_metadata(
            comparison, source=source, repository_info=repository_info
        )
        settings_meta = review_settings_metadata(settings)
        key = review_idempotency_key(
            comparison,
            model=review.model,
            repository_name=repo_name,
            repository_source=repo_source,
            repository_location=repo_location,
            settings_metadata=settings_meta,
        )
        completed = completed_at or utc_now_iso()
        if started_at is None:
            started_at = completed
            parsed: datetime | None = None
            try:
                parsed = datetime.fromisoformat(completed.replace("Z", "+00:00"))
            except ValueError:
                parsed = None
            if parsed is not None and review.duration_seconds > 0:
                started = parsed - timedelta(seconds=review.duration_seconds)
                started_at = started.isoformat(timespec="seconds")
        record = PersistedReview(
            review_id=review_id or f"rev-{key[:20]}",
            idempotency_key=key,
            repository_name=repo_name,
            repository_source=repo_source,
            repository_location=repo_location,
            base_commit=comparison.base,
            target_commit=comparison.target,
            model=review.model,
            status=review.review_status,
            complete=review.complete,
            empty_diff=review.empty_diff,
            summary=review.summary,
            key_risks=list(review.key_risks),
            recommendations=list(review.recommendations),
            category_counts=dict(review.category_counts),
            limitations=list(review.limitations),
            failed_agents=list(review.failed_agents),
            skipped_agents=list(review.skipped_agents),
            errors=list(review.errors),
            understanding=review.understanding,
            inspected_test_files=list(review.inspected_test_files),
            test_inspection_complete=review.test_inspection_complete,
            duplicates_removed=review.duplicates_removed,
            rejected_findings=review.rejected_findings,
            quality_rejected_findings=review.quality_rejected_findings,
            trimmed_findings=review.trimmed_findings,
            duration_seconds=review.duration_seconds,
            settings=settings_meta,
            started_at=started_at,
            completed_at=completed,
            created_at=utc_now_iso(),
            findings=list(review.findings),
            rejected_details=list(review.rejected_details),
            quality_decisions=list(review.quality_decisions),
            agent_runs=list(review.agent_runs),
            chunks=list(review.chunks),
        )
        _validate_review_record(record)
        return record

    def save_record(self, record: PersistedReview) -> PersistedReview:
        """Insert or idempotently update a persisted review."""
        validated = PersistedReview.model_validate(record.model_dump(mode="python"))
        _validate_review_record(validated)
        self.database.ensure_initialized()
        with self.database.transaction() as connection:
            existing_key = connection.execute(
                "SELECT review_id, created_at FROM reviews WHERE idempotency_key = ?",
                (validated.idempotency_key,),
            ).fetchone()
            existing_id = connection.execute(
                "SELECT review_id, created_at FROM reviews WHERE review_id = ?",
                (validated.review_id,),
            ).fetchone()
            effective_id = validated.review_id
            created_at = validated.created_at or utc_now_iso()
            if existing_key is not None:
                effective_id = str(existing_key["review_id"])
                created_at = str(existing_key["created_at"])
            elif existing_id is not None:
                created_at = str(existing_id["created_at"])
            if existing_key is not None or existing_id is not None:
                connection.execute("DELETE FROM reviews WHERE review_id = ?", (effective_id,))
            stored = validated.model_copy(
                update={"review_id": effective_id, "created_at": created_at}
            )
            self._insert_row(connection, stored)
        logger.info(
            "Persisted review %s (status=%s complete=%s findings=%d)",
            effective_id,
            stored.status.value,
            stored.complete,
            len(stored.findings),
        )
        return stored

    def save_review(
        self,
        comparison: CommitComparison,
        review: FinalReview,
        *,
        settings: Settings | None = None,
        repository_info: RepositoryInfo | None = None,
        source: Any = None,
        started_at: str | None = None,
        completed_at: str | None = None,
        review_id: str | None = None,
    ) -> PersistedReview:
        record = self.build_record(
            comparison,
            review,
            settings=settings,
            repository_info=repository_info,
            source=source,
            started_at=started_at,
            completed_at=completed_at,
            review_id=review_id,
        )
        return self.save_record(record)

    def _insert_row(self, connection: Any, record: PersistedReview) -> None:
        base = record.base_commit or empty_commit()
        target = record.target_commit or empty_commit()
        connection.execute(
            """
            INSERT INTO reviews (
                review_id, idempotency_key, repository_name, repository_source,
                repository_location, base_sha, target_sha, base_commit_title,
                base_commit_author, base_commit_date, target_commit_title,
                target_commit_author, target_commit_date, model, status, complete,
                empty_diff, summary, key_risks_json, recommendations_json,
                category_counts_json, limitations_json, failed_agents_json,
                skipped_agents_json, errors_json, understanding_json,
                inspected_test_files_json, test_inspection_complete,
                duplicates_removed, rejected_findings, quality_rejected_findings,
                trimmed_findings, duration_seconds, settings_json, started_at,
                completed_at, created_at
            ) VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
            )
            """,
            (
                record.review_id,
                record.idempotency_key,
                record.repository_name,
                record.repository_source,
                record.repository_location,
                base.sha,
                target.sha,
                base.title,
                base.author,
                base.date,
                target.title,
                target.author,
                target.date,
                record.model,
                record.status.value,
                1 if record.complete else 0,
                1 if record.empty_diff else 0,
                record.summary,
                _json(record.key_risks),
                _json(record.recommendations),
                _json(record.category_counts),
                _json(record.limitations),
                _json(record.failed_agents),
                _json(record.skipped_agents),
                _json([item.model_dump(mode="json") for item in record.errors]),
                _json(record.understanding.model_dump(mode="json"))
                if record.understanding is not None
                else None,
                _json(record.inspected_test_files),
                1 if record.test_inspection_complete else 0,
                record.duplicates_removed,
                record.rejected_findings,
                record.quality_rejected_findings,
                record.trimmed_findings,
                record.duration_seconds,
                _json(record.settings),
                record.started_at,
                record.completed_at,
                record.created_at or utc_now_iso(),
            ),
        )
        for position, finding in enumerate(record.findings):
            connection.execute(
                """
                INSERT INTO findings (
                    review_id, position, finding_id, category, title, description,
                    file_path, line, side, base_line, target_line, severity,
                    confidence, certainty, code_evidence, recommended_fix,
                    source_agent, source_chunk
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.review_id,
                    position,
                    finding.id,
                    finding.category.value,
                    finding.title,
                    finding.description,
                    finding.file_path,
                    finding.line,
                    finding.side.value,
                    finding.base_line,
                    finding.target_line,
                    finding.severity.value,
                    finding.confidence,
                    finding.certainty.value,
                    finding.code_evidence,
                    finding.recommended_fix,
                    finding.source_agent,
                    finding.source_chunk,
                ),
            )
        for position, rejected in enumerate(record.rejected_details):
            connection.execute(
                """
                INSERT INTO rejected_findings (
                    review_id, position, title, file_path, line, category, stage,
                    reason, source_agent, chunk_index
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.review_id,
                    position,
                    rejected.title,
                    rejected.file_path,
                    rejected.line,
                    rejected.category,
                    rejected.stage,
                    rejected.reason,
                    rejected.source_agent,
                    rejected.chunk_index,
                ),
            )
        for position, decision in enumerate(record.quality_decisions):
            connection.execute(
                """
                INSERT INTO quality_decisions (
                    review_id, position, title, file_path, line, category,
                    source_agent, chunk_index, stage, action, original_value,
                    adjusted_value, explanation, field, kept_location
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.review_id,
                    position,
                    decision.title,
                    decision.file_path,
                    decision.line,
                    decision.category,
                    decision.source_agent,
                    decision.chunk_index,
                    decision.stage,
                    decision.action.value,
                    decision.original_value,
                    decision.adjusted_value,
                    decision.explanation,
                    decision.field,
                    decision.kept_location,
                ),
            )
        for position, run in enumerate(record.agent_runs):
            connection.execute(
                """
                INSERT INTO agent_runs (
                    review_id, position, agent, status, duration_seconds, detail
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    record.review_id,
                    position,
                    run.agent,
                    run.status.value,
                    run.duration_seconds,
                    run.detail,
                ),
            )
        for position, chunk in enumerate(record.chunks):
            connection.execute(
                """
                INSERT INTO review_chunks (
                    review_id, position, chunk_index, status, attempts, files_json,
                    line_ranges_json, char_count, truncated, detail, finding_count,
                    rejected_findings, quality_rejected_findings, duplicates_removed,
                    trimmed_findings, duration_seconds, agent_runs_json, errors_json,
                    retry_errors_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.review_id,
                    position,
                    chunk.index,
                    chunk.status.value,
                    chunk.attempts,
                    _json(chunk.files),
                    _json([span.model_dump(mode="json") for span in chunk.line_ranges]),
                    chunk.char_count,
                    1 if chunk.truncated else 0,
                    chunk.detail,
                    chunk.finding_count,
                    chunk.rejected_findings,
                    chunk.quality_rejected_findings,
                    chunk.duplicates_removed,
                    chunk.trimmed_findings,
                    chunk.duration_seconds,
                    _json([run.model_dump(mode="json") for run in chunk.agent_runs]),
                    _json([err.model_dump(mode="json") for err in chunk.errors]),
                    _json([err.model_dump(mode="json") for err in chunk.retry_errors]),
                ),
            )

    # -- reads --------------------------------------------------------------
    def get(self, review_id: str) -> PersistedReview | None:
        if not review_id or not _SAFE_ID.match(review_id):
            raise StorageValidationError(f"Invalid review ID: {review_id!r}")
        self.database.ensure_initialized()
        with self.database.read() as connection:
            row = connection.execute(
                "SELECT * FROM reviews WHERE review_id = ?", (review_id,)
            ).fetchone()
            if row is None:
                return None
            return self._load_record(connection, row)

    def _load_record(self, connection: Any, row: Any) -> PersistedReview:
        review_id = str(row["review_id"])
        findings_rows = connection.execute(
            "SELECT * FROM findings WHERE review_id = ? ORDER BY position", (review_id,)
        ).fetchall()
        rejected_rows = connection.execute(
            "SELECT * FROM rejected_findings WHERE review_id = ? ORDER BY position",
            (review_id,),
        ).fetchall()
        decision_rows = connection.execute(
            "SELECT * FROM quality_decisions WHERE review_id = ? ORDER BY position",
            (review_id,),
        ).fetchall()
        run_rows = connection.execute(
            "SELECT * FROM agent_runs WHERE review_id = ? ORDER BY position", (review_id,)
        ).fetchall()
        chunk_rows = connection.execute(
            "SELECT * FROM review_chunks WHERE review_id = ? ORDER BY position", (review_id,)
        ).fetchall()
        try:
            findings = [
                ReviewFinding.model_validate(
                    {
                        "id": item["finding_id"],
                        "category": item["category"],
                        "title": item["title"],
                        "description": item["description"],
                        "file_path": item["file_path"],
                        "line": item["line"],
                        "side": item["side"],
                        "base_line": item["base_line"],
                        "target_line": item["target_line"],
                        "severity": item["severity"],
                        "confidence": item["confidence"],
                        "certainty": item["certainty"],
                        "code_evidence": item["code_evidence"],
                        "recommended_fix": item["recommended_fix"],
                        "source_agent": item["source_agent"],
                        "source_chunk": item["source_chunk"],
                    }
                )
                for item in findings_rows
            ]
            rejected_details = [
                RejectedFinding(
                    title=item["title"],
                    file_path=item["file_path"],
                    line=item["line"],
                    category=item["category"],
                    stage=item["stage"],
                    reason=item["reason"],
                    source_agent=item["source_agent"],
                    chunk_index=item["chunk_index"],
                )
                for item in rejected_rows
            ]
            quality_decisions = [
                QualityDecision(
                    title=item["title"],
                    file_path=item["file_path"],
                    line=item["line"],
                    category=item["category"],
                    source_agent=item["source_agent"],
                    chunk_index=item["chunk_index"],
                    stage=item["stage"],
                    action=item["action"],
                    original_value=item["original_value"],
                    adjusted_value=item["adjusted_value"],
                    explanation=item["explanation"],
                    field=item["field"],
                    kept_location=item["kept_location"],
                )
                for item in decision_rows
            ]
            agent_runs = [
                AgentRun(
                    agent=item["agent"],
                    status=item["status"],
                    duration_seconds=item["duration_seconds"],
                    detail=item["detail"],
                )
                for item in run_rows
            ]
            chunks = []
            for item in chunk_rows:
                line_ranges = [
                    ChunkLineRange.model_validate(span)
                    for span in _loads(item["line_ranges_json"], [])
                ]
                chunks.append(
                    ChunkRun(
                        index=item["chunk_index"],
                        status=item["status"],
                        attempts=item["attempts"],
                        files=list(_loads(item["files_json"], [])),
                        line_ranges=line_ranges,
                        char_count=item["char_count"],
                        truncated=bool(item["truncated"]),
                        detail=item["detail"],
                        agent_runs=[
                            AgentRun.model_validate(entry)
                            for entry in _loads(item["agent_runs_json"], [])
                        ],
                        errors=[
                            AgentError.model_validate(entry)
                            for entry in _loads(item["errors_json"], [])
                        ],
                        retry_errors=[
                            AgentError.model_validate(entry)
                            for entry in _loads(item["retry_errors_json"], [])
                        ],
                        finding_count=item["finding_count"],
                        rejected_findings=item["rejected_findings"],
                        quality_rejected_findings=item["quality_rejected_findings"],
                        duplicates_removed=item["duplicates_removed"],
                        trimmed_findings=item["trimmed_findings"],
                        duration_seconds=item["duration_seconds"],
                    )
                )
            understanding_raw = _loads(row["understanding_json"], None)
            errors_raw = _loads(row["errors_json"], [])
            data = {
                "review_id": review_id,
                "idempotency_key": row["idempotency_key"],
                "repository_name": row["repository_name"],
                "repository_source": row["repository_source"],
                "repository_location": row["repository_location"],
                "base_commit": CommitInfo(
                    sha=row["base_sha"],
                    title=row["base_commit_title"],
                    author=row["base_commit_author"],
                    date=row["base_commit_date"],
                    message="",
                ),
                "target_commit": CommitInfo(
                    sha=row["target_sha"],
                    title=row["target_commit_title"],
                    author=row["target_commit_author"],
                    date=row["target_commit_date"],
                    message="",
                ),
                "model": row["model"],
                "status": row["status"],
                "complete": bool(row["complete"]),
                "empty_diff": bool(row["empty_diff"]),
                "summary": row["summary"],
                "key_risks": list(_loads(row["key_risks_json"], [])),
                "recommendations": list(_loads(row["recommendations_json"], [])),
                "category_counts": dict(_loads(row["category_counts_json"], {})),
                "limitations": list(_loads(row["limitations_json"], [])),
                "failed_agents": list(_loads(row["failed_agents_json"], [])),
                "skipped_agents": list(_loads(row["skipped_agents_json"], [])),
                "errors": [AgentError.model_validate(entry) for entry in errors_raw],
                "understanding": understanding_raw,
                "inspected_test_files": list(_loads(row["inspected_test_files_json"], [])),
                "test_inspection_complete": bool(row["test_inspection_complete"]),
                "duplicates_removed": row["duplicates_removed"],
                "rejected_findings": row["rejected_findings"],
                "quality_rejected_findings": row["quality_rejected_findings"],
                "trimmed_findings": row["trimmed_findings"],
                "duration_seconds": row["duration_seconds"],
                "settings": dict(_loads(row["settings_json"], {})),
                "started_at": row["started_at"],
                "completed_at": row["completed_at"],
                "created_at": row["created_at"],
                "findings": findings,
                "rejected_details": rejected_details,
                "quality_decisions": quality_decisions,
                "agent_runs": agent_runs,
                "chunks": chunks,
            }
            return PersistedReview.model_validate(data)
        except (ValidationError, ValueError, TypeError, KeyError) as exc:
            raise StorageValidationError(
                f"Stored review {review_id} could not be read: {exc}"
            ) from exc

    def list_reviews(
        self,
        *,
        search: str | None = None,
        repository: str | None = None,
        status: str | ReviewStatus | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        sort_by: str = "started_at",
        descending: bool = True,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[ReviewListItem], int]:
        """Return filtered/paginated review list items and the total match count."""
        self.database.ensure_initialized()
        if limit < 0 or offset < 0:
            raise StorageValidationError("limit and offset must be non-negative.")
        if sort_by not in self._SORT_COLUMNS:
            raise StorageValidationError(
                f"Unsupported sort field {sort_by!r}. Expected one of "
                f"{', '.join(sorted(self._SORT_COLUMNS))}."
            )
        status_value: str | None = None
        if status not in (None, "", "all"):
            if isinstance(status, ReviewStatus):
                status_value = status.value
            else:
                raw = str(status).strip().lower()
                try:
                    status_value = ReviewStatus(raw).value
                except ValueError as exc:
                    raise StorageValidationError(
                        f"Invalid review status: {status!r}. Expected one of "
                        "complete, partial, failed, empty."
                    ) from exc

        where: list[str] = []
        params: list[Any] = []
        if search and search.strip():
            pattern = f"%{search.strip()}%"
            where.append(
                "("
                "r.repository_name LIKE ? OR r.repository_location LIKE ? OR r.model LIKE ? "
                "OR r.summary LIKE ? OR r.base_sha LIKE ? OR r.target_sha LIKE ? "
                "OR r.base_commit_title LIKE ? OR r.target_commit_title LIKE ? "
                "OR EXISTS (SELECT 1 FROM findings f WHERE f.review_id = r.review_id "
                "AND (f.title LIKE ? OR f.file_path LIKE ? OR f.description LIKE ?))"
                ")"
            )
            params.extend([pattern] * 11)
        if repository and repository.strip() and repository.strip() != "All repositories":
            where.append("r.repository_name = ?")
            params.append(repository.strip())
        if status_value is not None:
            where.append("r.status = ?")
            params.append(status_value)
        if date_from and date_from.strip():
            where.append("r.started_at >= ?")
            params.append(date_from.strip())
        if date_to and date_to.strip():
            where.append("r.started_at <= ?")
            params.append(date_to.strip())
        where_sql = (" WHERE " + " AND ".join(where)) if where else ""

        order_col = self._SORT_COLUMNS[sort_by]
        direction = "DESC" if descending else "ASC"
        order_sql = f"ORDER BY {order_col} {direction}, r.review_id {direction}"
        limit_sql = ""
        query_params = list(params)
        if limit is not None:
            limit_sql = " LIMIT ? OFFSET ?"
            query_params.extend([int(limit), int(offset)])
        query = f"""
            SELECT r.*,
                (SELECT COUNT(*) FROM findings f WHERE f.review_id = r.review_id) AS finding_count,
                (SELECT COUNT(*) FROM findings f WHERE f.review_id = r.review_id AND f.severity = 'critical') AS critical_count,
                (SELECT COUNT(*) FROM findings f WHERE f.review_id = r.review_id AND f.severity = 'high') AS high_count,
                (SELECT COUNT(*) FROM findings f WHERE f.review_id = r.review_id AND f.severity = 'medium') AS medium_count,
                (SELECT COUNT(*) FROM findings f WHERE f.review_id = r.review_id AND f.severity = 'low') AS low_count,
                (SELECT COUNT(*) FROM findings f WHERE f.review_id = r.review_id AND f.severity = 'info') AS info_count
            FROM reviews r{where_sql}
            {order_sql}{limit_sql}
        """
        with self.database.read() as connection:
            total = int(
                connection.execute(
                    f"SELECT COUNT(*) AS total FROM reviews r{where_sql}", params
                ).fetchone()["total"]
            )
            rows = connection.execute(query, query_params).fetchall()
        items: list[ReviewListItem] = []
        for row in rows:
            items.append(
                ReviewListItem(
                    review_id=row["review_id"],
                    repository_name=row["repository_name"],
                    repository_source=row["repository_source"],
                    base_sha=row["base_sha"],
                    target_sha=row["target_sha"],
                    base_title=row["base_commit_title"],
                    target_title=row["target_commit_title"],
                    model=row["model"],
                    status=row["status"],
                    complete=bool(row["complete"]),
                    empty_diff=bool(row["empty_diff"]),
                    summary=row["summary"],
                    finding_count=int(row["finding_count"] or 0),
                    severity_counts={
                        "critical": int(row["critical_count"] or 0),
                        "high": int(row["high_count"] or 0),
                        "medium": int(row["medium_count"] or 0),
                        "low": int(row["low_count"] or 0),
                        "info": int(row["info_count"] or 0),
                    },
                    rejected_findings=int(row["rejected_findings"] or 0),
                    duration_seconds=float(row["duration_seconds"] or 0.0),
                    started_at=row["started_at"],
                    completed_at=row["completed_at"],
                )
            )
        return items, total

    def distinct_repositories(self) -> list[str]:
        self.database.ensure_initialized()
        with self.database.read() as connection:
            rows = connection.execute(
                "SELECT DISTINCT repository_name FROM reviews "
                "WHERE repository_name <> '' ORDER BY repository_name COLLATE NOCASE"
            ).fetchall()
        return [str(row["repository_name"]) for row in rows]

    def delete(self, review_id: str) -> bool:
        if not review_id or not _SAFE_ID.match(review_id):
            raise StorageValidationError(f"Invalid review ID: {review_id!r}")
        self.database.ensure_initialized()
        with self.database.transaction() as connection:
            cursor = connection.execute(
                "DELETE FROM reviews WHERE review_id = ?", (review_id,)
            )
            return bool(cursor.rowcount)


# ---------------------------------------------------------------------------
# Benchmark repository
# ---------------------------------------------------------------------------
class BenchmarkRepository:
    """Persist and query benchmark runs and their per-case rows."""

    def __init__(self, database: Database) -> None:
        self.database = database

    def save(self, run: BenchmarkRun, *, saved_path: str | None = None) -> BenchmarkRun:
        if not isinstance(run, BenchmarkRun):
            raise StorageValidationError("run must be a BenchmarkRun.")
        validated = BenchmarkRun.model_validate(run.model_dump(mode="python"))
        _validate_benchmark_run(validated)
        stored = validated.model_copy(
            update={
                "started_at": validated.started_at or utc_now_iso(),
                "completed_at": validated.completed_at or utc_now_iso(),
                "saved_path": validated.saved_path if saved_path is None else saved_path,
            }
        )
        self.database.ensure_initialized()
        with self.database.transaction() as connection:
            existing = connection.execute(
                "SELECT created_at FROM benchmark_runs WHERE run_id = ?", (stored.run_id,)
            ).fetchone()
            created_at = str(existing["created_at"]) if existing is not None else utc_now_iso()
            if existing is not None:
                connection.execute("DELETE FROM benchmark_runs WHERE run_id = ?", (stored.run_id,))
            metrics = stored.metrics
            connection.execute(
                """
                INSERT INTO benchmark_runs (
                    run_id, dataset_id, dataset_name, dataset_fingerprint,
                    dataset_path, model, status, complete, tp, fp, fn, tn,
                    precision, recall, f1, fpr, metrics_json, scored_case_ids_json,
                    config_json, reproducibility_json, errors_json,
                    limitations_json, started_at, completed_at, duration_seconds,
                    saved_path, persistence_error, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    stored.run_id,
                    stored.dataset_id,
                    stored.dataset_name,
                    stored.dataset_fingerprint,
                    stored.dataset_path,
                    stored.model,
                    stored.status.value,
                    1 if stored.complete else 0,
                    metrics.tp,
                    metrics.fp,
                    metrics.fn,
                    metrics.tn,
                    metrics.precision,
                    metrics.recall,
                    metrics.f1,
                    metrics.fpr,
                    _json(metrics.model_dump(mode="json")),
                    _json(stored.scored_case_ids),
                    _json(stored.config),
                    _json(stored.reproducibility),
                    _json(stored.errors),
                    _json(stored.limitations),
                    stored.started_at,
                    stored.completed_at,
                    stored.duration_seconds,
                    stored.saved_path,
                    stored.persistence_error,
                    created_at,
                ),
            )
            for position, case in enumerate(stored.cases):
                cm = case.metrics
                connection.execute(
                    """
                    INSERT INTO benchmark_cases (
                        run_id, position, case_id, name, description, status,
                        complete, repository, base_commit, evaluated_commit,
                        fix_commit, model, tp, fp, fn, tn, precision, recall, f1,
                        fpr, metrics_json, matching_json, findings_json,
                        rejected_details_json, review_status, review_summary,
                        ground_truth_file, ground_truth_line_start,
                        ground_truth_line_end, ground_truth_category,
                        ground_truth_severity, ground_truth_explanation,
                        changed_lines_total, eligible_non_ground_truth_lines,
                        flagged_eligible_lines, error_type, error_message,
                        limitations_json, started_at, completed_at, duration_seconds
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        stored.run_id,
                        position,
                        case.case_id,
                        case.name,
                        case.description,
                        case.status.value,
                        1 if case.complete else 0,
                        case.repository,
                        case.base_commit,
                        case.evaluated_commit,
                        case.fix_commit,
                        case.model,
                        cm.tp,
                        cm.fp,
                        cm.fn,
                        cm.tn,
                        cm.precision,
                        cm.recall,
                        cm.f1,
                        cm.fpr,
                        _json(cm.model_dump(mode="json")),
                        _json(case.matching.model_dump(mode="json"))
                        if case.matching is not None
                        else None,
                        _json(case.findings),
                        _json([item.model_dump(mode="json") for item in case.rejected_details]),
                        case.review_status,
                        case.review_summary,
                        case.ground_truth_file,
                        case.ground_truth_line_start,
                        case.ground_truth_line_end,
                        case.ground_truth_category,
                        case.ground_truth_severity,
                        case.ground_truth_explanation,
                        case.changed_lines_total,
                        case.eligible_non_ground_truth_lines,
                        case.flagged_eligible_lines,
                        case.error_type,
                        case.error_message,
                        _json(case.limitations),
                        case.started_at,
                        case.completed_at,
                        case.duration_seconds,
                    ),
                )
        logger.info(
            "Persisted benchmark run %s (status=%s complete=%s cases=%d)",
            stored.run_id,
            stored.status.value,
            stored.complete,
            len(stored.cases),
        )
        return stored

    def _load_run(self, connection: Any, row: Any) -> BenchmarkRun:
        run_id = str(row["run_id"])
        case_rows = connection.execute(
            "SELECT * FROM benchmark_cases WHERE run_id = ? ORDER BY position", (run_id,)
        ).fetchall()
        metrics_data = _loads(row["metrics_json"], None)
        if isinstance(metrics_data, dict) and metrics_data:
            try:
                metrics = BenchmarkMetrics.model_validate(metrics_data)
            except ValidationError as exc:
                raise StorageValidationError(
                    f"Stored benchmark metrics for {run_id} are invalid: {exc}"
                ) from exc
        else:
            metrics = BenchmarkMetrics(
                tp=row["tp"],
                fp=row["fp"],
                fn=row["fn"],
                tn=row["tn"],
                precision=row["precision"],
                recall=row["recall"],
                f1=row["f1"],
                fpr=row["fpr"],
            )
        cases: list[BenchmarkCaseResult] = []
        try:
            for item in case_rows:
                case_metrics_raw = _loads(item["metrics_json"], None)
                if isinstance(case_metrics_raw, dict) and case_metrics_raw:
                    case_metrics = BenchmarkMetrics.model_validate(case_metrics_raw)
                else:
                    case_metrics = BenchmarkMetrics(
                        tp=item["tp"],
                        fp=item["fp"],
                        fn=item["fn"],
                        tn=item["tn"],
                        precision=item["precision"],
                        recall=item["recall"],
                        f1=item["f1"],
                        fpr=item["fpr"],
                    )
                matching_raw = _loads(item["matching_json"], None)
                matching = (
                    MatchingResult.model_validate(matching_raw)
                    if isinstance(matching_raw, dict)
                    else None
                )
                rejected_raw = list(_loads(item["rejected_details_json"], []))
                cases.append(
                    BenchmarkCaseResult.model_validate(
                        {
                            "case_id": item["case_id"],
                            "name": item["name"],
                            "description": item["description"],
                            "status": item["status"],
                            "complete": bool(item["complete"]),
                            "repository": item["repository"],
                            "base_commit": item["base_commit"],
                            "evaluated_commit": item["evaluated_commit"],
                            "fix_commit": item["fix_commit"],
                            "model": item["model"],
                            "metrics": case_metrics,
                            "matching": matching,
                            "findings": list(_loads(item["findings_json"], [])),
                            "rejected_details": rejected_raw,
                            "review_status": item["review_status"],
                            "review_summary": item["review_summary"],
                            "ground_truth_file": item["ground_truth_file"],
                            "ground_truth_line_start": item["ground_truth_line_start"],
                            "ground_truth_line_end": item["ground_truth_line_end"],
                            "ground_truth_category": item["ground_truth_category"],
                            "ground_truth_severity": item["ground_truth_severity"],
                            "ground_truth_explanation": item["ground_truth_explanation"],
                            "changed_lines_total": item["changed_lines_total"],
                            "eligible_non_ground_truth_lines": item[
                                "eligible_non_ground_truth_lines"
                            ],
                            "flagged_eligible_lines": item["flagged_eligible_lines"],
                            "error_type": item["error_type"],
                            "error_message": item["error_message"],
                            "limitations": list(_loads(item["limitations_json"], [])),
                            "started_at": item["started_at"],
                            "completed_at": item["completed_at"],
                            "duration_seconds": item["duration_seconds"],
                        }
                    )
                )
            return BenchmarkRun.model_validate(
                {
                    "run_id": run_id,
                    "dataset_id": row["dataset_id"],
                    "dataset_name": row["dataset_name"],
                    "dataset_fingerprint": row["dataset_fingerprint"],
                    "dataset_path": row["dataset_path"],
                    "model": row["model"],
                    "status": row["status"],
                    "complete": bool(row["complete"]),
                    "metrics": metrics,
                    "scored_case_ids": list(_loads(row["scored_case_ids_json"], [])),
                    "cases": cases,
                    "config": dict(_loads(row["config_json"], {})),
                    "reproducibility": dict(_loads(row["reproducibility_json"], {})),
                    "errors": list(_loads(row["errors_json"], [])),
                    "limitations": list(_loads(row["limitations_json"], [])),
                    "started_at": row["started_at"],
                    "completed_at": row["completed_at"],
                    "duration_seconds": row["duration_seconds"],
                    "saved_path": row["saved_path"],
                    "persistence_error": row["persistence_error"],
                }
            )
        except (ValidationError, ValueError, TypeError, KeyError) as exc:
            raise StorageValidationError(
                f"Stored benchmark run {run_id} could not be read: {exc}"
            ) from exc

    def get(self, run_id: str) -> BenchmarkRun | None:
        if not run_id or not _SAFE_ID.match(run_id):
            raise StorageValidationError(f"Invalid benchmark run ID: {run_id!r}")
        self.database.ensure_initialized()
        with self.database.read() as connection:
            row = connection.execute(
                "SELECT * FROM benchmark_runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            if row is None:
                return None
            return self._load_run(connection, row)

    def list_runs(self, *, limit: int | None = None, offset: int = 0) -> list[BenchmarkRun]:
        self.database.ensure_initialized()
        if offset < 0 or (limit is not None and limit < 0):
            raise StorageValidationError("limit and offset must be non-negative.")
        query = (
            "SELECT * FROM benchmark_runs "
            "ORDER BY started_at DESC, created_at DESC, run_id DESC"
        )
        params: list[Any] = []
        if limit is not None:
            query += " LIMIT ? OFFSET ?"
            params.extend([int(limit), int(offset)])
        with self.database.read() as connection:
            rows = connection.execute(query, params).fetchall()
            return [self._load_run(connection, row) for row in rows]

    def latest(self) -> BenchmarkRun | None:
        runs = self.list_runs(limit=1)
        return runs[0] if runs else None

    def metric_history(
        self,
        *,
        dataset_id: str | None = None,
        model: str | None = None,
        limit: int = 100,
    ) -> list[BenchmarkRun]:
        runs = self.list_runs(limit=limit)
        if dataset_id:
            runs = [run for run in runs if run.dataset_id == dataset_id]
        if model:
            runs = [run for run in runs if run.model == model]
        return runs

    def previous_run(self, run: BenchmarkRun) -> BenchmarkRun | None:
        """Return the previous persisted run for the same dataset and model."""
        runs = self.metric_history(dataset_id=run.dataset_id, model=run.model, limit=500)
        for candidate in runs:
            if candidate.run_id == run.run_id:
                continue
            if (candidate.started_at, candidate.run_id) < (run.started_at, run.run_id):
                return candidate
            # If ordering only differs by start timestamp, the first other row
            # after the current run in newest-first order is the previous run.
        for index, candidate in enumerate(runs):
            if candidate.run_id == run.run_id and index + 1 < len(runs):
                return runs[index + 1]
        return None

    def delete(self, run_id: str) -> bool:
        if not run_id or not _SAFE_ID.match(run_id):
            raise StorageValidationError(f"Invalid benchmark run ID: {run_id!r}")
        self.database.ensure_initialized()
        with self.database.transaction() as connection:
            cursor = connection.execute(
                "DELETE FROM benchmark_runs WHERE run_id = ?", (run_id,)
            )
            return bool(cursor.rowcount)


# ---------------------------------------------------------------------------
# Settings repository
# ---------------------------------------------------------------------------
class SettingsRepository:
    """Read/write non-secret application overrides stored in SQLite."""

    def __init__(self, database: Database) -> None:
        self.database = database

    def get_all(self) -> dict[str, str]:
        self.database.ensure_initialized()
        with self.database.read() as connection:
            rows = connection.execute(
                "SELECT setting_key, setting_value FROM app_settings ORDER BY setting_key"
            ).fetchall()
        return {str(row["setting_key"]): str(row["setting_value"]) for row in rows}

    def get(self, key: str) -> str | None:
        values = self.get_all()
        return values.get(key)

    def set_many(self, values: dict[str, str]) -> None:
        if not isinstance(values, dict):
            raise StorageValidationError("Settings values must be a dictionary.")
        cleaned: dict[str, str] = {}
        for key, value in values.items():
            if not isinstance(key, str) or not key.strip():
                raise StorageValidationError("Setting keys must be non-empty strings.")
            if key.strip().lower() in ("github_token", "token", "secret", "password"):
                raise StorageValidationError("Secrets must never be stored in the settings table.")
            if not isinstance(value, str):
                value = str(value)
            cleaned[key.strip()] = value
        self.database.ensure_initialized()
        timestamp = utc_now_iso()
        with self.database.transaction() as connection:
            for key, value in cleaned.items():
                connection.execute(
                    """
                    INSERT INTO app_settings (setting_key, setting_value, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(setting_key) DO UPDATE SET
                        setting_value = excluded.setting_value,
                        updated_at = excluded.updated_at
                    """,
                    (key, value, timestamp),
                )

    def delete(self, key: str) -> bool:
        self.database.ensure_initialized()
        with self.database.transaction() as connection:
            cursor = connection.execute(
                "DELETE FROM app_settings WHERE setting_key = ?", (key,)
            )
            return bool(cursor.rowcount)


# ---------------------------------------------------------------------------
# Dashboard aggregation
# ---------------------------------------------------------------------------
def get_dashboard_stats(database: Database) -> DashboardStats:
    """Return dashboard statistics queried from SQLite (no fabricated data)."""
    database.ensure_initialized()
    with database.read() as connection:
        review_counts = {
            str(row["status"]): int(row["count"])
            for row in connection.execute(
                "SELECT status, COUNT(*) AS count FROM reviews GROUP BY status"
            ).fetchall()
        }
        accepted = int(
            connection.execute("SELECT COUNT(*) AS count FROM findings").fetchone()["count"]
        )
        severity = {key: 0 for key in SEVERITY_ORDER}
        for row in connection.execute(
            "SELECT severity, COUNT(*) AS count FROM findings GROUP BY severity"
        ).fetchall():
            severity[str(row["severity"])] = int(row["count"])
        rejected_row = connection.execute(
            "SELECT COALESCE(SUM(rejected_findings), 0) AS total FROM reviews"
        ).fetchone()
        rejected = int(rejected_row["total"] or 0)
        decisions = int(
            connection.execute(
                "SELECT COUNT(*) AS count FROM quality_decisions"
            ).fetchone()["count"]
        )
        benchmark_counts = {
            str(row["status"]): int(row["count"])
            for row in connection.execute(
                "SELECT status, COUNT(*) AS count FROM benchmark_runs GROUP BY status"
            ).fetchall()
        }
    reviews = ReviewRepository(database)
    benchmarks = BenchmarkRepository(database)
    recent_reviews, _ = reviews.list_reviews(limit=5, sort_by="started_at", descending=True)
    recent_benchmarks = benchmarks.list_runs(limit=5)
    latest_benchmark = recent_benchmarks[0] if recent_benchmarks else None
    return DashboardStats(
        total_reviews=sum(review_counts.values()),
        completed_reviews=review_counts.get("complete", 0),
        partial_reviews=review_counts.get("partial", 0),
        failed_reviews=review_counts.get("failed", 0),
        empty_reviews=review_counts.get("empty", 0),
        accepted_findings=accepted,
        rejected_findings=rejected,
        quality_decisions=decisions,
        severity_counts=severity,
        total_benchmarks=sum(benchmark_counts.values()),
        completed_benchmarks=benchmark_counts.get("complete", 0),
        incomplete_benchmarks=benchmark_counts.get("incomplete", 0),
        failed_benchmarks=benchmark_counts.get("failed", 0),
        latest_benchmark=latest_benchmark,
        recent_reviews=recent_reviews,
        recent_benchmarks=recent_benchmarks,
    )


__all__ = [
    "BenchmarkRepository",
    "DatabaseUnavailableError",
    "ReviewRepository",
    "SettingsRepository",
    "StorageError",
    "StorageValidationError",
    "get_dashboard_stats",
    "review_idempotency_key",
    "review_settings_metadata",
]
