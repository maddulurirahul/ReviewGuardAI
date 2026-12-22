"""SQLite schema and migration definitions for ReviewGuard AI.

The schema is intentionally normalised: a review has child rows for accepted
findings, rejected findings, quality decisions, agent runs and diff chunks.
Benchmark runs have child rows for each evaluated case. All tables use
parameterised access through the repositories in ``repositories.py``.

Foreign keys use ``ON DELETE CASCADE`` so deleting a review or benchmark run
removes all of its dependent rows in the same transaction.
"""

from __future__ import annotations

from dataclasses import dataclass

SCHEMA_VERSION = 1
SCHEMA_MIGRATIONS_TABLE = "schema_migrations"
APP_SETTINGS_TABLE = "app_settings"

CORE_TABLES: tuple[str, ...] = (
    "reviews",
    "agent_runs",
    "findings",
    "rejected_findings",
    "quality_decisions",
    "review_chunks",
    "benchmark_runs",
    "benchmark_cases",
)

ALL_TABLES: tuple[str, ...] = CORE_TABLES + (APP_SETTINGS_TABLE,)

_REVIEW_STATUS_CHECK = "status IN ('complete', 'partial', 'failed', 'empty')"
_AGENT_STATUS_CHECK = "status IN ('completed', 'failed', 'skipped')"
_CHUNK_STATUS_CHECK = "status IN ('completed', 'partial', 'failed', 'skipped')"
_BENCHMARK_RUN_STATUS_CHECK = "status IN ('complete', 'incomplete', 'failed')"
_BENCHMARK_CASE_STATUS_CHECK = "status IN ('completed', 'incomplete', 'failed', 'skipped')"

INITIAL_SCHEMA_STATEMENTS: tuple[str, ...] = (
    f"""
    CREATE TABLE IF NOT EXISTS reviews (
        review_id TEXT PRIMARY KEY,
        idempotency_key TEXT NOT NULL UNIQUE,
        repository_name TEXT NOT NULL,
        repository_source TEXT NOT NULL,
        repository_location TEXT NOT NULL DEFAULT '',
        base_sha TEXT NOT NULL,
        target_sha TEXT NOT NULL,
        base_commit_title TEXT NOT NULL DEFAULT '',
        base_commit_author TEXT NOT NULL DEFAULT '',
        base_commit_date TEXT NOT NULL DEFAULT '',
        target_commit_title TEXT NOT NULL DEFAULT '',
        target_commit_author TEXT NOT NULL DEFAULT '',
        target_commit_date TEXT NOT NULL DEFAULT '',
        model TEXT NOT NULL DEFAULT '',
        status TEXT NOT NULL CHECK ({_REVIEW_STATUS_CHECK}),
        complete INTEGER NOT NULL CHECK (complete IN (0, 1)),
        empty_diff INTEGER NOT NULL DEFAULT 0 CHECK (empty_diff IN (0, 1)),
        summary TEXT NOT NULL DEFAULT '',
        key_risks_json TEXT NOT NULL DEFAULT '[]',
        recommendations_json TEXT NOT NULL DEFAULT '[]',
        category_counts_json TEXT NOT NULL DEFAULT '{{}}',
        limitations_json TEXT NOT NULL DEFAULT '[]',
        failed_agents_json TEXT NOT NULL DEFAULT '[]',
        skipped_agents_json TEXT NOT NULL DEFAULT '[]',
        errors_json TEXT NOT NULL DEFAULT '[]',
        understanding_json TEXT,
        inspected_test_files_json TEXT NOT NULL DEFAULT '[]',
        test_inspection_complete INTEGER NOT NULL DEFAULT 1 CHECK (test_inspection_complete IN (0, 1)),
        duplicates_removed INTEGER NOT NULL DEFAULT 0 CHECK (duplicates_removed >= 0),
        rejected_findings INTEGER NOT NULL DEFAULT 0 CHECK (rejected_findings >= 0),
        quality_rejected_findings INTEGER NOT NULL DEFAULT 0 CHECK (quality_rejected_findings >= 0),
        trimmed_findings INTEGER NOT NULL DEFAULT 0 CHECK (trimmed_findings >= 0),
        duration_seconds REAL NOT NULL DEFAULT 0.0 CHECK (duration_seconds >= 0),
        settings_json TEXT NOT NULL DEFAULT '{{}}',
        started_at TEXT NOT NULL,
        completed_at TEXT NOT NULL,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS agent_runs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        review_id TEXT NOT NULL REFERENCES reviews(review_id) ON DELETE CASCADE,
        position INTEGER NOT NULL CHECK (position >= 0),
        agent TEXT NOT NULL,
        status TEXT NOT NULL CHECK ({agent_status}),
        duration_seconds REAL NOT NULL DEFAULT 0.0 CHECK (duration_seconds >= 0),
        detail TEXT NOT NULL DEFAULT '',
        UNIQUE (review_id, position)
    )
    """.format(agent_status=_AGENT_STATUS_CHECK),
    """
    CREATE TABLE IF NOT EXISTS findings (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        review_id TEXT NOT NULL REFERENCES reviews(review_id) ON DELETE CASCADE,
        position INTEGER NOT NULL CHECK (position >= 0),
        finding_id TEXT NOT NULL,
        category TEXT NOT NULL,
        title TEXT NOT NULL,
        description TEXT NOT NULL,
        file_path TEXT NOT NULL,
        line INTEGER NOT NULL CHECK (line >= 1),
        side TEXT NOT NULL CHECK (side IN ('base', 'target')),
        base_line INTEGER CHECK (base_line IS NULL OR base_line >= 1),
        target_line INTEGER CHECK (target_line IS NULL OR target_line >= 1),
        severity TEXT NOT NULL CHECK (severity IN ('info', 'low', 'medium', 'high', 'critical')),
        confidence REAL NOT NULL CHECK (confidence >= 0.0 AND confidence <= 1.0),
        certainty TEXT NOT NULL CHECK (certainty IN ('confirmed', 'potential')),
        code_evidence TEXT NOT NULL,
        recommended_fix TEXT NOT NULL,
        source_agent TEXT NOT NULL,
        source_chunk INTEGER CHECK (source_chunk IS NULL OR source_chunk >= 1),
        UNIQUE (review_id, position),
        UNIQUE (review_id, finding_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS rejected_findings (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        review_id TEXT NOT NULL REFERENCES reviews(review_id) ON DELETE CASCADE,
        position INTEGER NOT NULL CHECK (position >= 0),
        title TEXT NOT NULL DEFAULT '',
        file_path TEXT NOT NULL DEFAULT '',
        line INTEGER CHECK (line IS NULL OR line >= 1),
        category TEXT NOT NULL DEFAULT '',
        stage TEXT NOT NULL DEFAULT '',
        reason TEXT NOT NULL DEFAULT '',
        source_agent TEXT NOT NULL DEFAULT '',
        chunk_index INTEGER CHECK (chunk_index IS NULL OR chunk_index >= 1),
        UNIQUE (review_id, position)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS quality_decisions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        review_id TEXT NOT NULL REFERENCES reviews(review_id) ON DELETE CASCADE,
        position INTEGER NOT NULL CHECK (position >= 0),
        title TEXT NOT NULL DEFAULT '',
        file_path TEXT NOT NULL DEFAULT '',
        line INTEGER CHECK (line IS NULL OR line >= 1),
        category TEXT NOT NULL DEFAULT '',
        source_agent TEXT NOT NULL DEFAULT '',
        chunk_index INTEGER CHECK (chunk_index IS NULL OR chunk_index >= 1),
        stage TEXT NOT NULL DEFAULT '',
        action TEXT NOT NULL,
        original_value TEXT NOT NULL DEFAULT '',
        adjusted_value TEXT NOT NULL DEFAULT '',
        explanation TEXT NOT NULL DEFAULT '',
        field TEXT NOT NULL DEFAULT '',
        kept_location TEXT NOT NULL DEFAULT '',
        UNIQUE (review_id, position)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS review_chunks (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        review_id TEXT NOT NULL REFERENCES reviews(review_id) ON DELETE CASCADE,
        position INTEGER NOT NULL CHECK (position >= 0),
        chunk_index INTEGER NOT NULL CHECK (chunk_index >= 1),
        status TEXT NOT NULL CHECK ({chunk_status}),
        attempts INTEGER NOT NULL DEFAULT 1 CHECK (attempts >= 0),
        files_json TEXT NOT NULL DEFAULT '[]',
        line_ranges_json TEXT NOT NULL DEFAULT '[]',
        char_count INTEGER NOT NULL DEFAULT 0 CHECK (char_count >= 0),
        truncated INTEGER NOT NULL DEFAULT 0 CHECK (truncated IN (0, 1)),
        detail TEXT NOT NULL DEFAULT '',
        finding_count INTEGER NOT NULL DEFAULT 0 CHECK (finding_count >= 0),
        rejected_findings INTEGER NOT NULL DEFAULT 0 CHECK (rejected_findings >= 0),
        quality_rejected_findings INTEGER NOT NULL DEFAULT 0 CHECK (quality_rejected_findings >= 0),
        duplicates_removed INTEGER NOT NULL DEFAULT 0 CHECK (duplicates_removed >= 0),
        trimmed_findings INTEGER NOT NULL DEFAULT 0 CHECK (trimmed_findings >= 0),
        duration_seconds REAL NOT NULL DEFAULT 0.0 CHECK (duration_seconds >= 0),
        agent_runs_json TEXT NOT NULL DEFAULT '[]',
        errors_json TEXT NOT NULL DEFAULT '[]',
        retry_errors_json TEXT NOT NULL DEFAULT '[]',
        UNIQUE (review_id, position)
    )
    """.format(chunk_status=_CHUNK_STATUS_CHECK),
    f"""
    CREATE TABLE IF NOT EXISTS benchmark_runs (
        run_id TEXT PRIMARY KEY,
        dataset_id TEXT NOT NULL,
        dataset_name TEXT NOT NULL DEFAULT '',
        dataset_fingerprint TEXT NOT NULL,
        dataset_path TEXT NOT NULL DEFAULT '',
        model TEXT NOT NULL DEFAULT '',
        status TEXT NOT NULL CHECK ({_BENCHMARK_RUN_STATUS_CHECK}),
        complete INTEGER NOT NULL CHECK (complete IN (0, 1)),
        tp INTEGER NOT NULL DEFAULT 0 CHECK (tp >= 0),
        fp INTEGER NOT NULL DEFAULT 0 CHECK (fp >= 0),
        fn INTEGER NOT NULL DEFAULT 0 CHECK (fn >= 0),
        tn INTEGER NOT NULL DEFAULT 0 CHECK (tn >= 0),
        precision REAL NOT NULL DEFAULT 0.0 CHECK (precision >= 0.0 AND precision <= 1.0),
        recall REAL NOT NULL DEFAULT 0.0 CHECK (recall >= 0.0 AND recall <= 1.0),
        f1 REAL NOT NULL DEFAULT 0.0 CHECK (f1 >= 0.0 AND f1 <= 1.0),
        fpr REAL NOT NULL DEFAULT 0.0 CHECK (fpr >= 0.0 AND fpr <= 1.0),
        metrics_json TEXT NOT NULL DEFAULT '{{}}',
        scored_case_ids_json TEXT NOT NULL DEFAULT '[]',
        config_json TEXT NOT NULL DEFAULT '{{}}',
        reproducibility_json TEXT NOT NULL DEFAULT '{{}}',
        errors_json TEXT NOT NULL DEFAULT '[]',
        limitations_json TEXT NOT NULL DEFAULT '[]',
        started_at TEXT NOT NULL,
        completed_at TEXT NOT NULL,
        duration_seconds REAL NOT NULL DEFAULT 0.0 CHECK (duration_seconds >= 0),
        saved_path TEXT NOT NULL DEFAULT '',
        persistence_error TEXT NOT NULL DEFAULT '',
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS benchmark_cases (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        run_id TEXT NOT NULL REFERENCES benchmark_runs(run_id) ON DELETE CASCADE,
        position INTEGER NOT NULL CHECK (position >= 0),
        case_id TEXT NOT NULL,
        name TEXT NOT NULL DEFAULT '',
        description TEXT NOT NULL DEFAULT '',
        status TEXT NOT NULL CHECK ({case_status}),
        complete INTEGER NOT NULL CHECK (complete IN (0, 1)),
        repository TEXT NOT NULL DEFAULT '',
        base_commit TEXT NOT NULL DEFAULT '',
        evaluated_commit TEXT NOT NULL DEFAULT '',
        fix_commit TEXT NOT NULL DEFAULT '',
        model TEXT NOT NULL DEFAULT '',
        tp INTEGER NOT NULL DEFAULT 0 CHECK (tp >= 0),
        fp INTEGER NOT NULL DEFAULT 0 CHECK (fp >= 0),
        fn INTEGER NOT NULL DEFAULT 0 CHECK (fn >= 0),
        tn INTEGER NOT NULL DEFAULT 0 CHECK (tn >= 0),
        precision REAL NOT NULL DEFAULT 0.0 CHECK (precision >= 0.0 AND precision <= 1.0),
        recall REAL NOT NULL DEFAULT 0.0 CHECK (recall >= 0.0 AND recall <= 1.0),
        f1 REAL NOT NULL DEFAULT 0.0 CHECK (f1 >= 0.0 AND f1 <= 1.0),
        fpr REAL NOT NULL DEFAULT 0.0 CHECK (fpr >= 0.0 AND fpr <= 1.0),
        metrics_json TEXT NOT NULL DEFAULT '{{}}',
        matching_json TEXT,
        findings_json TEXT NOT NULL DEFAULT '[]',
        rejected_details_json TEXT NOT NULL DEFAULT '[]',
        review_status TEXT NOT NULL DEFAULT '',
        review_summary TEXT NOT NULL DEFAULT '',
        ground_truth_file TEXT NOT NULL DEFAULT '',
        ground_truth_line_start INTEGER CHECK (ground_truth_line_start IS NULL OR ground_truth_line_start >= 1),
        ground_truth_line_end INTEGER CHECK (ground_truth_line_end IS NULL OR ground_truth_line_end >= 1),
        ground_truth_category TEXT NOT NULL DEFAULT '',
        ground_truth_severity TEXT NOT NULL DEFAULT '',
        ground_truth_explanation TEXT NOT NULL DEFAULT '',
        changed_lines_total INTEGER NOT NULL DEFAULT 0 CHECK (changed_lines_total >= 0),
        eligible_non_ground_truth_lines INTEGER NOT NULL DEFAULT 0 CHECK (eligible_non_ground_truth_lines >= 0),
        flagged_eligible_lines INTEGER NOT NULL DEFAULT 0 CHECK (flagged_eligible_lines >= 0),
        error_type TEXT NOT NULL DEFAULT '',
        error_message TEXT NOT NULL DEFAULT '',
        limitations_json TEXT NOT NULL DEFAULT '[]',
        started_at TEXT NOT NULL DEFAULT '',
        completed_at TEXT NOT NULL DEFAULT '',
        duration_seconds REAL NOT NULL DEFAULT 0.0 CHECK (duration_seconds >= 0),
        UNIQUE (run_id, position),
        UNIQUE (run_id, case_id)
    )
    """.format(case_status=_BENCHMARK_CASE_STATUS_CHECK),
    f"""
    CREATE TABLE IF NOT EXISTS {APP_SETTINGS_TABLE} (
        setting_key TEXT PRIMARY KEY,
        setting_value TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_reviews_started_at ON reviews(started_at DESC)",
    "CREATE INDEX IF NOT EXISTS idx_reviews_status ON reviews(status)",
    "CREATE INDEX IF NOT EXISTS idx_reviews_repository ON reviews(repository_name, repository_source)",
    "CREATE INDEX IF NOT EXISTS idx_agent_runs_review ON agent_runs(review_id, position)",
    "CREATE INDEX IF NOT EXISTS idx_findings_review ON findings(review_id, position)",
    "CREATE INDEX IF NOT EXISTS idx_findings_severity ON findings(severity)",
    "CREATE INDEX IF NOT EXISTS idx_rejected_review ON rejected_findings(review_id, position)",
    "CREATE INDEX IF NOT EXISTS idx_quality_review ON quality_decisions(review_id, position)",
    "CREATE INDEX IF NOT EXISTS idx_chunks_review ON review_chunks(review_id, position)",
    "CREATE INDEX IF NOT EXISTS idx_benchmark_runs_started ON benchmark_runs(started_at DESC)",
    "CREATE INDEX IF NOT EXISTS idx_benchmark_runs_status ON benchmark_runs(status)",
    "CREATE INDEX IF NOT EXISTS idx_benchmark_cases_run ON benchmark_cases(run_id, position)",
)


@dataclass(frozen=True)
class Migration:
    """One ordered, versioned schema change."""

    version: int
    name: str
    statements: tuple[str, ...]


MIGRATIONS: tuple[Migration, ...] = (
    Migration(version=1, name="initial_schema", statements=INITIAL_SCHEMA_STATEMENTS),
)
