"""Phase 7 storage tests: schema, migrations, transactions, persistence, validation."""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

from reviewguard.agents.graph import run_review
from reviewguard.agents.schemas import (
    AgentError,
    AgentRun,
    AgentStatus,
    ChangeUnderstanding,
    ChunkLineRange,
    ChunkRun,
    ChunkStatus,
    FileSummary,
    FinalReview,
    LineSide,
    QualityAction,
    QualityDecision,
    RejectedFinding,
    ReviewFinding,
    ReviewStatus,
)
from reviewguard.benchmarking.models import (
    BenchmarkCaseResult,
    BenchmarkCaseStatus,
    BenchmarkMetrics,
    BenchmarkRun,
    BenchmarkRunStatus,
)
from reviewguard.benchmarking.runner import _persist_benchmark_sqlite
from reviewguard.config import PROJECT_ROOT, Settings
from reviewguard.integrations.repository import CommitInfo
from reviewguard.storage import (
    ALL_TABLES,
    SCHEMA_VERSION,
    BenchmarkRepository,
    Database,
    DatabaseUnavailableError,
    ReviewRepository,
    SettingsRepository,
    StorageValidationError,
    get_dashboard_stats,
)
from tests.agent_test_helpers import (
    ScriptedStructuredLLM,
    make_comparison,
    understanding_response,
)
from tests.test_agent_pipeline import default_reader, pipeline_llm
from tests.test_benchmarking import minimal_run


def make_settings(tmp: Path, *, database_path: Path | None = None, **overrides) -> Settings:
    values = {
        "app_env": "testing",
        "log_level": "INFO",
        "log_dir": tmp / "logs",
        "ollama_host": "http://localhost:11434",
        "ollama_model": "test-model",
        "ollama_timeout": 5.0,
        "ollama_review_timeout": 30.0,
        "benchmark_dataset_path": PROJECT_ROOT / "benchmarks" / "datasets" / "local_bug_benchmark.json",
        "benchmark_results_dir": tmp / "benchmark-results",
        "database_path": database_path if database_path is not None else tmp / "reviewguard.db",
    }
    values.update(overrides)
    return Settings(**values)


def make_finding(
    finding_id: str = "F-01",
    *,
    title: str = "Regulated finding",
    severity: str = "high",
    category: str = "Security",
) -> ReviewFinding:
    return ReviewFinding(
        id=finding_id,
        category=category,
        title=title,
        description="Description of the issue.",
        file_path="app.py",
        line=5,
        side="target",
        base_line=None,
        target_line=5,
        severity=severity,
        confidence=0.9,
        certainty="confirmed",
        code_evidence="return os.system(command)",
        recommended_fix="Use subprocess.run with an argument list.",
        source_agent="security-review",
        source_chunk=1,
    )


def make_review(
    *,
    status: ReviewStatus = ReviewStatus.COMPLETE,
    complete: bool = True,
    empty_diff: bool = False,
    findings: list[ReviewFinding] | None = None,
    summary: str = "Review summary.",
    model: str = "test-model",
) -> FinalReview:
    findings = [make_finding()] if findings is None else findings
    return FinalReview(
        summary=summary,
        findings=findings,
        understanding=ChangeUnderstanding(
            purpose="Explain the change.",
            file_summaries=[FileSummary(file_path="app.py", change_type="modified", summary="Changes.")],
            important_changes=["Change implemented"],
        ),
        category_counts={"Security": len(findings)},
        key_risks=["Shell command risk"],
        recommendations=["Use subprocess"],
        duplicates_removed=1,
        rejected_findings=2,
        quality_rejected_findings=1,
        trimmed_findings=0,
        quality_decisions=[
            QualityDecision(
                title="Regulated finding",
                file_path="app.py",
                line=5,
                category="Security",
                source_agent="security-review",
                chunk_index=1,
                stage="quality",
                action=QualityAction.ACCEPTED,
                original_value="confidence=0.9",
                adjusted_value="confidence=0.9",
                explanation="Kept with verified evidence.",
                field="confidence",
                kept_location="app.py:5",
            )
        ],
        inspected_test_files=["tests/test_app.py"],
        test_inspection_complete=True,
        limitations=["Local model limitations."],
        agent_runs=[
            AgentRun(agent="change-understanding", status=AgentStatus.COMPLETED, duration_seconds=0.1),
            AgentRun(agent="security-review", status=AgentStatus.COMPLETED, duration_seconds=0.2, detail="1 finding"),
        ],
        errors=[AgentError(agent="security-review", error_type="ExampleError", message="Example detail")]
        if status == ReviewStatus.FAILED
        else [],
        failed_agents=["security-review"] if status in (ReviewStatus.FAILED, ReviewStatus.PARTIAL) else [],
        skipped_agents=["final-review"] if status == ReviewStatus.PARTIAL else [],
        complete=complete,
        empty_diff=empty_diff,
        review_status=status,
        chunks=[
            ChunkRun(
                index=1,
                status=ChunkStatus.COMPLETED,
                attempts=1,
                files=["app.py"],
                line_ranges=[ChunkLineRange(file_path="app.py", side=LineSide.TARGET, start_line=1, end_line=5)],
                char_count=123,
                detail="Chunk reviewed.",
                agent_runs=[AgentRun(agent="security-review", status=AgentStatus.COMPLETED, duration_seconds=0.2)],
                finding_count=len(findings),
                duration_seconds=0.2,
            )
        ],
        rejected_details=[
            RejectedFinding(
                title="Invalid finding",
                file_path="app.py",
                line=99,
                category="Security",
                stage="evidence-validation",
                reason="Evidence does not match the diff.",
                source_agent="security-review",
                chunk_index=1,
            )
        ],
        model=model,
        base_sha="a" * 40,
        target_sha="b" * 40,
        duration_seconds=1.25,
    )


def make_case(case_id: str = "case-ok") -> BenchmarkCaseResult:
    return BenchmarkCaseResult(
        case_id=case_id,
        name="Example case",
        description="Example description",
        status=BenchmarkCaseStatus.COMPLETED,
        complete=True,
        repository="repo",
        base_commit="a" * 40,
        evaluated_commit="b" * 40,
        fix_commit="c" * 40,
        model="test-model",
        metrics=BenchmarkMetrics(tp=1, fp=0, fn=0, tn=1, precision=1.0, recall=1.0, f1=1.0, fpr=0.0),
        findings=[{"id": "F-01", "title": "Bug", "file_path": "mod.py", "line": 2}],
        review_status="complete",
        review_summary="Found one issue.",
        ground_truth_file="mod.py",
        ground_truth_line_start=2,
        ground_truth_line_end=2,
        ground_truth_category="Error Handling",
        ground_truth_severity="high",
        ground_truth_explanation="Ground truth explanation.",
        changed_lines_total=2,
        eligible_non_ground_truth_lines=0,
        flagged_eligible_lines=0,
        started_at="2026-12-19T10:00:00+00:00",
        completed_at="2026-12-19T10:00:01+00:00",
        duration_seconds=0.5,
    )


def make_benchmark_run(
    run_id: str = "bench-run-1",
    started_at: str = "2026-12-19T10:00:00+00:00",
    *,
    complete: bool = True,
    cases: list[BenchmarkCaseResult] | None = None,
) -> BenchmarkRun:
    cases = [make_case()] if cases is None else cases
    metrics = BenchmarkMetrics(tp=1, fp=0, fn=0, tn=1, precision=1.0, recall=1.0, f1=1.0, fpr=0.0)
    return BenchmarkRun(
        run_id=run_id,
        dataset_id="ds",
        dataset_name="Dataset",
        dataset_fingerprint="a" * 64,
        dataset_path="dataset.json",
        model="test-model",
        status=BenchmarkRunStatus.COMPLETE if complete else BenchmarkRunStatus.INCOMPLETE,
        complete=complete,
        metrics=metrics,
        scored_case_ids=[case.case_id for case in cases] if complete else [],
        cases=cases,
        config={"model": "test-model"},
        reproducibility={"app_version": "0.7.0"},
        errors=[] if complete else ["case failed"],
        limitations=["Benchmark limitations."],
        started_at=started_at,
        completed_at=started_at,
        duration_seconds=1.0,
    )


class StorageSchemaAndMigrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.db_path = self.tmp / "test.db"
        self.database = Database(self.db_path)
        self.addCleanup(self.database.close)

    def test_schema_creates_all_tables_indexes_foreign_keys_and_migration_tracking(self) -> None:
        self.database.initialize()
        tables = set(self.database.table_names())
        for table in ALL_TABLES:
            self.assertIn(table, tables)
        self.assertIn("schema_migrations", tables)

        with self.database.read() as connection:
            rows = connection.execute(
                "SELECT version, name FROM schema_migrations ORDER BY version"
            ).fetchall()
            self.assertEqual([(row["version"], row["name"]) for row in rows], [(1, "initial_schema")])
            self.assertEqual(connection.execute("PRAGMA foreign_keys").fetchone()[0], 1)
            fk_rows = connection.execute("PRAGMA foreign_key_list(findings)").fetchall()
            self.assertTrue(any(row["table"] == "reviews" and row["on_delete"] == "CASCADE" for row in fk_rows))
            for child in ("rejected_findings", "quality_decisions", "agent_runs", "review_chunks"):
                fk_rows = connection.execute(f"PRAGMA foreign_key_list({child})").fetchall()
                self.assertTrue(
                    any(row["table"] == "reviews" and row["on_delete"] == "CASCADE" for row in fk_rows),
                    child,
                )
            fk_rows = connection.execute("PRAGMA foreign_key_list(benchmark_cases)").fetchall()
            self.assertTrue(
                any(row["table"] == "benchmark_runs" and row["on_delete"] == "CASCADE" for row in fk_rows)
            )
            indexes = {
                row["name"]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='index' AND name NOT LIKE 'sqlite_%'"
                ).fetchall()
            }
            self.assertIn("idx_reviews_status", indexes)
            self.assertIn("idx_benchmark_runs_status", indexes)
            self.assertIn("idx_findings_review", indexes)

        self.assertEqual(SCHEMA_VERSION, 1)
        # Initializing again is idempotent and does not duplicate migration rows.
        self.database.initialize()
        with self.database.read() as connection:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM schema_migrations").fetchone()[0], 1)

    def test_missing_tables_are_repaired_on_initialize(self) -> None:
        self.database.initialize()
        with self.database.transaction() as connection:
            connection.execute("DROP TABLE findings")
        self.assertNotIn("findings", self.database.table_names())
        fresh = Database(self.db_path)
        self.addCleanup(fresh.close)
        fresh.initialize()
        self.assertIn("findings", fresh.table_names())

    def test_transaction_rolls_back_on_error(self) -> None:
        self.database.initialize()
        repo = SettingsRepository(self.database)
        with self.assertRaises(RuntimeError):
            with self.database.transaction() as connection:
                connection.execute(
                    "INSERT INTO app_settings (setting_key, setting_value, updated_at) VALUES (?, ?, ?)",
                    ("ollama_model", "partial-model", "2026-01-01T00:00:00+00:00"),
                )
                raise RuntimeError("simulated failure")
        self.assertEqual(repo.get_all(), {})

        with self.assertRaises(DatabaseUnavailableError):
            with self.database.transaction() as connection:
                connection.execute(
                    "INSERT INTO findings (review_id, position, finding_id, category, title, description, "
                    "file_path, line, side, severity, confidence, certainty, code_evidence, "
                    "recommended_fix, source_agent) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    ("missing", 0, "F-01", "Security", "t", "d", "a.py", 1, "target", "high", 0.5, "potential", "", "", ""),
                )
        with self.database.read() as connection:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM findings").fetchone()[0], 0)

    def test_invalid_directory_and_corrupt_database_paths_are_handled(self) -> None:
        directory = self.tmp / "database-is-a-directory"
        directory.mkdir()
        with self.assertRaises(DatabaseUnavailableError):
            Database(directory).initialize()

        parent_file = self.tmp / "not-a-directory"
        parent_file.write_text("x", encoding="utf-8")
        with self.assertRaises(DatabaseUnavailableError):
            Database(parent_file / "db.sqlite").initialize()

        with self.assertRaises(DatabaseUnavailableError):
            Database("").initialize()

        corrupt = self.tmp / "corrupt.db"
        corrupt.write_bytes(b"this is definitely not an SQLite database" * 5)
        with self.assertRaises(DatabaseUnavailableError):
            Database(corrupt).initialize()


class ReviewRepositoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.settings = make_settings(self.tmp)
        self.database = Database(self.settings.database_path)
        self.addCleanup(self.database.close)
        self.repo = ReviewRepository(self.database)
        self.comparison = make_comparison()

    def test_review_crud_round_trip_and_cascade_delete(self) -> None:
        review = make_review()
        record = self.repo.save_review(
            self.comparison,
            review,
            settings=self.settings,
            repository_info=None,
            source=type("Source", (), {"root": self.tmp / "demo-repo"})(),
        )
        self.assertTrue(record.review_id.startswith("rev-"))
        self.assertEqual(record.repository_name, "demo-repo")
        self.assertEqual(record.repository_source, "local")
        self.assertNotIn("github_token", record.settings)

        loaded = self.repo.get(record.review_id)
        self.assertIsNotNone(loaded)
        assert loaded is not None
        self.assertEqual(loaded.status, ReviewStatus.COMPLETE)
        self.assertTrue(loaded.complete)
        self.assertEqual(loaded.summary, review.summary)
        self.assertEqual(loaded.base_commit.sha, self.comparison.base.sha)
        self.assertEqual(loaded.target_commit.sha, self.comparison.target.sha)
        self.assertEqual(len(loaded.findings), 1)
        self.assertEqual(loaded.findings[0].id, "F-01")
        self.assertEqual(loaded.findings[0].line, 5)
        self.assertEqual(len(loaded.rejected_details), 1)
        self.assertEqual(loaded.rejected_details[0].stage, "evidence-validation")
        self.assertEqual(len(loaded.quality_decisions), 1)
        self.assertEqual(loaded.quality_decisions[0].action, QualityAction.ACCEPTED)
        self.assertEqual(len(loaded.agent_runs), 2)
        self.assertEqual(len(loaded.chunks), 1)
        self.assertEqual(loaded.chunks[0].line_ranges[0].start_line, 1)
        self.assertEqual(loaded.understanding.purpose, "Explain the change.")
        self.assertEqual(loaded.inspected_test_files, ["tests/test_app.py"])
        self.assertEqual(loaded.limitations, ["Local model limitations."])
        self.assertEqual(loaded.errors, [])

        rebuilt = loaded.to_final_review()
        self.assertEqual(rebuilt.summary, review.summary)
        self.assertEqual(rebuilt.review_status, ReviewStatus.COMPLETE)
        self.assertEqual(len(rebuilt.findings), 1)

        items, total = self.repo.list_reviews()
        self.assertEqual(total, 1)
        self.assertEqual(items[0].review_id, record.review_id)
        self.assertEqual(items[0].finding_count, 1)
        self.assertEqual(items[0].severity_counts["high"], 1)
        self.assertEqual(self.repo.distinct_repositories(), ["demo-repo"])

        self.assertTrue(self.repo.delete(record.review_id))
        self.assertIsNone(self.repo.get(record.review_id))
        self.assertFalse(self.repo.delete(record.review_id))
        with self.database.read() as connection:
            for table in ("findings", "rejected_findings", "quality_decisions", "agent_runs", "review_chunks"):
                self.assertEqual(
                    connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0],
                    0,
                    table,
                )

    def test_duplicate_save_is_idempotent_and_updates_children(self) -> None:
        first = self.repo.save_review(
            self.comparison, make_review(summary="First summary"), settings=self.settings
        )
        second = self.repo.save_review(
            self.comparison, make_review(summary="First summary"), settings=self.settings
        )
        self.assertEqual(first.review_id, second.review_id)
        self.assertEqual(first.created_at, second.created_at)
        items, total = self.repo.list_reviews()
        self.assertEqual(total, 1)
        self.assertEqual(len(items), 1)
        with self.database.read() as connection:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM findings").fetchone()[0], 1)

        changed_review = make_review(
            summary="Updated summary",
            findings=[make_finding("F-01"), make_finding("F-02", title="Second finding", severity="medium")],
        )
        updated = self.repo.save_review(self.comparison, changed_review, settings=self.settings)
        self.assertEqual(updated.review_id, first.review_id)
        items, total = self.repo.list_reviews()
        self.assertEqual(total, 1)
        loaded = self.repo.get(first.review_id)
        assert loaded is not None
        self.assertEqual(loaded.summary, "Updated summary")
        self.assertEqual([finding.id for finding in loaded.findings], ["F-01", "F-02"])

    def test_partial_failed_and_empty_statuses_are_preserved(self) -> None:
        partial = self.repo.save_review(
            self.comparison,
            make_review(status=ReviewStatus.PARTIAL, complete=False, findings=[]),
            settings=self.settings,
        )
        empty_comparison = make_comparison(
            "",
            target=CommitInfo(
                sha="c" * 40,
                title="Empty target",
                author="T",
                date="2026-01-03T00:00:00+00:00",
                message="Empty",
            ),
        )
        empty = self.repo.save_review(
            empty_comparison,
            make_review(
                status=ReviewStatus.EMPTY,
                complete=True,
                empty_diff=True,
                findings=[],
                summary="No changes.",
            ),
            settings=self.settings,
        )
        failed_comparison = make_comparison(
            "",
            target=CommitInfo(
                sha="d" * 40,
                title="Failed target",
                author="T",
                date="2026-01-04T00:00:00+00:00",
                message="Failed",
            ),
        )
        failed = self.repo.save_review(
            failed_comparison,
            make_review(status=ReviewStatus.FAILED, complete=False, findings=[]),
            settings=self.settings,
        )

        self.assertEqual(self.repo.get(partial.review_id).status, ReviewStatus.PARTIAL)
        self.assertFalse(self.repo.get(partial.review_id).complete)
        self.assertEqual(self.repo.get(empty.review_id).status, ReviewStatus.EMPTY)
        self.assertTrue(self.repo.get(empty.review_id).empty_diff)
        self.assertEqual(self.repo.get(failed.review_id).status, ReviewStatus.FAILED)
        self.assertEqual(self.repo.get(failed.review_id).errors[0].error_type, "ExampleError")

        stats = get_dashboard_stats(self.database)
        self.assertEqual(stats.total_reviews, 3)
        self.assertEqual(stats.partial_reviews, 1)
        self.assertEqual(stats.failed_reviews, 1)
        self.assertEqual(stats.empty_reviews, 1)
        self.assertEqual(stats.completed_reviews, 0)

        filtered, total = self.repo.list_reviews(status="failed")
        self.assertEqual(total, 1)
        self.assertEqual(filtered[0].review_id, failed.review_id)

    def test_validation_rejects_bad_data_before_writing(self) -> None:
        bad_review = make_review().model_copy(update={"duration_seconds": -1.0})
        with self.assertRaises(StorageValidationError):
            self.repo.save_review(self.comparison, bad_review, settings=self.settings)
        self.assertEqual(self.repo.list_reviews()[1], 0)

        with self.assertRaises(StorageValidationError):
            self.repo.get("../escape")
        with self.assertRaises(StorageValidationError):
            self.repo.list_reviews(sort_by="drop table reviews")
        with self.assertRaises(StorageValidationError):
            self.repo.list_reviews(status="unknown-status")
        with self.assertRaises(StorageValidationError):
            self.repo.list_reviews(limit=-1)

        record = self.repo.build_record(self.comparison, make_review(), settings=self.settings)
        bad_record = record.model_copy(update={"review_id": "../bad"})
        with self.assertRaises(StorageValidationError):
            self.repo.save_record(bad_record)

    def test_list_search_filter_sort_and_pagination(self) -> None:
        comparison_two = make_comparison(
            "",
            base=CommitInfo(
                sha="e" * 40,
                title="Another base",
                author="T",
                date="2026-01-05T00:00:00+00:00",
                message="B",
            ),
            target=CommitInfo(
                sha="f" * 40,
                title="Another target",
                author="T",
                date="2026-01-06T00:00:00+00:00",
                message="T",
            ),
        )
        first = self.repo.save_review(
            self.comparison,
            make_review(summary="Contains searchable-token", findings=[]),
            settings=self.settings,
            source=type("Source", (), {"root": self.tmp / "alpha-repo"})(),
            started_at="2026-01-01T10:00:00+00:00",
            completed_at="2026-01-01T10:00:05+00:00",
        )
        second = self.repo.save_review(
            comparison_two,
            make_review(summary="Other summary", findings=[make_finding()]),
            settings=self.settings,
            source=type("Source", (), {"root": self.tmp / "beta-repo"})(),
            started_at="2026-02-01T10:00:00+00:00",
            completed_at="2026-02-01T10:00:06+00:00",
        )

        self.assertEqual(self.repo.list_reviews(search="searchable-token")[1], 1)
        self.assertEqual(self.repo.list_reviews(search="Regulated finding")[1], 1)
        self.assertEqual(self.repo.list_reviews(repository="beta-repo")[1], 1)
        self.assertEqual(self.repo.list_reviews(date_from="2026-01-15T00:00:00+00:00")[1], 1)
        self.assertEqual(self.repo.list_reviews(date_to="2026-01-15T00:00:00+00:00")[1], 1)
        self.assertEqual(
            self.repo.list_reviews(status="all", repository="All repositories")[1], 2
        )

        newest, _ = self.repo.list_reviews(sort_by="started_at", descending=True)
        self.assertEqual([item.review_id for item in newest], [second.review_id, first.review_id])
        oldest, _ = self.repo.list_reviews(sort_by="started_at", descending=False)
        self.assertEqual([item.review_id for item in oldest], [first.review_id, second.review_id])

        page_one, total = self.repo.list_reviews(sort_by="started_at", descending=True, limit=1, offset=0)
        page_two, _ = self.repo.list_reviews(sort_by="started_at", descending=True, limit=1, offset=1)
        self.assertEqual(total, 2)
        self.assertEqual(page_one[0].review_id, second.review_id)
        self.assertEqual(page_two[0].review_id, first.review_id)


class BenchmarkAndSettingsRepositoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.settings = make_settings(self.tmp)
        self.database = Database(self.settings.database_path)
        self.addCleanup(self.database.close)
        self.repo = BenchmarkRepository(self.database)

    def test_benchmark_save_is_idempotent_preserves_cases_and_cascades(self) -> None:
        run = make_benchmark_run()
        self.repo.save(run)
        self.repo.save(run)
        self.assertEqual(len(self.repo.list_runs()), 1)
        loaded = self.repo.get(run.run_id)
        assert loaded is not None
        self.assertEqual(loaded.status, BenchmarkRunStatus.COMPLETE)
        self.assertTrue(loaded.complete)
        self.assertEqual(loaded.metrics.tp, 1)
        self.assertEqual(len(loaded.cases), 1)
        self.assertEqual(loaded.cases[0].case_id, "case-ok")
        self.assertEqual(loaded.cases[0].metrics.f1, 1.0)
        self.assertEqual(loaded.cases[0].findings[0]["title"], "Bug")
        self.assertEqual(loaded.cases[0].ground_truth_file, "mod.py")
        self.assertEqual(loaded.config, {"model": "test-model"})

        with self.database.read() as connection:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM benchmark_cases").fetchone()[0], 1)
        self.assertTrue(self.repo.delete(run.run_id))
        with self.database.read() as connection:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM benchmark_cases").fetchone()[0], 0)

    def test_benchmark_history_order_previous_run_and_metric_history(self) -> None:
        first = make_benchmark_run("run-first", "2026-12-19T10:00:00+00:00")
        second = make_benchmark_run(
            "run-second",
            "2026-12-19T11:00:00+00:00",
            cases=[make_case("case-other"), make_case("case-extra")],
        )
        self.repo.save(first)
        self.repo.save(second)
        runs = self.repo.list_runs()
        self.assertEqual([run.run_id for run in runs], ["run-second", "run-first"])
        self.assertEqual(self.repo.latest().run_id, "run-second")
        self.assertEqual(self.repo.previous_run(second).run_id, "run-first")
        self.assertEqual(
            [run.run_id for run in self.repo.metric_history(dataset_id="ds", model="test-model")],
            ["run-second", "run-first"],
        )
        self.assertEqual(self.repo.metric_history(dataset_id="other"), [])
        self.assertEqual(self.repo.get("missing-run"), None)

    def test_benchmark_validation_and_failed_persistence_status(self) -> None:
        bad = make_benchmark_run().model_copy(update={"run_id": "../bad"})
        with self.assertRaises(StorageValidationError):
            self.repo.save(bad)
        duplicate_case = make_benchmark_run(cases=[make_case("dup"), make_case("dup")])
        with self.assertRaises(StorageValidationError):
            self.repo.save(duplicate_case)
        self.assertEqual(self.repo.list_runs(), [])

        failed_run = make_benchmark_run("failed-run", complete=False)
        failed_run.status = BenchmarkRunStatus.FAILED
        saved = self.repo.save(failed_run)
        self.assertEqual(saved.status, BenchmarkRunStatus.FAILED)
        self.assertFalse(saved.complete)
        stats = get_dashboard_stats(self.database)
        self.assertEqual(stats.failed_benchmarks, 1)

        # The runner-side persistence wrapper never raises or changes the run.
        broken_settings = make_settings(self.tmp, database_path=self.tmp / "missing-parent-file")
        (self.tmp / "missing-parent-file").write_text("file blocks folder", encoding="utf-8")
        _persist_benchmark_sqlite(failed_run, broken_settings)
        self.assertFalse(failed_run.database_saved)
        self.assertIn("DatabaseUnavailableError", failed_run.database_error)
        self.assertEqual(failed_run.status, BenchmarkRunStatus.FAILED)

    def test_settings_repository_rejects_secrets_and_persists_safe_values(self) -> None:
        repo = SettingsRepository(self.database)
        with self.assertRaises(StorageValidationError):
            repo.set_many({"github_token": "secret-value"})
        with self.assertRaises(StorageValidationError):
            repo.set_many({"token": "secret-value"})

        repo.set_many({"ollama_model": "new-model", "review_chunk_chars": "8000"})
        self.assertEqual(
            repo.get_all(),
            {"ollama_model": "new-model", "review_chunk_chars": "8000"},
        )
        self.assertEqual(repo.get("ollama_model"), "new-model")
        repo.set_many({"ollama_model": "newer-model"})
        self.assertEqual(repo.get("ollama_model"), "newer-model")
        self.assertTrue(repo.delete("ollama_model"))
        self.assertIsNone(repo.get("ollama_model"))


class AutomaticReviewPersistenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.settings = make_settings(self.tmp)
        self.database = Database(self.settings.database_path)
        self.addCleanup(self.database.close)
        self.repo = ReviewRepository(self.database)

    def test_run_review_persists_complete_result_and_retry_is_idempotent(self) -> None:
        comparison = make_comparison()
        first = run_review(
            comparison,
            settings=self.settings,
            llm=pipeline_llm(),
            source=default_reader(),
            model="fake-model",
        )
        self.assertTrue(first.complete)
        self.assertTrue(first.persistence_id)
        self.assertEqual(first.persistence_error, "")

        record = self.repo.get(first.persistence_id)
        self.assertIsNotNone(record)
        assert record is not None
        self.assertEqual(record.status, ReviewStatus.COMPLETE)
        self.assertTrue(record.complete)
        self.assertEqual(record.model, "fake-model")
        self.assertEqual(len(record.findings), len(first.findings))
        self.assertEqual(len(record.agent_runs), len(first.agent_runs))
        expected_findings = len(first.findings)

        second = run_review(
            comparison,
            settings=self.settings,
            llm=pipeline_llm(),
            source=default_reader(),
            model="fake-model",
        )
        self.assertEqual(second.persistence_id, first.persistence_id)
        items, total = self.repo.list_reviews()
        self.assertEqual(total, 1)
        self.assertEqual(len(items), 1)
        with self.database.read() as connection:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM findings").fetchone()[0], expected_findings)

    def test_run_review_persists_empty_status_without_changing_result(self) -> None:
        comparison = make_comparison(
            "",
            target=CommitInfo(
                sha="9" * 40,
                title="Empty target",
                author="T",
                date="2026-01-09T00:00:00+00:00",
                message="Empty",
            ),
        )
        review = run_review(
            comparison,
            settings=self.settings,
            llm=ScriptedStructuredLLM([]),
            source=default_reader(),
            model="fake-model",
        )
        self.assertTrue(review.empty_diff)
        self.assertEqual(review.review_status, ReviewStatus.EMPTY)
        self.assertTrue(review.persistence_id)
        record = self.repo.get(review.persistence_id)
        assert record is not None
        self.assertEqual(record.status, ReviewStatus.EMPTY)
        self.assertTrue(record.empty_diff)
        self.assertEqual(record.summary, review.summary)

    def test_persistence_failure_is_logged_and_never_changes_review_outcome(self) -> None:
        bad_path = self.tmp / "database-is-directory"
        bad_path.mkdir()
        bad_settings = make_settings(self.tmp, database_path=bad_path)
        with self.assertLogs("reviewguard.agents.graph", level="ERROR") as captured:
            review = run_review(
                make_comparison(),
                settings=bad_settings,
                llm=pipeline_llm(),
                source=default_reader(),
                model="fake-model",
            )
        self.assertTrue(review.complete)
        self.assertEqual(review.review_status, ReviewStatus.COMPLETE)
        self.assertTrue(review.findings)
        self.assertEqual(review.persistence_id, "")
        self.assertIn("DatabaseUnavailableError", review.persistence_error)
        self.assertTrue(any("Could not persist review result" in line for line in captured.output))

    def test_unavailable_database_dashboard_and_settings_queries_raise_safe_storage_errors(self) -> None:
        bad_path = self.tmp / "unavailable-dir"
        bad_path.mkdir()
        broken = Database(bad_path)
        with self.assertRaises(DatabaseUnavailableError):
            get_dashboard_stats(broken)
        with self.assertRaises(DatabaseUnavailableError):
            SettingsRepository(broken).get_all()

    def test_unused_helpers_are_valid(self) -> None:
        # Keep helper constructors covered.
        run = minimal_run("helper-run", "2026-12-19T10:00:00+00:00")
        self.assertEqual(run.model, "test-model")
        response = understanding_response()
        self.assertIn("purpose", response)
        with self.assertRaises(sqlite3.Error):
            connection = sqlite3.connect(":memory:")
            connection.execute("SELECT * FROM missing_table")
            connection.close()


if __name__ == "__main__":
    unittest.main()
