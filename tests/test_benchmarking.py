"""Phase 6 historical bug benchmark tests.

Covers benchmark models, strict review-input/ground-truth separation, dataset
loading and validation, deterministic repository generation, runner behavior,
failure isolation, leakage prevention, matching, metrics, JSON storage and
configuration. No live Ollama server is used; pipeline integration tests use
a scripted structured generator and leave the reviewguard engine intact.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from pydantic import ValidationError

from reviewguard import __version__
from reviewguard.agents.schemas import (
    Certainty,
    FinalReview,
    FindingCategory,
    LineSide,
    ReviewFinding,
    ReviewStatus,
    Severity,
)
from reviewguard.benchmarking import (
    METRIC_FORMULAS,
    METRIC_LIMITATIONS,
    BenchmarkCase,
    BenchmarkCaseStatus,
    BenchmarkDatasetError,
    BenchmarkGroundTruth,
    BenchmarkResultStoreError,
    BenchmarkReviewInput,
    BenchmarkRun,
    BenchmarkRunStatus,
    BenchmarkRunnerError,
    JsonBenchmarkResultStore,
    MatchingConfig,
    aggregate_metrics,
    build_case_result,
    calculate_case_metrics,
    compute_metrics,
    dataset_fingerprint,
    load_dataset,
    match_findings,
    resolve_cases,
    run_benchmark,
    run_summary_lines,
    text_similarity,
)
from reviewguard.benchmarking.models import MatchDecision, MatchingResult
from reviewguard.benchmarking.repository_builder import (
    BuiltHistory,
    build_local_history_repo,
)
from reviewguard.config import (
    DEFAULT_BENCHMARK_DATASET_PATH,
    DEFAULT_BENCHMARK_RESULTS_DIR,
    PROJECT_ROOT,
    Settings,
    load_settings,
)
from reviewguard.integrations.git_manager import LocalGitRepository
from reviewguard.integrations.repository import compare_commits
from tests.agent_test_helpers import (
    ScriptedStructuredLLM,
    finding_dict,
    make_comparison,
)
from tests.test_git_manager import GIT_EXE

DATASET_PATH = PROJECT_ROOT / "benchmarks" / "datasets" / "local_bug_benchmark.json"
BUILD_SCRIPT = PROJECT_ROOT / "benchmarks" / "build_local_benchmark_repo.py"

SIMPLE_DIFF = """diff --git a/mod.py b/mod.py
new file mode 100644
--- /dev/null
+++ b/mod.py
@@ -0,0 +1,4 @@
+def f(a, b):
+    x = a / b
+    return x
+print("hi")
"""

BASE_SETTINGS = Settings(
    app_env="testing",
    log_level="INFO",
    log_dir=Path(tempfile.gettempdir()) / "rg-benchmark-test-logs",
    ollama_host="http://localhost:11434",
    ollama_model="test-model",
    ollama_timeout=5.0,
    github_token="",
)


def temp_settings(tmp: Path, **overrides) -> Settings:
    return replace(
        BASE_SETTINGS,
        log_dir=tmp / "logs",
        benchmark_results_dir=tmp / "results",
        **overrides,
    )


def target_finding(
    *,
    fid: str = "F-01",
    file_path: str = "mod.py",
    line: int = 2,
    category: FindingCategory = FindingCategory.ERROR_HANDLING,
    title: str = "Division by zero error handling missing",
    description: str = "divide by b without checking whether b is zero causes division by zero",
    evidence: str = "return a / b",
    severity: Severity = Severity.HIGH,
    confidence: float = 0.8,
    certainty: Certainty = Certainty.CONFIRMED,
    source: str = "error-handling-review",
) -> ReviewFinding:
    return ReviewFinding(
        id=fid,
        category=category,
        title=title,
        description=description,
        file_path=file_path,
        line=line,
        side=LineSide.TARGET,
        base_line=None,
        target_line=line,
        severity=severity,
        confidence=confidence,
        certainty=certainty,
        code_evidence=evidence,
        recommended_fix="Check the denominator before dividing.",
        source_agent=source,
        source_chunk=1,
    )


def ground_truth(
    *,
    file_path: str = "mod.py",
    category: FindingCategory = FindingCategory.ERROR_HANDLING,
    severity: Severity = Severity.HIGH,
    line_start: int = 2,
    line_end: int = 2,
    explanation: str = (
        "Division by zero error handling is missing: the code divides by b "
        "without checking whether b is zero."
    ),
    matching: MatchingConfig | None = None,
    fix_commit: str = "f" * 40,
) -> BenchmarkGroundTruth:
    return BenchmarkGroundTruth(
        fix_commit=fix_commit,
        file_path=file_path,
        category=category,
        severity=severity,
        line_start=line_start,
        line_end=line_end,
        explanation=explanation,
        matching=matching,
    )


def complete_review(
    *,
    findings: list[ReviewFinding] | None = None,
    model: str = "test-model",
    base_sha: str = "a" * 40,
    target_sha: str = "b" * 40,
) -> FinalReview:
    return FinalReview(
        summary="The five-agent review finished.",
        findings=list(findings or []),
        key_risks=[],
        recommendations=[],
        complete=True,
        empty_diff=False,
        review_status=ReviewStatus.COMPLETE,
        model=model,
        base_sha=base_sha,
        target_sha=target_sha,
        duration_seconds=0.01,
    )


def fake_dataset_payload(*, disabled: tuple[str, ...] = ()) -> dict:
    """A three-case dataset whose repository need not exist for injected review_fn tests."""
    cases = []
    specs = (
        ("case-a", "1" * 40, "2" * 40, "3" * 40),
        ("case-b", "11" * 20, "12" * 20, "13" * 20),
        ("case-c", "21" * 20, "22" * 20, "23" * 20),
    )
    for case_id, base, target, fix in specs:
        cases.append(
            {
                "id": case_id,
                "name": f"Case {case_id}",
                "description": "Synthetic case for runner tests.",
                "enabled": case_id not in disabled,
                "review_input": {
                    "repository": "does-not-need-to-exist-for-injected-review",
                    "base_commit": base,
                    "target_commit": target,
                },
                "ground_truth": {
                    "fix_commit": fix,
                    "file_path": "mod.py",
                    "category": "Error Handling",
                    "severity": "high",
                    "line_start": 2,
                    "line_end": 2,
                    "explanation": (
                        "Division by zero error handling is missing: divides without "
                        "checking whether the denominator is zero."
                    ),
                    "matching": {
                        "line_tolerance": 1,
                        "min_text_similarity": 0.1,
                        "require_category_match": True,
                        "category_compatibility": {},
                    },
                },
            }
        )
    return {
        "schema_version": 1,
        "dataset_id": "fake-runner-dataset",
        "name": "Fake Runner Dataset",
        "description": "Used with dependency-injected review functions.",
        "cases": cases,
    }


def write_dataset(tmp: Path, payload: dict, name: str = "dataset.json") -> Path:
    path = tmp / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def injectable_review_fn(
    calls: list[BenchmarkReviewInput],
    *,
    fail_target: str | None = None,
    incomplete: bool = False,
    empty: bool = False,
    findings_for_target: dict[str, list[ReviewFinding]] | None = None,
):
    comparison = make_comparison(SIMPLE_DIFF)

    def review_fn(review_input: BenchmarkReviewInput, *, settings, model, llm):
        calls.append(review_input)
        if fail_target is not None and review_input.target_commit == fail_target:
            raise RuntimeError("simulated review failure")
        findings = list((findings_for_target or {}).get(review_input.target_commit, []))
        if empty:
            base = complete_review(findings=[], model=model or "test-model")
            return (
                base.model_copy(
                    update={
                        "summary": "No changes.",
                        "empty_diff": True,
                        "review_status": ReviewStatus.EMPTY,
                    }
                ),
                comparison,
            )
        if incomplete:
            base = complete_review(findings=findings, model=model or "test-model")
            return (
                base.model_copy(
                    update={
                        "summary": "INCOMPLETE REVIEW - security-review failed.",
                        "complete": False,
                        "review_status": ReviewStatus.PARTIAL,
                        "failed_agents": ["security-review"],
                        "limitations": ["Review is incomplete: security-review failed."],
                    }
                ),
                comparison,
            )
        return complete_review(findings=findings, model=model or "test-model"), comparison

    return review_fn


def perfect_benchmark_llm(review_input: BenchmarkReviewInput):
    """Return five scripted agent answers matching each of the three benchmark bugs."""
    if review_input.target_commit.startswith("18cb091"):
        spec = (
            "calculator.py",
            2,
            "Error Handling",
            "Missing division-by-zero error handling in divide()",
            "divide() does not handle division by zero: it divides a by b without checking whether b is zero.",
            "Check b == 0 before dividing.",
            "return a / b",
            "high",
        )
    elif review_input.target_commit.startswith("098f227"):
        spec = (
            "shell_runner.py",
            5,
            "Security",
            "Unsafe shell command construction with os.system",
            "run_shell() concatenates user input into an os.system command, allowing shell command injection.",
            "Use subprocess.run with an argument list and shell=False.",
            'return os.system("echo " + user_input)',
            "high",
        )
    else:
        spec = (
            "pagination.py",
            3,
            "Bugs",
            "Off-by-one indexing bug in page_items",
            "page_items() slices items[start:end + 1], which includes one extra item past the requested page size.",
            "Use end as the slice bound.",
            "return items[start:end + 1]",
            "medium",
        )
    path, line, category, title, description, fix, evidence, severity = spec
    finding = finding_dict(
        file_path=path,
        line=line,
        category=category,
        severity=severity,
        confidence=0.85,
        certainty="confirmed",
        title=title,
        description=description,
        code_evidence=evidence,
        recommended_fix=fix,
    )
    risks = [finding] if category == "Bugs" else []
    security = [finding] if category == "Security" else []
    errors = [finding] if category == "Error Handling" else []
    return ScriptedStructuredLLM(
        [
            {
                "purpose": "Adds a new helper function.",
                "file_summaries": [
                    {"file_path": path, "change_type": "added", "summary": "Adds a helper."}
                ],
                "important_changes": ["Adds helper"],
                "risk_findings": risks,
            },
            {"findings": security, "notes": ""},
            {"findings": errors, "notes": ""},
            {"findings": [], "notes": ""},
            {
                "summary": "Adds a helper function.",
                "key_risks": [],
                "recommendations": [],
                "assessments": [],
            },
        ]
    )


def minimal_run(run_id: str, started_at: str, *, complete: bool = True) -> BenchmarkRun:
    return BenchmarkRun(
        run_id=run_id,
        dataset_id="ds",
        dataset_name="Dataset",
        dataset_fingerprint="a" * 64,
        model="test-model",
        status=BenchmarkRunStatus.COMPLETE if complete else BenchmarkRunStatus.INCOMPLETE,
        complete=complete,
        metrics=compute_metrics(1, 0, 0, 1),
        started_at=started_at,
        completed_at=started_at,
        duration_seconds=0.5,
    )


# ---------------------------------------------------------------------------
# Models, strict separation, dataset loading and configuration
# ---------------------------------------------------------------------------
class BenchmarkModelTests(unittest.TestCase):
    def test_review_input_has_only_three_fields_and_forbids_extra(self) -> None:
        self.assertEqual(
            set(BenchmarkReviewInput.model_fields),
            {"repository", "base_commit", "target_commit"},
        )
        payload = {
            "repository": "repo",
            "base_commit": "A" * 40,
            "target_commit": "b" * 40,
        }
        review_input = BenchmarkReviewInput.model_validate(payload)
        self.assertEqual(review_input.base_commit, "a" * 40)
        dumped = review_input.model_dump_json()
        self.assertNotIn("fix_commit", dumped)
        self.assertNotIn("ground_truth", dumped)
        self.assertNotIn("explanation", dumped)
        for forbidden in ("fix_commit", "ground_truth", "explanation", "line_start"):
            with self.subTest(forbidden=forbidden):
                with self.assertRaises(ValidationError):
                    BenchmarkReviewInput.model_validate({**payload, forbidden: "x"})

    def test_invalid_commit_shas_are_rejected(self) -> None:
        for field in ("base_commit", "target_commit"):
            for bad in ("abc", "z" * 40, "a" * 39, "a" * 41, ""):
                with self.subTest(field=field, bad=bad):
                    data = {
                        "repository": "repo",
                        "base_commit": "a" * 40,
                        "target_commit": "b" * 40,
                    }
                    data[field] = bad
                    with self.assertRaises(ValidationError):
                        BenchmarkReviewInput.model_validate(data)

    def test_ground_truth_validates_sha_range_and_extra_fields(self) -> None:
        truth = ground_truth()
        self.assertIsNone(truth.matching)
        with self.assertRaises(ValidationError):
            ground_truth(line_start=5, line_end=2)
        with self.assertRaises(ValidationError):
            BenchmarkGroundTruth.model_validate(
                {**truth.model_dump(mode="json"), "fix_commit": "not-a-sha"}
            )
        with self.assertRaises(ValidationError):
            BenchmarkGroundTruth.model_validate(
                {**truth.model_dump(mode="json"), "unexpected": "value"}
            )

    def test_case_rejects_same_base_target_or_fix_matching_reviewed_commits(self) -> None:
        base = "a" * 40
        target = "b" * 40
        fix = "c" * 40
        common = {
            "id": "case-1",
            "name": "Case",
            "review_input": {
                "repository": "repo",
                "base_commit": base,
                "target_commit": target,
            },
            "ground_truth": {
                **ground_truth(fix_commit=fix).model_dump(mode="json"),
            },
        }
        case = BenchmarkCase.model_validate(common)
        self.assertEqual(case.id, "case-1")

        same_commits = {
            **common,
            "review_input": {**common["review_input"], "target_commit": base},
        }
        with self.assertRaises(ValidationError):
            BenchmarkCase.model_validate(same_commits)

        for duplicate_fix in (base, target):
            with self.subTest(duplicate_fix=duplicate_fix):
                bad = {
                    **common,
                    "ground_truth": {
                        **common["ground_truth"],
                        "fix_commit": duplicate_fix,
                    },
                }
                with self.assertRaises(ValidationError):
                    BenchmarkCase.model_validate(bad)

    def test_dataset_rejects_duplicate_case_ids(self) -> None:
        payload = fake_dataset_payload()
        payload["cases"][1]["id"] = payload["cases"][0]["id"]
        with self.assertRaises(ValidationError):
            from reviewguard.benchmarking import BenchmarkDataset

            BenchmarkDataset.model_validate(payload)


class DatasetLoaderTests(unittest.TestCase):
    def test_actual_dataset_loads_with_three_historical_bug_cases(self) -> None:
        loaded = load_dataset(DATASET_PATH)
        dataset = loaded.dataset
        self.assertEqual(dataset.schema_version, 1)
        self.assertEqual(dataset.dataset_id, "local-history-benchmark")
        self.assertGreaterEqual(len(dataset.cases), 3)
        self.assertEqual(len(loaded.fingerprint), 64)
        by_id = {case.id: case for case in dataset.cases}
        self.assertEqual(
            set(by_id),
            {"division-by-zero", "unsafe-shell-command", "off-by-one-indexing"},
        )
        expected = {
            "division-by-zero": ("calculator.py", "Error Handling"),
            "unsafe-shell-command": ("shell_runner.py", "Security"),
            "off-by-one-indexing": ("pagination.py", "Bugs"),
        }
        for case_id, (file_path, category) in expected.items():
            case = by_id[case_id]
            self.assertEqual(case.ground_truth.file_path, file_path)
            self.assertEqual(case.ground_truth.category.value, category)
            self.assertTrue(case.enabled)
            self.assertNotEqual(case.ground_truth.fix_commit, case.review_input.target_commit)
        self.assertEqual(
            len({case.ground_truth.fix_commit for case in dataset.cases}), len(dataset.cases)
        )
        self.assertEqual(
            len({case.review_input.target_commit for case in dataset.cases}), len(dataset.cases)
        )

    def test_fingerprint_is_deterministic_and_changes_with_content(self) -> None:
        loaded = load_dataset(DATASET_PATH)
        self.assertEqual(dataset_fingerprint(loaded.dataset), loaded.fingerprint)
        changed = loaded.dataset.model_copy(update={"description": "Changed description."})
        self.assertNotEqual(dataset_fingerprint(changed), loaded.fingerprint)
        # Key order in the source JSON does not affect the canonical fingerprint.
        raw = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
        reordered = dict(reversed(list(raw.items())))
        with tempfile.TemporaryDirectory() as tmp:
            path = write_dataset(Path(tmp), reordered)
            self.assertEqual(load_dataset(path).fingerprint, loaded.fingerprint)

    def test_review_input_resolves_relative_repository_path_and_stays_leak_free(self) -> None:
        loaded = load_dataset(DATASET_PATH)
        case = loaded.cases(["division-by-zero"])[0]
        resolved = loaded.review_input(case)
        expected_repo = (loaded.path.parent / case.review_input.repository).resolve()
        self.assertEqual(Path(resolved.repository), expected_repo)
        self.assertEqual(set(resolved.model_dump()), {"repository", "base_commit", "target_commit"})
        self.assertEqual(resolved.base_commit, case.review_input.base_commit)
        self.assertEqual(resolved.target_commit, case.review_input.target_commit)
        # Ground truth fields are absent from the review input object.
        self.assertFalse(hasattr(resolved, "ground_truth"))
        self.assertNotIn(case.ground_truth.fix_commit, resolved.model_dump_json())
        self.assertNotIn(case.ground_truth.explanation, resolved.model_dump_json())

    def test_dataset_loading_errors_are_clear(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(BenchmarkDatasetError):
                load_dataset(root / "missing.json")
            malformed = root / "malformed.json"
            malformed.write_text("{not json", encoding="utf-8")
            with self.assertRaises(BenchmarkDatasetError):
                load_dataset(malformed)
            array_root = root / "array.json"
            array_root.write_text("[]", encoding="utf-8")
            with self.assertRaises(BenchmarkDatasetError):
                load_dataset(array_root)
            invalid = root / "invalid.json"
            invalid.write_text(json.dumps({"dataset_id": "x"}), encoding="utf-8")
            with self.assertRaises(BenchmarkDatasetError):
                load_dataset(invalid)

    def test_case_selection_helpers(self) -> None:
        loaded = load_dataset(DATASET_PATH)
        enabled = loaded.cases()
        self.assertEqual(len(enabled), 3)
        selected = loaded.cases(["off-by-one-indexing", "division-by-zero"])
        self.assertEqual([case.id for case in selected], ["division-by-zero", "off-by-one-indexing"])
        with self.assertRaises(BenchmarkDatasetError):
            loaded.cases(["does-not-exist"])

    def test_benchmark_configuration_defaults_and_environment(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            settings = load_settings(env_file=None)
        self.assertEqual(
            settings.benchmark_dataset_path, PROJECT_ROOT / DEFAULT_BENCHMARK_DATASET_PATH
        )
        self.assertEqual(
            settings.benchmark_results_dir, PROJECT_ROOT / DEFAULT_BENCHMARK_RESULTS_DIR
        )
        with mock.patch.dict(
            os.environ,
            {
                "BENCHMARK_DATASET_PATH": "custom/dataset.json",
                "BENCHMARK_RESULTS_DIR": str(Path("D:/rg-tmp/custom-results")),
            },
            clear=True,
        ):
            settings = load_settings(env_file=None)
        self.assertEqual(settings.benchmark_dataset_path, PROJECT_ROOT / "custom" / "dataset.json")
        self.assertEqual(settings.benchmark_results_dir, Path("D:/rg-tmp/custom-results"))


# ---------------------------------------------------------------------------
# Deterministic repository builder
# ---------------------------------------------------------------------------
@unittest.skipUnless(GIT_EXE, "git must be installed to run these tests")
class RepositoryBuilderTests(unittest.TestCase):
    def test_repository_history_is_deterministic_and_matches_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = build_local_history_repo(root / "first")
            second = build_local_history_repo(root / "second")
            self.assertEqual(first, second)
            self.assertIsInstance(first, BuiltHistory)

            loaded = load_dataset(DATASET_PATH)
            mapping = {
                "division-by-zero": (first.div_zero_base, first.div_zero_bug, first.div_zero_fix),
                "unsafe-shell-command": (first.shell_base, first.shell_bug, first.shell_fix),
                "off-by-one-indexing": (
                    first.pagination_base,
                    first.pagination_bug,
                    first.pagination_fix,
                ),
            }
            for case in loaded.dataset.cases:
                base, target, fix = mapping[case.id]
                self.assertEqual(case.review_input.base_commit, base)
                self.assertEqual(case.review_input.target_commit, target)
                self.assertEqual(case.ground_truth.fix_commit, fix)

            source = LocalGitRepository(root / "first")
            self.assertEqual(source.get_parents(first.div_zero_fix), [first.div_zero_bug])
            self.assertEqual(source.get_parents(first.shell_fix), [first.shell_bug])
            self.assertEqual(source.get_parents(first.pagination_fix), [first.pagination_bug])
            comparison = compare_commits(source, first.div_zero_base, first.div_zero_bug)
            self.assertEqual(comparison.base.sha, first.div_zero_base)
            self.assertEqual(comparison.target.sha, first.div_zero_bug)
            self.assertEqual([item.path for item in comparison.analysis.files], ["calculator.py"])

    def test_existing_destination_requires_force_and_rebuild_is_identical(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            first = build_local_history_repo(repo)
            with self.assertRaises(FileExistsError):
                build_local_history_repo(repo)
            second = build_local_history_repo(repo, force=True)
            self.assertEqual(first, second)

    def test_builder_script_builds_and_verifies_dataset(self) -> None:
        import subprocess
        import sys

        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp) / "built_repo"
            result = subprocess.run(
                [
                    sys.executable,
                    str(BUILD_SCRIPT),
                    "--destination",
                    str(destination),
                    "--force",
                ],
                cwd=str(PROJECT_ROOT),
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr or result.stdout)
            self.assertIn("Dataset SHAs verified", result.stdout)
            self.assertTrue((destination / ".git").is_dir())


# ---------------------------------------------------------------------------
# Matcher
# ---------------------------------------------------------------------------
class MatcherTests(unittest.TestCase):
    def test_exact_match_has_transparent_explanation(self) -> None:
        truth = ground_truth(matching=MatchingConfig(line_tolerance=0, min_text_similarity=0.1))
        finding = target_finding()
        result = match_findings([finding], [truth])
        self.assertEqual(len(result.matches), 1)
        self.assertEqual(len(result.unmatched_predictions), 0)
        self.assertEqual(len(result.unmatched_ground_truth), 0)
        decision = result.matches[0]
        self.assertTrue(decision.matched)
        self.assertEqual(decision.predicted_id, "F-01")
        self.assertEqual(decision.predicted_file, "mod.py")
        self.assertEqual(decision.predicted_line, 2)
        self.assertEqual(decision.ground_truth_index, 0)
        self.assertEqual(decision.ground_truth_category, "Error Handling")
        self.assertEqual(decision.line_distance, 0)
        self.assertGreater(decision.text_similarity, 0.1)
        self.assertIn("matched mod.py:2 to ground truth 0", decision.reason)
        self.assertIn("per-ground-truth matching rules", decision.reason)

    def test_line_tolerance_is_configurable_per_ground_truth(self) -> None:
        finding = target_finding(line=3)
        strict = ground_truth(matching=MatchingConfig(line_tolerance=0))
        result = match_findings([finding], [strict])
        self.assertEqual(result.matches, [])
        self.assertEqual(len(result.unmatched_predictions), 1)
        self.assertIn("line 3 is 1 line(s) from expected range 2-2", result.unmatched_predictions[0].reason)
        self.assertIn("tolerance 0", result.unmatched_predictions[0].reason)

        tolerant = ground_truth(matching=MatchingConfig(line_tolerance=1, min_text_similarity=0.05))
        result = match_findings([finding], [tolerant])
        self.assertEqual(len(result.matches), 1)
        self.assertEqual(result.matches[0].line_distance, 1)

    def test_default_config_is_used_when_ground_truth_has_no_rules(self) -> None:
        finding = target_finding(line=3)
        truth = ground_truth(matching=None)
        strict_default = MatchingConfig(line_tolerance=0)
        self.assertEqual(match_findings([finding], [truth], default_config=strict_default).matches, [])
        loose_default = MatchingConfig(line_tolerance=2)
        result = match_findings([finding], [truth], default_config=loose_default)
        self.assertEqual(len(result.matches), 1)
        self.assertIn("default matching rules", result.matches[0].reason)
        # Explicit per-ground-truth rules override the default.
        per_truth = ground_truth(matching=MatchingConfig(line_tolerance=0))
        self.assertEqual(
            match_findings([finding], [per_truth], default_config=loose_default).matches, []
        )

    def test_category_mismatch_and_category_compatibility(self) -> None:
        truth = ground_truth(
            matching=MatchingConfig(
                line_tolerance=1,
                min_text_similarity=0.05,
                require_category_match=True,
                category_compatibility={"Error Handling": ["Bugs"]},
            )
        )
        missing_tests = target_finding(category=FindingCategory.MISSING_TESTS)
        result = match_findings([missing_tests], [truth])
        self.assertEqual(result.matches, [])
        self.assertIn("category mismatch", result.unmatched_predictions[0].reason)

        as_bug = target_finding(fid="F-02", category=FindingCategory.BUGS)
        result = match_findings([as_bug], [truth])
        self.assertEqual(len(result.matches), 1)
        self.assertEqual(result.matches[0].predicted_category, "Bugs")

        no_category_rule = ground_truth(
            matching=MatchingConfig(
                line_tolerance=1, min_text_similarity=0.05, require_category_match=False
            )
        )
        result = match_findings([missing_tests], [no_category_rule])
        self.assertEqual(len(result.matches), 1)

    def test_file_line_and_text_mismatches_are_explained(self) -> None:
        truth = ground_truth(matching=MatchingConfig(line_tolerance=0, min_text_similarity=0.2))
        wrong_file = target_finding(fid="F-01", file_path="other.py")
        result = match_findings([wrong_file], [truth])
        self.assertEqual(result.matches, [])
        self.assertIn("file mismatch", result.unmatched_predictions[0].reason)

        unrelated_text = target_finding(
            fid="F-02",
            title="Formatting nit",
            description="Rename the variable for readability.",
            evidence="return a / b",
        )
        result = match_findings([unrelated_text], [truth])
        self.assertEqual(result.matches, [])
        self.assertIn("text similarity", result.unmatched_predictions[0].reason)
        self.assertEqual(len(result.unmatched_ground_truth), 1)
        self.assertIn("no prediction satisfied the matching rules", result.unmatched_ground_truth[0].reason)

    def test_path_normalisation_is_case_and_prefix_insensitive_for_matching(self) -> None:
        truth = ground_truth(matching=MatchingConfig(line_tolerance=0, min_text_similarity=0.05))
        finding = target_finding(file_path="./MOD.PY")
        result = match_findings([finding], [truth])
        self.assertEqual(len(result.matches), 1)

    def test_one_to_one_matching_and_duplicate_predictions(self) -> None:
        truth = ground_truth(matching=MatchingConfig(line_tolerance=1, min_text_similarity=0.05))
        first = target_finding(fid="F-01", line=2)
        duplicate = target_finding(fid="F-02", line=2)
        result = match_findings([first, duplicate], [truth])
        self.assertEqual(len(result.matches), 1)
        self.assertEqual(result.matches[0].predicted_id, "F-01")
        self.assertEqual(len(result.unmatched_predictions), 1)
        self.assertEqual(result.unmatched_predictions[0].predicted_id, "F-02")
        self.assertEqual(result.duplicate_predictions, 1)
        self.assertIn("duplicate prediction", result.unmatched_predictions[0].reason)
        self.assertEqual(sum(1 for item in result.matches if item.predicted_id == "F-01"), 1)

    def test_two_unmatched_duplicate_predictions_count_only_extra_copies(self) -> None:
        truth = ground_truth(
            file_path="other.py",
            matching=MatchingConfig(line_tolerance=0, min_text_similarity=0.05),
        )
        result = match_findings(
            [target_finding(fid="F-01"), target_finding(fid="F-02")], [truth]
        )
        self.assertEqual(len(result.matches), 0)
        self.assertEqual(len(result.unmatched_predictions), 2)
        self.assertEqual(result.duplicate_predictions, 1)
        self.assertNotIn("duplicate prediction", result.unmatched_predictions[0].reason)
        self.assertIn("duplicate prediction", result.unmatched_predictions[1].reason)

    def test_multiple_predictions_choose_best_and_leave_unmatched_ground_truth(self) -> None:
        truths = [
            ground_truth(matching=MatchingConfig(line_tolerance=0, min_text_similarity=0.05)),
            ground_truth(
                file_path="second.py",
                line_start=5,
                line_end=5,
                matching=MatchingConfig(line_tolerance=0, min_text_similarity=0.05),
                fix_commit="e" * 40,
            ),
        ]
        exact = target_finding(fid="F-01", line=2)
        close = target_finding(fid="F-02", line=2, title="division zero handling", description="zero b check")
        result = match_findings([close, exact], truths)
        self.assertEqual(len(result.matches), 1)
        self.assertEqual(len(result.unmatched_predictions), 1)
        self.assertEqual(len(result.unmatched_ground_truth), 1)
        self.assertEqual(result.unmatched_ground_truth[0].ground_truth_index, 1)
        self.assertIn("second.py:5-5", result.unmatched_ground_truth[0].reason)
        # Both predictions point at ground truth 0, so the selected one is the
        # higher-scoring/better-ranked prediction, and the other is an FP.
        self.assertEqual(result.matches[0].ground_truth_index, 0)

    def test_no_predictions_yields_false_negative_explanation(self) -> None:
        truth = ground_truth()
        result = match_findings([], [truth])
        self.assertEqual(result.matches, [])
        self.assertEqual(len(result.unmatched_ground_truth), 1)
        decision = result.unmatched_ground_truth[0]
        self.assertFalse(decision.matched)
        self.assertEqual(decision.ground_truth_file, "mod.py")
        self.assertEqual(decision.ground_truth_category, "Error Handling")
        self.assertEqual(
            decision.reason,
            "no prediction satisfied the matching rules for ground truth mod.py:2-2",
        )

    def test_deterministic_across_repeated_calls(self) -> None:
        truths = [ground_truth()]
        predictions = [target_finding(fid="F-01"), target_finding(fid="F-02", line=3)]
        first = match_findings(predictions, truths).model_dump(mode="json")
        second = match_findings(predictions, truths).model_dump(mode="json")
        self.assertEqual(first, second)

    def test_all_five_categories_can_match(self) -> None:
        base_truth = ground_truth().model_dump()
        for category in FindingCategory:
            with self.subTest(category=category.value):
                truth = BenchmarkGroundTruth.model_validate(
                    {**base_truth, "category": category.value}
                )
                finding = target_finding(category=category)
                result = match_findings([finding], [truth])
                self.assertEqual(len(result.matches), 1, category.value)
                self.assertEqual(result.matches[0].predicted_category, category.value)
                self.assertEqual(result.matches[0].ground_truth_category, category.value)

    def test_text_similarity_is_deterministic_jaccard(self) -> None:
        self.assertEqual(text_similarity("", ""), 0.0)
        self.assertEqual(text_similarity("Zero Division", "zero division"), 1.0)
        value = text_similarity("check b run zero", "check zero code")
        self.assertGreater(value, 0.0)
        self.assertLess(value, 1.0)
        self.assertEqual(value, text_similarity("check b run zero", "check zero code"))


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
class MetricsTests(unittest.TestCase):
    def test_compute_metrics_basic_and_formulas(self) -> None:
        metrics = compute_metrics(tp=3, fp=1, fn=1, tn=4)
        self.assertEqual((metrics.tp, metrics.fp, metrics.fn, metrics.tn), (3, 1, 1, 4))
        self.assertAlmostEqual(metrics.precision, 0.75, places=6)
        self.assertAlmostEqual(metrics.recall, 0.75, places=6)
        self.assertAlmostEqual(metrics.f1, 0.75, places=6)
        self.assertAlmostEqual(metrics.fpr, 0.2, places=6)
        self.assertEqual(metrics.formulas, METRIC_FORMULAS)
        self.assertEqual(metrics.limitations, list(METRIC_LIMITATIONS))
        self.assertTrue(any("line-level proxy" in item for item in metrics.limitations))
        self.assertTrue(any("Zero denominators" in item for item in metrics.limitations))

    def test_zero_denominator_rules(self) -> None:
        all_zero = compute_metrics(0, 0, 0, 0)
        self.assertEqual(
            (all_zero.precision, all_zero.recall, all_zero.f1, all_zero.fpr),
            (0.0, 0.0, 0.0, 0.0),
        )
        only_fn = compute_metrics(0, 0, 1, 0)
        self.assertEqual(
            (only_fn.precision, only_fn.recall, only_fn.f1, only_fn.fpr), (0.0, 0.0, 0.0, 0.0)
        )
        only_tp = compute_metrics(1, 0, 0, 0)
        self.assertEqual(
            (only_tp.precision, only_tp.recall, only_tp.f1, only_tp.fpr), (1.0, 1.0, 1.0, 0.0)
        )
        only_fp = compute_metrics(0, 1, 0, 0)
        self.assertEqual(
            (only_fp.precision, only_fp.recall, only_fp.f1, only_fp.fpr), (0.0, 0.0, 0.0, 1.0)
        )
        perfect_negative = compute_metrics(0, 0, 0, 5)
        self.assertEqual(perfect_negative.fpr, 0.0)

    def test_negative_counts_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            compute_metrics(-1, 0, 0, 0)

    def test_line_level_tn_proxy_and_flagged_lines(self) -> None:
        comparison = make_comparison(SIMPLE_DIFF)
        # Four added target lines. Ground truth line 2 is excluded from the
        # non-ground-truth eligible lines. Findings at lines 2 (TP) and 2/4:
        # line 4 is an FP and flags an eligible line, reducing TN by one.
        truth = ground_truth(line_start=2, line_end=2)
        matched = target_finding(fid="F-01", line=2)
        false_positive = target_finding(
            fid="F-02",
            line=4,
            category=FindingCategory.GENERAL_SUGGESTIONS,
            title="Print statement in module",
            description="Remove the print statement.",
            evidence='print("hi")',
        )
        matching = MatchingResult(
            matches=[
                MatchDecision(
                    matched=True,
                    ground_truth_index=0,
                    predicted_id="F-01",
                    predicted_file="mod.py",
                    predicted_line=2,
                    predicted_category="Error Handling",
                    reason="matched",
                )
            ],
            unmatched_predictions=[
                MatchDecision(
                    matched=False,
                    predicted_id="F-02",
                    predicted_file="mod.py",
                    predicted_line=4,
                    predicted_category="General Suggestions",
                    reason="no ground truth",
                )
            ],
            unmatched_ground_truth=[],
            duplicate_predictions=0,
        )
        metrics, total_lines, eligible_non_gt, flagged = calculate_case_metrics(
            matching=matching,
            findings=[matched, false_positive],
            ground_truths=[truth],
            analysis=comparison.analysis,
        )
        self.assertEqual(total_lines, 4)
        self.assertEqual(eligible_non_gt, 3)  # lines 1, 3, 4
        self.assertEqual(flagged, 1)  # line 4
        self.assertEqual((metrics.tp, metrics.fp, metrics.fn, metrics.tn), (1, 1, 0, 2))
        self.assertAlmostEqual(metrics.fpr, 1 / 3, places=6)

    def test_tn_proxy_does_not_count_unchanged_context_or_gt_lines_when_flagged(self) -> None:
        comparison = make_comparison(SIMPLE_DIFF)
        truth = ground_truth(line_start=2, line_end=2)
        # A finding on a non-ground-truth line flags it; a finding on the GT
        # line does not reduce the eligible non-GT TN pool.
        matching = MatchingResult(
            matches=[],
            unmatched_predictions=[],
            unmatched_ground_truth=[],
            duplicate_predictions=0,
        )
        findings = [
            target_finding(fid="F-01", line=2),
            target_finding(
                fid="F-02",
                line=4,
                category=FindingCategory.GENERAL_SUGGESTIONS,
                title="Print statement",
                description="Remove the print statement.",
                evidence='print("hi")',
            ),
        ]
        metrics, total, eligible_non_gt, flagged = calculate_case_metrics(
            matching=matching,
            findings=findings,
            ground_truths=[truth],
            analysis=comparison.analysis,
        )
        self.assertEqual(total, 4)
        self.assertEqual(eligible_non_gt, 3)
        self.assertEqual(flagged, 1)
        self.assertEqual(metrics.tn, 2)
        # This is deliberately a transparent proxy, not a universal FPR.
        self.assertTrue(any("proxy" in item for item in metrics.limitations))

    def test_aggregate_metrics_recalculates_from_summed_counts(self) -> None:
        first = compute_metrics(1, 0, 0, 3)
        second = compute_metrics(0, 1, 1, 1)
        aggregate = aggregate_metrics([first, second])
        self.assertEqual((aggregate.tp, aggregate.fp, aggregate.fn, aggregate.tn), (1, 1, 1, 4))
        self.assertAlmostEqual(aggregate.precision, 0.5)
        self.assertAlmostEqual(aggregate.recall, 0.5)
        self.assertAlmostEqual(aggregate.f1, 0.5)
        self.assertAlmostEqual(aggregate.fpr, 0.2)
        self.assertEqual(aggregate_metrics([]).precision, 0.0)


# ---------------------------------------------------------------------------
# Runner logic with dependency-injected review function (no git required)
# ---------------------------------------------------------------------------
class RunnerLogicTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.settings = temp_settings(self.tmp)
        self.dataset_path = write_dataset(self.tmp, fake_dataset_payload())
        self.loaded = load_dataset(self.dataset_path)

    def test_single_case_full_and_selected_execution(self) -> None:
        calls: list[BenchmarkReviewInput] = []
        run_fn = injectable_review_fn(calls)

        single = run_benchmark(
            self.loaded,
            case_id="case-b",
            settings=self.settings,
            model="fake-model",
            review_fn=run_fn,
            run_id="single-run",
        )
        self.assertEqual([item.case_id for item in single.cases], ["case-b"])
        self.assertTrue(single.complete)
        self.assertEqual(single.status, BenchmarkRunStatus.COMPLETE)
        self.assertEqual(single.completed_cases, 1)
        self.assertEqual(single.metrics.tp, 0)
        self.assertEqual(single.metrics.fn, 1)
        self.assertEqual(single.metrics.tn, 3)
        self.assertEqual(set(single.scored_case_ids), {"case-b"})
        self.assertEqual(single.config["requested_case_ids"], ["case-b"])
        self.assertEqual(len(calls), 1)
        self.assertEqual(set(calls[0].model_dump()), {"repository", "base_commit", "target_commit"})

        calls.clear()
        selected = run_benchmark(
            self.loaded,
            case_ids=["case-c", "case-a", "case-c"],
            settings=self.settings,
            review_fn=run_fn,
            run_id="selected-run",
        )
        self.assertEqual([item.case_id for item in selected.cases], ["case-c", "case-a"])
        self.assertTrue(selected.complete)
        self.assertEqual(selected.completed_cases, 2)
        self.assertEqual(selected.total_cases, 2)
        self.assertEqual(selected.metrics.fn, 2)
        self.assertEqual(selected.metrics.tn, 6)
        self.assertEqual(len(calls), 2)

        calls.clear()
        full = run_benchmark(
            self.loaded,
            settings=self.settings,
            review_fn=run_fn,
            run_id="full-run",
        )
        self.assertEqual([item.case_id for item in full.cases], ["case-a", "case-b", "case-c"])
        self.assertTrue(full.complete)
        self.assertEqual(full.completed_cases, 3)
        self.assertEqual(len(calls), 3)
        self.assertTrue((self.tmp / "results" / "full-run.json").is_file())

    def test_score_matching_finding_counts_tp_not_fn(self) -> None:
        calls: list[BenchmarkReviewInput] = []
        target = self.loaded.dataset.cases[0].review_input.target_commit
        run_fn = injectable_review_fn(
            calls,
            findings_for_target={target: [target_finding()]},
        )
        run = run_benchmark(
            self.loaded,
            case_id="case-a",
            settings=self.settings,
            review_fn=run_fn,
            run_id="matched-run",
        )
        self.assertTrue(run.complete)
        case = run.cases[0]
        self.assertEqual((case.metrics.tp, case.metrics.fp, case.metrics.fn), (1, 0, 0))
        self.assertEqual(case.metrics.tn, 3)
        self.assertAlmostEqual(case.metrics.precision, 1.0)
        self.assertAlmostEqual(case.metrics.recall, 1.0)
        self.assertEqual(case.review_status, "complete")
        self.assertIsNotNone(case.matching)
        assert case.matching is not None
        self.assertIn("matched mod.py:2 to ground truth 0", case.matching.matches[0].reason)
        self.assertEqual(case.findings[0]["id"], "F-01")

    def test_case_failure_is_isolated_and_reported_as_failed(self) -> None:
        calls: list[BenchmarkReviewInput] = []
        failing_target = self.loaded.dataset.cases[1].review_input.target_commit
        run = run_benchmark(
            self.loaded,
            settings=self.settings,
            review_fn=injectable_review_fn(calls, fail_target=failing_target),
            run_id="partial-failure-run",
        )
        self.assertFalse(run.complete)
        self.assertEqual(run.status, BenchmarkRunStatus.INCOMPLETE)
        self.assertEqual(run.completed_cases, 2)
        self.assertEqual(run.failed_cases, 1)
        self.assertEqual(run.incomplete_cases, 0)
        self.assertEqual([case.status for case in run.cases], [
            BenchmarkCaseStatus.COMPLETED,
            BenchmarkCaseStatus.FAILED,
            BenchmarkCaseStatus.COMPLETED,
        ])
        failed = run.cases[1]
        self.assertFalse(failed.complete)
        self.assertEqual(failed.error_type, "RuntimeError")
        self.assertIn("simulated review failure", failed.error_message)
        self.assertEqual(
            (failed.metrics.tp, failed.metrics.fp, failed.metrics.fn, failed.metrics.tn),
            (0, 0, 0, 0),
        )
        self.assertIsNone(failed.matching)
        # Aggregate metrics include only the two completed cases.
        self.assertEqual(run.scored_case_ids, ["case-a", "case-c"])
        self.assertEqual(run.metrics.fn, 2)
        self.assertEqual(run.metrics.tn, 6)
        self.assertEqual(len(run.errors), 1)
        self.assertIn("case-b", run.errors[0])
        self.assertTrue(any("not complete" in item for item in run.limitations))
        saved = JsonBenchmarkResultStore(self.settings.benchmark_results_dir).load(
            "partial-failure-run"
        )
        self.assertEqual(saved.cases[1].status, BenchmarkCaseStatus.FAILED)
        self.assertFalse(saved.complete)

    def test_all_cases_failed_marks_run_failed(self) -> None:
        calls: list[BenchmarkReviewInput] = []
        first_target = self.loaded.dataset.cases[0].review_input.target_commit
        second_target = self.loaded.dataset.cases[1].review_input.target_commit
        third_target = self.loaded.dataset.cases[2].review_input.target_commit

        def always_fail(review_input, *, settings, model, llm):
            calls.append(review_input)
            raise ValueError("always broken")

        run = run_benchmark(
            self.loaded,
            settings=self.settings,
            review_fn=always_fail,
            save=False,
        )
        self.assertEqual(len(calls), 3)
        self.assertEqual(run.status, BenchmarkRunStatus.FAILED)
        self.assertFalse(run.complete)
        self.assertEqual(run.failed_cases, 3)
        self.assertEqual(run.completed_cases, 0)
        self.assertEqual(run.metrics.tp + run.metrics.fp + run.metrics.fn + run.metrics.tn, 0)
        self.assertEqual(run.saved_path, "")
        self.assertTrue(first_target and second_target and third_target)

    def test_incomplete_review_is_not_treated_as_completed(self) -> None:
        calls: list[BenchmarkReviewInput] = []
        target = self.loaded.dataset.cases[0].review_input.target_commit
        run_fn = injectable_review_fn(
            calls,
            incomplete=True,
            findings_for_target={target: [target_finding()]},
        )
        run = run_benchmark(
            self.loaded,
            case_id="case-a",
            settings=self.settings,
            review_fn=run_fn,
            run_id="incomplete-review-run",
        )
        self.assertFalse(run.complete)
        self.assertEqual(run.status, BenchmarkRunStatus.INCOMPLETE)
        self.assertEqual(run.incomplete_cases, 1)
        self.assertEqual(run.completed_cases, 0)
        case = run.cases[0]
        self.assertEqual(case.status, BenchmarkCaseStatus.INCOMPLETE)
        self.assertFalse(case.complete)
        self.assertEqual(case.review_status, "partial")
        # The case's partial scores are visible, but excluded from aggregate metrics.
        self.assertEqual(case.metrics.tp, 1)
        self.assertEqual(run.metrics.tp, 0)
        self.assertEqual(run.scored_case_ids, [])
        self.assertTrue(any("incomplete" in item.lower() for item in case.limitations))
        self.assertTrue(any("not complete" in item for item in run.limitations))
        saved = JsonBenchmarkResultStore(self.settings.benchmark_results_dir).load(
            "incomplete-review-run"
        )
        self.assertFalse(saved.complete)
        self.assertEqual(saved.cases[0].status, BenchmarkCaseStatus.INCOMPLETE)

    def test_empty_diff_review_is_incomplete_not_success(self) -> None:
        run = run_benchmark(
            self.loaded,
            case_id="case-a",
            settings=self.settings,
            review_fn=injectable_review_fn([], empty=True),
            save=False,
        )
        self.assertFalse(run.complete)
        self.assertEqual(run.status, BenchmarkRunStatus.INCOMPLETE)
        case = run.cases[0]
        self.assertEqual(case.status, BenchmarkCaseStatus.INCOMPLETE)
        self.assertFalse(case.complete)
        self.assertTrue(any("empty diff" in item for item in case.limitations))

    def test_selected_disabled_case_is_skipped_and_distinct_from_failed(self) -> None:
        disabled_payload = fake_dataset_payload(disabled=("case-c",))
        loaded = load_dataset(write_dataset(self.tmp, disabled_payload, "disabled.json"))
        calls: list[BenchmarkReviewInput] = []
        run = run_benchmark(
            loaded,
            case_ids=["case-a", "case-c"],
            settings=self.settings,
            review_fn=injectable_review_fn(calls),
            run_id="skipped-run",
        )
        self.assertEqual([case.status for case in run.cases], [
            BenchmarkCaseStatus.COMPLETED,
            BenchmarkCaseStatus.SKIPPED,
        ])
        self.assertFalse(run.complete)
        self.assertEqual(run.status, BenchmarkRunStatus.INCOMPLETE)
        self.assertEqual(run.completed_cases, 1)
        self.assertEqual(run.skipped_cases, 1)
        self.assertEqual(run.failed_cases, 0)
        self.assertEqual(len(calls), 1)  # disabled case never entered the review phase
        skipped = run.cases[1]
        self.assertFalse(skipped.complete)
        self.assertIn("disabled", skipped.error_message)
        self.assertIsNone(skipped.matching)
        self.assertEqual(run.scored_case_ids, ["case-a"])
        self.assertTrue(any("skipped" in item for item in run.limitations))

        only_skipped = run_benchmark(
            loaded,
            case_id="case-c",
            settings=self.settings,
            review_fn=injectable_review_fn([]),
            save=False,
        )
        self.assertEqual(only_skipped.status, BenchmarkRunStatus.INCOMPLETE)
        self.assertFalse(only_skipped.complete)
        self.assertEqual(only_skipped.skipped_cases, 1)
        self.assertEqual(only_skipped.completed_cases, 0)

    def test_default_run_includes_only_enabled_cases(self) -> None:
        disabled_payload = fake_dataset_payload(disabled=("case-c",))
        loaded = load_dataset(write_dataset(self.tmp, disabled_payload, "disabled.json"))
        calls: list[BenchmarkReviewInput] = []
        run = run_benchmark(
            loaded,
            settings=self.settings,
            review_fn=injectable_review_fn(calls),
            save=False,
        )
        self.assertEqual([case.case_id for case in run.cases], ["case-a", "case-b"])
        self.assertEqual(len(calls), 2)
        self.assertTrue(run.complete)

    def test_invalid_selection_and_dependency_arguments(self) -> None:
        with self.assertRaises(BenchmarkDatasetError):
            run_benchmark(self.loaded, case_ids=["unknown"], settings=self.settings, save=False)
        with self.assertRaises(BenchmarkRunnerError):
            run_benchmark(self.loaded, case_ids=[], settings=self.settings, save=False)
        with self.assertRaises(BenchmarkRunnerError):
            run_benchmark(
                self.loaded,
                case_id="case-a",
                case_ids=["case-a"],
                settings=self.settings,
                save=False,
            )
        with self.assertRaises(BenchmarkRunnerError):
            run_benchmark(
                self.loaded,
                case_id="case-a",
                settings=self.settings,
                llm=object(),
                llm_factory=lambda review_input: None,
                save=False,
            )
        with self.assertRaises(BenchmarkRunnerError):
            run_benchmark(
                self.loaded,
                case_id="case-a",
                settings=self.settings,
                review_fn=injectable_review_fn([]),
                run_id="bad/run",
                save=False,
            )
        self.assertEqual(
            [case.id for case in resolve_cases(self.loaded, case_ids=["case-b", "case-a"])],
            ["case-b", "case-a"],
        )

    def test_persistence_failure_does_not_change_review_success(self) -> None:
        class FailingStore(JsonBenchmarkResultStore):
            def save(self, run: BenchmarkRun) -> Path:
                raise BenchmarkResultStoreError("disk full")

        store = FailingStore(self.tmp / "results")
        run = run_benchmark(
            self.loaded,
            case_id="case-a",
            settings=self.settings,
            review_fn=injectable_review_fn([]),
            store=store,
            run_id="persistence-failure-run",
        )
        self.assertTrue(run.complete)
        self.assertEqual(run.status, BenchmarkRunStatus.COMPLETE)
        self.assertEqual(run.completed_cases, 1)
        self.assertEqual(run.saved_path, "")
        self.assertIn("disk full", run.persistence_error)
        self.assertEqual(run.errors, [])

    def test_reproducibility_metadata_and_no_secret_leakage_into_result(self) -> None:
        secret = "ghp_super_secret_token_value_1234567890"
        settings = replace(self.settings, github_token=secret)
        run = run_benchmark(
            self.loaded,
            case_id="case-a",
            settings=settings,
            model="meta-model",
            review_fn=injectable_review_fn([]),
            run_id="metadata-run",
        )
        self.assertEqual(run.model, "meta-model")
        self.assertEqual(run.dataset_id, "fake-runner-dataset")
        self.assertEqual(run.dataset_fingerprint, self.loaded.fingerprint)
        self.assertEqual(run.reproducibility["run_id"], "metadata-run")
        self.assertEqual(run.reproducibility["dataset_fingerprint"], self.loaded.fingerprint)
        self.assertEqual(run.reproducibility["app_version"], __version__)
        self.assertEqual(run.reproducibility["model"], "meta-model")
        self.assertIn("python_version", run.reproducibility)
        self.assertIn("platform", run.reproducibility)
        self.assertIn("git_version", run.reproducibility)
        self.assertIn("review_settings", run.reproducibility)
        self.assertIn("matching_default", run.reproducibility)
        self.assertEqual(run.config["requested_case_ids"], ["case-a"])
        self.assertEqual(run.config["executed_case_ids"], ["case-a"])
        self.assertEqual(run.config["scored_case_ids"], ["case-a"])
        self.assertNotIn("github_token", run.config)
        self.assertNotIn("github_token", run.reproducibility)
        self.assertNotIn(secret, run.model_dump_json())
        self.assertEqual(run.reproducibility["started_at"], run.started_at)
        self.assertEqual(run.reproducibility["completed_at"], run.completed_at)
        self.assertTrue(run.started_at.endswith("+00:00"))
        self.assertTrue((self.tmp / "results" / "metadata-run.json").is_file())

    def test_run_summary_lines_warn_for_incomplete_runs(self) -> None:
        complete = minimal_run("complete-run", "2026-01-01T00:00:00+00:00", complete=True)
        incomplete = minimal_run("incomplete-run", "2026-01-01T00:00:00+00:00", complete=False)
        complete_lines = "\n".join(run_summary_lines(complete))
        incomplete_lines = "\n".join(run_summary_lines(incomplete))
        self.assertIn("Status: COMPLETE", complete_lines)
        self.assertNotIn("WARNING", complete_lines)
        self.assertIn("Status: INCOMPLETE", incomplete_lines)
        self.assertIn("not complete", incomplete_lines)
        self.assertIn("WARNING", incomplete_lines)

    def test_build_case_result_uses_ground_truth_only_for_scoring(self) -> None:
        case = self.loaded.dataset.cases[0]
        comparison = make_comparison(SIMPLE_DIFF)
        review = complete_review(findings=[target_finding()])
        result = build_case_result(case, review, comparison, model="fake-model")
        self.assertEqual(result.status, BenchmarkCaseStatus.COMPLETED)
        self.assertTrue(result.complete)
        self.assertEqual(result.fix_commit, case.ground_truth.fix_commit)
        self.assertEqual(result.ground_truth_file, case.ground_truth.file_path)
        self.assertEqual(result.ground_truth_category, case.ground_truth.category.value)
        self.assertEqual(result.metrics.tp, 1)
        self.assertEqual(result.metrics.tn, 3)


# ---------------------------------------------------------------------------
# JSON result store
# ---------------------------------------------------------------------------
class ResultStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.store = JsonBenchmarkResultStore(Path(self._tmp.name) / "results")

    def test_save_load_list_latest_export(self) -> None:
        older = minimal_run("run-older", "2026-01-01T10:00:00+00:00")
        newer = minimal_run("run-newer", "2026-01-02T10:00:00+00:00")
        older_path = self.store.save(older)
        newer_path = self.store.save(newer)
        self.assertTrue(older_path.is_file())
        self.assertTrue(newer_path.is_file())
        self.assertEqual(self.store.result_path("run-older"), older_path)
        self.assertEqual(self.store.export_path("run-older"), older_path)
        self.assertIsNone(self.store.export_path("missing"))
        self.assertEqual(self.store.load("run-older").model_dump(), older.model_dump())
        listed = self.store.list_runs()
        self.assertEqual([run.run_id for run in listed], ["run-newer", "run-older"])
        self.assertEqual(self.store.latest().run_id, "run-newer")
        exported = self.store.export_text(older)
        self.assertTrue(exported.endswith("\n"))
        self.assertEqual(json.loads(exported)["run_id"], "run-older")

    def test_save_is_atomic_and_skips_corrupt_files_on_list(self) -> None:
        self.store.save(minimal_run("valid-run", "2026-01-01T10:00:00+00:00"))
        bad = self.store.results_dir / "broken-run.json"
        bad.write_text("{not valid json", encoding="utf-8")
        with self.assertLogs("reviewguard.benchmarking.result_store", level="WARNING"):
            runs = self.store.list_runs()
        self.assertEqual([run.run_id for run in runs], ["valid-run"])
        self.assertEqual(list(self.store.results_dir.glob("*.tmp")), [])

    def test_invalid_run_ids_and_missing_run_errors(self) -> None:
        for bad_id in ("../escape", "a/b", "a\\b", ""):
            with self.subTest(bad_id=bad_id):
                with self.assertRaises(BenchmarkResultStoreError):
                    self.store.result_path(bad_id)
                with self.assertRaises(BenchmarkResultStoreError):
                    self.store.load(bad_id)
        with self.assertRaises(BenchmarkResultStoreError):
            self.store.load("missing-run")
        self.assertEqual(self.store.list_runs(), [])


# ---------------------------------------------------------------------------
# Real five-agent pipeline + mocked LLM + deterministic Git repository
# ---------------------------------------------------------------------------
@unittest.skipUnless(GIT_EXE, "git must be installed to run these tests")
class RunnerDefaultPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name)
        cls.repo = cls.root / "repo"
        cls.built = build_local_history_repo(cls.repo)
        payload = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
        mapping = {
            "division-by-zero": (cls.built.div_zero_base, cls.built.div_zero_bug, cls.built.div_zero_fix),
            "unsafe-shell-command": (cls.built.shell_base, cls.built.shell_bug, cls.built.shell_fix),
            "off-by-one-indexing": (
                cls.built.pagination_base,
                cls.built.pagination_bug,
                cls.built.pagination_fix,
            ),
        }
        for item in payload["cases"]:
            base, target, fix = mapping[item["id"]]
            item["review_input"]["repository"] = str(cls.repo)
            item["review_input"]["base_commit"] = base
            item["review_input"]["target_commit"] = target
            item["ground_truth"]["fix_commit"] = fix
        cls.payload = payload
        cls.dataset_path = cls.root / "dataset.json"
        cls.dataset_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        cls.loaded = load_dataset(cls.dataset_path)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def setUp(self) -> None:
        self._test_tmp = tempfile.TemporaryDirectory(dir=str(self.root))
        self.addCleanup(self._test_tmp.cleanup)
        self.tmp = Path(self._test_tmp.name)
        self.settings = temp_settings(self.tmp)

    def test_full_dataset_runs_existing_five_agent_pipeline_with_mocked_llm(self) -> None:
        created: list[ScriptedStructuredLLM] = []

        def factory(review_input: BenchmarkReviewInput):
            llm = perfect_benchmark_llm(review_input)
            created.append(llm)
            return llm

        run = run_benchmark(
            self.loaded,
            settings=self.settings,
            model="test-model",
            llm_factory=factory,
            run_id="bench-full-perfect",
        )
        self.assertTrue(run.complete)
        self.assertEqual(run.status, BenchmarkRunStatus.COMPLETE)
        self.assertEqual(run.completed_cases, 3)
        self.assertEqual(run.total_cases, 3)
        self.assertEqual(run.incomplete_cases, 0)
        self.assertEqual(run.failed_cases, 0)
        self.assertEqual(run.skipped_cases, 0)
        self.assertEqual(len(created), 3)
        self.assertEqual([len(llm.calls) for llm in created], [5, 5, 5])
        agent_names = [
            "change-understanding",
            "security-review",
            "error-handling-review",
            "test-coverage-review",
            "final-review",
        ]
        for llm in created:
            self.assertEqual([call["agent_name"] for call in llm.calls], agent_names)

        self.assertEqual(
            (run.metrics.tp, run.metrics.fp, run.metrics.fn, run.metrics.tn),
            (3, 0, 0, 7),
        )
        self.assertAlmostEqual(run.metrics.precision, 1.0)
        self.assertAlmostEqual(run.metrics.recall, 1.0)
        self.assertAlmostEqual(run.metrics.f1, 1.0)
        self.assertAlmostEqual(run.metrics.fpr, 0.0)
        self.assertEqual(run.scored_case_ids, ["division-by-zero", "unsafe-shell-command", "off-by-one-indexing"])
        for case in run.cases:
            self.assertEqual(case.status, BenchmarkCaseStatus.COMPLETED)
            self.assertTrue(case.complete)
            self.assertEqual(case.review_status, "complete")
            self.assertEqual(case.metrics.tp, 1)
            self.assertEqual(case.metrics.fp, 0)
            self.assertEqual(case.metrics.fn, 0)
            self.assertIsNotNone(case.matching)
            assert case.matching is not None
            self.assertEqual(len(case.matching.matches), 1)
            self.assertIn("matched", case.matching.matches[0].reason)
            self.assertEqual(len(case.findings), 1)
        self.assertEqual(
            [case.metrics.tn for case in run.cases],
            [1, 4, 2],
        )
        self.assertEqual(len(run.saved_path) > 0, True)
        saved = JsonBenchmarkResultStore(self.settings.benchmark_results_dir).load(
            "bench-full-perfect"
        )
        self.assertTrue(saved.complete)
        self.assertEqual(saved.metrics.model_dump(), run.metrics.model_dump())

    def test_fixing_commit_and_ground_truth_never_enter_prompts_or_review_input(self) -> None:
        marker = "SECRET_GROUND_TRUTH_EXPLANATION_MARKER_7f3a"
        payload = json.loads(json.dumps(self.payload))
        first = payload["cases"][0]
        first["description"] = "SECRET_CASE_DESCRIPTION_MARKER_91b2"
        first["ground_truth"]["explanation"] = (
            first["ground_truth"]["explanation"] + " " + marker
        )
        dataset_path = write_dataset(self.tmp, payload, "leakage_dataset.json")
        loaded = load_dataset(dataset_path)

        created: list[ScriptedStructuredLLM] = []
        received_inputs: list[BenchmarkReviewInput] = []

        def factory(review_input: BenchmarkReviewInput):
            received_inputs.append(review_input)
            llm = perfect_benchmark_llm(review_input)
            created.append(llm)
            return llm

        run = run_benchmark(
            loaded,
            case_id="division-by-zero",
            settings=self.settings,
            model="leak-test-model",
            llm_factory=factory,
            run_id="leakage-run",
        )
        self.assertTrue(run.complete)
        self.assertEqual(len(received_inputs), 1)
        review_input = received_inputs[0]
        self.assertEqual(
            set(review_input.model_dump()),
            {"repository", "base_commit", "target_commit"},
        )
        self.assertEqual(review_input.base_commit, self.built.div_zero_base)
        self.assertEqual(review_input.target_commit, self.built.div_zero_bug)
        self.assertNotEqual(review_input.target_commit, self.built.div_zero_fix)

        fix_sha = self.built.div_zero_fix
        full_prompts = "\n".join(
            f"{call['system']}\n{call['prompt']}"
            for llm in created
            for call in llm.calls
        )
        self.assertTrue(full_prompts)
        # Ground-truth fields and the fixing commit (SHA, short SHA, commit
        # title and fixing diff content) must never appear in any prompt.
        self.assertNotIn(fix_sha, full_prompts)
        self.assertNotIn(fix_sha[:7], full_prompts)
        self.assertNotIn("Handle division by zero in divide", full_prompts)
        self.assertNotIn('raise ValueError("b must not be zero")', full_prompts)
        self.assertNotIn(marker, full_prompts)
        self.assertNotIn("SECRET_CASE_DESCRIPTION_MARKER_91b2", full_prompts)
        self.assertNotIn("ground_truth", full_prompts)
        self.assertNotIn("fix_commit", full_prompts)
        self.assertNotIn(fix_sha, review_input.model_dump_json())

        # Ground truth is present only after the review, in the result metadata.
        case_result = run.cases[0]
        self.assertEqual(case_result.fix_commit, fix_sha)
        self.assertIn(marker, case_result.ground_truth_explanation)
        self.assertEqual(case_result.metrics.tp, 1)

    def test_real_pipeline_failure_is_isolated(self) -> None:
        created: list[ScriptedStructuredLLM] = []

        def factory(review_input: BenchmarkReviewInput):
            if review_input.target_commit == self.built.shell_bug:
                llm = perfect_benchmark_llm(review_input)
                created.append(llm)
                return llm
            raise RuntimeError("factory failed for this case")

        run = run_benchmark(
            self.loaded,
            case_ids=["division-by-zero", "unsafe-shell-command"],
            settings=self.settings,
            model="test-model",
            llm_factory=factory,
            save=False,
        )
        self.assertFalse(run.complete)
        self.assertEqual(run.status, BenchmarkRunStatus.INCOMPLETE)
        self.assertEqual([case.status for case in run.cases], [
            BenchmarkCaseStatus.FAILED,
            BenchmarkCaseStatus.COMPLETED,
        ])
        self.assertEqual(run.completed_cases, 1)
        self.assertEqual(run.failed_cases, 1)
        self.assertEqual(run.scored_case_ids, ["unsafe-shell-command"])
        self.assertEqual(run.cases[1].metrics.tp, 1)
        self.assertEqual(run.cases[0].error_type, "RuntimeError")
        self.assertEqual(len(created), 1)


if __name__ == "__main__":
    unittest.main()
