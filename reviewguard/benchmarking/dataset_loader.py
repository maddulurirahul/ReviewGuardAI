"""Deterministic benchmark dataset loader for Phase 6."""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from reviewguard.benchmarking.models import (
    BenchmarkCase,
    BenchmarkDataset,
    BenchmarkReviewInput,
)

logger = logging.getLogger(__name__)


class BenchmarkDatasetError(ValueError):
    """The benchmark dataset is missing, malformed or fails validation."""


@dataclass(frozen=True)
class LoadedBenchmarkDataset:
    """A validated dataset plus its path, fingerprint and resolved case inputs."""

    dataset: BenchmarkDataset
    path: Path
    fingerprint: str

    def cases(self, case_ids: list[str] | None = None) -> list[BenchmarkCase]:
        """Return enabled cases, optionally restricted to ``case_ids`` in order."""
        enabled = [case for case in self.dataset.cases if case.enabled]
        if case_ids is None:
            return enabled
        wanted = set(case_ids)
        unknown = wanted - {case.id for case in self.dataset.cases}
        if unknown:
            raise BenchmarkDatasetError(f"Unknown benchmark case ID(s): {', '.join(sorted(unknown))}")
        return [case for case in enabled if case.id in wanted]

    def review_input(self, case: BenchmarkCase) -> BenchmarkReviewInput:
        """Resolve the case's repository path for the runner.

        The returned object contains only the repository, base commit and
        evaluated commit. Ground truth and the fix commit stay out.
        """
        repo_text = case.review_input.repository.replace("\\", "/")
        candidate = Path(repo_text).expanduser()
        if not candidate.is_absolute():
            candidate = (self.path.parent / candidate).resolve()
        return BenchmarkReviewInput(
            repository=str(candidate),
            base_commit=case.review_input.base_commit,
            target_commit=case.review_input.target_commit,
        )


def dataset_fingerprint(dataset: BenchmarkDataset) -> str:
    """Stable SHA-256 fingerprint of the canonical validated dataset JSON."""
    canonical = json.dumps(
        dataset.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def parse_dataset(payload: dict) -> BenchmarkDataset:
    """Validate a raw JSON dictionary as a ``BenchmarkDataset``."""
    try:
        return BenchmarkDataset.model_validate(payload)
    except ValidationError as exc:
        raise BenchmarkDatasetError(f"Invalid benchmark dataset: {exc}") from exc


def load_dataset(path: str | Path) -> LoadedBenchmarkDataset:
    """Load and validate a benchmark dataset JSON file."""
    dataset_path = Path(path).expanduser()
    if not dataset_path.is_file():
        raise BenchmarkDatasetError(f"Benchmark dataset not found: {dataset_path}")
    try:
        raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BenchmarkDatasetError(f"Could not read benchmark dataset {dataset_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise BenchmarkDatasetError("Benchmark dataset root must be a JSON object.")
    dataset = parse_dataset(raw)
    fingerprint = dataset_fingerprint(dataset)
    logger.info(
        "Loaded benchmark dataset '%s' (%d case(s), fingerprint %s)",
        dataset.dataset_id,
        len(dataset.cases),
        fingerprint[:12],
    )
    return LoadedBenchmarkDataset(
        dataset=dataset,
        path=dataset_path.resolve(),
        fingerprint=fingerprint,
    )
