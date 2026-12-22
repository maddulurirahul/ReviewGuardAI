"""JSON persistence for Phase 6 benchmark runs (under benchmarks/results by default)."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from reviewguard.benchmarking.models import BenchmarkRun

logger = logging.getLogger(__name__)


class BenchmarkResultStoreError(RuntimeError):
    """A benchmark result could not be read or written."""


_SAFE_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


class JsonBenchmarkResultStore:
    """Store one JSON file per benchmark run in a directory."""

    def __init__(self, results_dir: str | Path) -> None:
        self.results_dir = Path(results_dir).expanduser()

    def _path(self, run_id: str) -> Path:
        if not _SAFE_RUN_ID.match(run_id):
            raise BenchmarkResultStoreError(f"Unsafe benchmark run ID: {run_id!r}")
        return self.results_dir / f"{run_id}.json"

    def save(self, run: BenchmarkRun) -> Path:
        """Atomically write a benchmark run JSON file and return its path."""
        try:
            self.results_dir.mkdir(parents=True, exist_ok=True)
            target = self._path(run.run_id)
            temp = target.with_suffix(".json.tmp")
            temp.write_text(self.export_text(run), encoding="utf-8")
            temp.replace(target)
            logger.info("Saved benchmark run %s to %s", run.run_id, target)
            return target
        except OSError as exc:
            raise BenchmarkResultStoreError(
                f"Could not save benchmark result {run.run_id}: {exc}"
            ) from exc

    def load(self, run_id: str) -> BenchmarkRun:
        path = self._path(run_id)
        if not path.is_file():
            raise BenchmarkResultStoreError(f"Benchmark run not found: {run_id}")
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            return BenchmarkRun.model_validate(payload)
        except (OSError, ValueError) as exc:
            raise BenchmarkResultStoreError(
                f"Could not read benchmark result {run_id}: {exc}"
            ) from exc

    def list_runs(self) -> list[BenchmarkRun]:
        """Return saved runs, newest start time first (malformed files skipped)."""
        if not self.results_dir.is_dir():
            return []
        runs: list[BenchmarkRun] = []
        for path in sorted(self.results_dir.glob("*.json")):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                runs.append(BenchmarkRun.model_validate(payload))
            except (OSError, ValueError) as exc:
                logger.warning("Skipping unreadable benchmark result %s: %s", path, exc)
        runs.sort(key=lambda item: (item.started_at, item.run_id), reverse=True)
        return runs

    def latest(self) -> BenchmarkRun | None:
        runs = self.list_runs()
        return runs[0] if runs else None

    def result_path(self, run_id: str) -> Path:
        """Return the JSON path for ``run_id`` (validating the ID)."""
        return self._path(run_id)

    def export_path(self, run_id: str) -> Path | None:
        try:
            path = self._path(run_id)
        except BenchmarkResultStoreError:
            return None
        return path if path.is_file() else None

    def export_text(self, run: BenchmarkRun) -> str:
        """Return the canonical JSON text used for persistence and export."""
        return json.dumps(run.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"
