"""Application configuration for ReviewGuard AI.

All settings are read from environment variables. A local ``.env`` file (see
``.env.example``) is loaded automatically with python-dotenv so you do not have
to type the variables every time. Real environment variables always win over
values in the ``.env`` file.

Nothing here talks to Ollama or Streamlit - this module only produces a
``Settings`` object that the rest of the app can rely on.
"""

from __future__ import annotations

import logging
import math
import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# The project root is the folder that contains this package (D:\ReviewGuardAI).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV_FILE = PROJECT_ROOT / ".env"

# Default values used when a variable is missing or invalid.
DEFAULT_APP_ENV = "development"
DEFAULT_LOG_LEVEL = "INFO"
DEFAULT_LOG_DIR = "logs"
DEFAULT_OLLAMA_HOST = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "llama3.2:1b"
DEFAULT_OLLAMA_TIMEOUT = 10.0  # seconds (status checks)
DEFAULT_OLLAMA_REVIEW_TIMEOUT = 180.0  # seconds (AI review generation; local models are slower)
DEFAULT_GITHUB_TOKEN = ""  # optional: public repositories work without a token

# Phase 4: large diff chunking and recovery
DEFAULT_REVIEW_CHUNK_CHARS = 12000
DEFAULT_REVIEW_CHUNK_OVERLAP_CHARS = 1000
DEFAULT_REVIEW_CHUNK_MAX_RETRIES = 0
DEFAULT_REVIEW_MAX_CHUNKS = 30

# Phase 5: deterministic review quality and false-positive reduction
DEFAULT_REVIEW_MIN_CONFIDENCE = 0.35
DEFAULT_REVIEW_MAX_FINDINGS = 50

# Phase 6: historical bug benchmarking (paths relative to the project root)
DEFAULT_BENCHMARK_DATASET_PATH = "benchmarks/datasets/local_bug_benchmark.json"
DEFAULT_BENCHMARK_RESULTS_DIR = "benchmarks/results"

# Phase 7: SQLite review/benchmark persistence (relative to the project root)
DEFAULT_DATABASE_PATH = "data/reviewguard.db"

VALID_LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")


@dataclass(frozen=True)
class Settings:
    """Every configurable value the app needs."""

    app_env: str
    log_level: str
    log_dir: Path
    ollama_host: str
    ollama_model: str
    ollama_timeout: float
    github_token: str = DEFAULT_GITHUB_TOKEN
    ollama_review_timeout: float = DEFAULT_OLLAMA_REVIEW_TIMEOUT
    review_chunk_chars: int = DEFAULT_REVIEW_CHUNK_CHARS
    review_chunk_overlap_chars: int = DEFAULT_REVIEW_CHUNK_OVERLAP_CHARS
    review_chunk_max_retries: int = DEFAULT_REVIEW_CHUNK_MAX_RETRIES
    review_max_chunks: int = DEFAULT_REVIEW_MAX_CHUNKS
    review_min_confidence: float = DEFAULT_REVIEW_MIN_CONFIDENCE
    review_max_findings: int = DEFAULT_REVIEW_MAX_FINDINGS
    benchmark_dataset_path: Path = PROJECT_ROOT / DEFAULT_BENCHMARK_DATASET_PATH
    benchmark_results_dir: Path = PROJECT_ROOT / DEFAULT_BENCHMARK_RESULTS_DIR
    database_path: Path | None = None

    def __post_init__(self) -> None:
        """Resolve the SQLite path while keeping direct ``Settings()`` safe.

        ``load_settings`` always supplies ``database_path``. Tests and other
        direct constructions that use ``app_env="testing"`` and omit the path
        are isolated in a temporary file instead of the project's production
        database. Normal runs default to ``<project>/data/reviewguard.db``.
        """
        if self.database_path is None:
            if str(self.app_env).strip().lower() == "testing":
                # Isolated ephemeral in-memory database for direct test settings;
                # tests that need a file-backed DB pass database_path explicitly.
                path = Path(":memory:")
            else:
                path = PROJECT_ROOT / DEFAULT_DATABASE_PATH
            object.__setattr__(self, "database_path", path)

    @property
    def log_file(self) -> Path:
        """Full path of the log file inside the log directory."""
        return self.log_dir / "reviewguard.log"


# ---------------------------------------------------------------------------
# Small helpers that read and validate one variable at a time
# ---------------------------------------------------------------------------
def _get_env(name: str) -> str | None:
    """Return a stripped environment variable, or None when it is empty."""
    value = os.getenv(name)
    if value is None:
        return None
    value = value.strip()
    return value or None


def _read_text(name: str, default: str) -> str:
    """Read a plain string variable, falling back to ``default``."""
    return _get_env(name) or default


def _read_log_level() -> str:
    """Read LOG_LEVEL and make sure it is a level Python's logging knows."""
    raw = _get_env("LOG_LEVEL")
    if raw is None:
        return DEFAULT_LOG_LEVEL
    level = raw.upper()
    if level not in VALID_LOG_LEVELS:
        logger.warning(
            "Invalid LOG_LEVEL %r. Expected one of %s. Falling back to %s.",
            raw,
            ", ".join(VALID_LOG_LEVELS),
            DEFAULT_LOG_LEVEL,
        )
        return DEFAULT_LOG_LEVEL
    return level


def _read_log_dir() -> Path:
    """Read LOG_DIR. Relative paths are resolved from the project root."""
    raw = _get_env("LOG_DIR") or DEFAULT_LOG_DIR
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def _read_ollama_host() -> str:
    """Read OLLAMA_HOST and normalise it to something like http://host:port."""
    raw = _get_env("OLLAMA_HOST") or DEFAULT_OLLAMA_HOST
    if "://" not in raw:
        raw = f"http://{raw}"  # accept "localhost:11434" as well
    return raw.rstrip("/")


def _read_ollama_timeout() -> float:
    """Read OLLAMA_TIMEOUT_SECONDS and make sure it is a positive number."""
    raw = _get_env("OLLAMA_TIMEOUT_SECONDS")
    if raw is None:
        return DEFAULT_OLLAMA_TIMEOUT
    try:
        value = float(raw)
    except ValueError:
        value = 0.0
    if not math.isfinite(value) or value <= 0:
        logger.warning(
            "Invalid OLLAMA_TIMEOUT_SECONDS %r. It must be a number greater than 0. "
            "Falling back to %s seconds.",
            raw,
            DEFAULT_OLLAMA_TIMEOUT,
        )
        return DEFAULT_OLLAMA_TIMEOUT
    return value


def _read_positive_float(name: str, default: float) -> float:
    """Read a positive number from the environment, falling back to ``default``."""
    raw = _get_env(name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError:
        value = 0.0
    if not math.isfinite(value) or value <= 0:
        logger.warning(
            "Invalid %s %r. It must be a number greater than 0. Falling back to %s seconds.",
            name,
            raw,
            default,
        )
        return default
    return value


def _read_ollama_review_timeout() -> float:
    """Read OLLAMA_REVIEW_TIMEOUT_SECONDS (used when an AI agent generates text)."""
    return _read_positive_float("OLLAMA_REVIEW_TIMEOUT_SECONDS", DEFAULT_OLLAMA_REVIEW_TIMEOUT)


def _read_non_negative_int(name: str, default: int) -> int:
    """Read a whole number >= 0, falling back to ``default`` when invalid."""
    raw = _get_env(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError:
        value = -1
    if value < 0:
        logger.warning(
            "Invalid %s %r. It must be a whole number greater than or equal to 0. Falling back to %s.",
            name,
            raw,
            default,
        )
        return default
    return value


def _read_positive_int(name: str, default: int) -> int:
    """Read a whole number >= 1, falling back to ``default`` when invalid."""
    value = _read_non_negative_int(name, default)
    if value < 1:
        logger.warning(
            "Invalid %s. It must be a whole number greater than 0. Falling back to %s.",
            name,
            default,
        )
        return default
    return value


def _read_ollama_model() -> str:
    """Read OLLAMA_MODEL, falling back to the documented default."""
    return _get_env("OLLAMA_MODEL") or DEFAULT_OLLAMA_MODEL


def _read_probability(name: str, default: float) -> float:
    """Read a number in the inclusive range [0, 1], falling back to ``default``."""
    raw = _get_env(name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError:
        value = -1.0
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        logger.warning(
            "Invalid %s %r. It must be a number between 0 and 1. Falling back to %s.",
            name,
            raw,
            default,
        )
        return default
    return value


def _read_project_path(name: str, default: str) -> Path:
    """Read a path setting; relative values are resolved from the project root."""
    raw = _get_env(name) or default
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def _read_database_path() -> Path:
    """Read REVIEWGUARD_DB_PATH (alias DATABASE_PATH), relative to project root."""
    raw = _get_env("REVIEWGUARD_DB_PATH") or _get_env("DATABASE_PATH") or DEFAULT_DATABASE_PATH
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def _read_github_token() -> str:
    """Read the optional GITHUB_TOKEN.

    Public GitHub repositories work without a token; a token only raises
    GitHub's hourly API request limit.
    """
    return _get_env("GITHUB_TOKEN") or DEFAULT_GITHUB_TOKEN


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def load_settings(env_file: Path | None = DEFAULT_ENV_FILE) -> Settings:
    """Load settings from ``.env`` (if present) and the environment.

    Args:
        env_file: Path to the ``.env`` file. Pass ``None`` to skip loading a
            file and read only the current environment variables.
    """
    if env_file is not None:
        env_path = Path(env_file)
        if env_path.is_file():
            load_dotenv(dotenv_path=env_path, override=False)
            logger.debug("Loaded environment variables from %s", env_path)
        else:
            logger.debug("No .env file at %s - using defaults and environment variables.", env_path)

    return Settings(
        app_env=_read_text("APP_ENV", DEFAULT_APP_ENV),
        log_level=_read_log_level(),
        log_dir=_read_log_dir(),
        ollama_host=_read_ollama_host(),
        ollama_model=_read_ollama_model(),
        ollama_timeout=_read_ollama_timeout(),
        github_token=_read_github_token(),
        ollama_review_timeout=_read_ollama_review_timeout(),
        review_chunk_chars=_read_positive_int("REVIEW_CHUNK_MAX_CHARS", DEFAULT_REVIEW_CHUNK_CHARS),
        review_chunk_overlap_chars=_read_non_negative_int(
            "REVIEW_CHUNK_OVERLAP_CHARS", DEFAULT_REVIEW_CHUNK_OVERLAP_CHARS
        ),
        review_chunk_max_retries=_read_non_negative_int(
            "REVIEW_CHUNK_MAX_RETRIES", DEFAULT_REVIEW_CHUNK_MAX_RETRIES
        ),
        review_max_chunks=_read_positive_int("REVIEW_MAX_CHUNKS", DEFAULT_REVIEW_MAX_CHUNKS),
        review_min_confidence=_read_probability(
            "REVIEW_MIN_CONFIDENCE", DEFAULT_REVIEW_MIN_CONFIDENCE
        ),
        review_max_findings=_read_positive_int("REVIEW_MAX_FINDINGS", DEFAULT_REVIEW_MAX_FINDINGS),
        benchmark_dataset_path=_read_project_path(
            "BENCHMARK_DATASET_PATH", DEFAULT_BENCHMARK_DATASET_PATH
        ),
        benchmark_results_dir=_read_project_path(
            "BENCHMARK_RESULTS_DIR", DEFAULT_BENCHMARK_RESULTS_DIR
        ),
        database_path=_read_database_path(),
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the settings for this process (read once, then cached)."""
    return load_settings()


def is_test_process() -> bool:
    """Return True when running inside unittest/pytest.

    Used only as a safety guard so benchmark/review calls in tests that omit an
    explicit ``settings`` object never write to the default production SQLite
    database. Tests that inspect persistence pass an explicit temporary path.
    """
    return (
        "unittest" in sys.modules
        or "pytest" in sys.modules
        or bool(os.environ.get("PYTEST_CURRENT_TEST"))
    )


def is_default_production_database(path: object) -> bool:
    """Return True when ``path`` resolves to the project's default database."""
    try:
        candidate = Path(path).expanduser().resolve()
    except (OSError, TypeError, ValueError):
        return False
    expected = (PROJECT_ROOT / DEFAULT_DATABASE_PATH).resolve()
    return candidate == expected


# ---------------------------------------------------------------------------
# Phase 7: persisted, non-secret setting overrides (SQLite app_settings)
# ---------------------------------------------------------------------------
class SettingValidationError(ValueError):
    """A mutable setting value failed validation and was not saved."""


@dataclass(frozen=True)
class SettingSpec:
    """Description of one mutable, non-secret setting that may be saved."""

    key: str
    attribute: str
    label: str
    kind: str  # "text", "int", "float", "probability"
    minimum: float | None = None
    maximum: float | None = None
    help: str = ""


MUTABLE_SETTING_SPECS: tuple[SettingSpec, ...] = (
    SettingSpec(
        key="ollama_model",
        attribute="ollama_model",
        label="Default Ollama model",
        kind="text",
        help="Any model installed in Ollama, for example llama3.2:1b.",
    ),
    SettingSpec(
        key="ollama_review_timeout_seconds",
        attribute="ollama_review_timeout",
        label="Review timeout per agent call (seconds)",
        kind="float",
        minimum=1.0,
        help="Seconds to wait for one local model generation request.",
    ),
    SettingSpec(
        key="review_chunk_chars",
        attribute="review_chunk_chars",
        label="Maximum diff characters per chunk",
        kind="int",
        minimum=1,
        help="Large diffs are split into chunks of at most this many characters.",
    ),
    SettingSpec(
        key="review_chunk_overlap_chars",
        attribute="review_chunk_overlap_chars",
        label="Chunk overlap (characters)",
        kind="int",
        minimum=0,
        help="Overlap between adjacent chunks; 0 disables overlap.",
    ),
    SettingSpec(
        key="review_chunk_max_retries",
        attribute="review_chunk_max_retries",
        label="Chunk retry attempts",
        kind="int",
        minimum=0,
        help="Extra attempts for an incomplete chunk; 0 means try once.",
    ),
    SettingSpec(
        key="review_max_chunks",
        attribute="review_max_chunks",
        label="Maximum chunks per review",
        kind="int",
        minimum=1,
        help="Additional chunks are explicitly marked skipped (review becomes partial).",
    ),
    SettingSpec(
        key="review_min_confidence",
        attribute="review_min_confidence",
        label="Minimum finding confidence (0 to 1)",
        kind="probability",
        minimum=0.0,
        maximum=1.0,
        help="Low-confidence non-Security findings are rejected with an explanation.",
    ),
    SettingSpec(
        key="review_max_findings",
        attribute="review_max_findings",
        label="Maximum accepted findings per review",
        kind="int",
        minimum=1,
        help="The most severe and most confident findings are kept beyond this cap.",
    ),
)

_MUTABLE_SPECS_BY_KEY = {spec.key: spec for spec in MUTABLE_SETTING_SPECS}


def parse_setting_override(key: str, raw: object) -> object:
    """Validate and convert one raw mutable setting value.

    Raises:
        SettingValidationError: with a readable message when invalid.
    """
    spec = _MUTABLE_SPECS_BY_KEY.get(key)
    if spec is None:
        raise SettingValidationError(f"Setting {key!r} is not a mutable setting.")
    text = str(raw).strip() if raw is not None else ""
    if spec.kind == "text":
        if not text:
            raise SettingValidationError(f"{spec.label} must not be empty.")
        if any(ord(ch) < 32 for ch in text):
            raise SettingValidationError(f"{spec.label} contains invalid control characters.")
        if len(text) > 200:
            raise SettingValidationError(f"{spec.label} must be 200 characters or shorter.")
        return text
    if spec.kind == "int":
        try:
            value = int(text, 10)
        except (TypeError, ValueError) as exc:
            raise SettingValidationError(f"{spec.label} must be a whole number.") from exc
        if spec.minimum is not None and value < spec.minimum:
            raise SettingValidationError(
                f"{spec.label} must be greater than or equal to {int(spec.minimum)}."
            )
        if spec.maximum is not None and value > spec.maximum:
            raise SettingValidationError(
                f"{spec.label} must be less than or equal to {int(spec.maximum)}."
            )
        return value
    try:
        number = float(text)
    except (TypeError, ValueError) as exc:
        raise SettingValidationError(f"{spec.label} must be a number.") from exc
    if not math.isfinite(number):
        raise SettingValidationError(f"{spec.label} must be a finite number.")
    if spec.kind == "probability":
        if not 0.0 <= number <= 1.0:
            raise SettingValidationError(f"{spec.label} must be between 0 and 1.")
    else:
        if spec.minimum is not None and number < spec.minimum:
            raise SettingValidationError(
                f"{spec.label} must be greater than or equal to {spec.minimum:g}."
            )
        if spec.maximum is not None and number > spec.maximum:
            raise SettingValidationError(
                f"{spec.label} must be less than or equal to {spec.maximum:g}."
            )
    return number


def validate_setting_overrides(overrides: Mapping[str, str]) -> dict[str, object]:
    """Validate all mutable overrides and their cross-field constraints."""
    parsed: dict[str, object] = {}
    for key, raw in overrides.items():
        if key in _MUTABLE_SPECS_BY_KEY:
            parsed[key] = parse_setting_override(key, raw)
    if "review_chunk_overlap_chars" in parsed and "review_chunk_chars" in parsed:
        if int(parsed["review_chunk_overlap_chars"]) > int(parsed["review_chunk_chars"]):
            raise SettingValidationError(
                "Chunk overlap (characters) must not be larger than maximum diff characters per chunk."
            )
    return parsed


def apply_setting_overrides(settings: Settings, overrides: Mapping[str, str]) -> Settings:
    """Return a copy of ``settings`` with valid persisted overrides applied.

    Unknown keys are ignored and invalid stored values are logged and skipped
    so a corrupt settings row can never crash the app.
    """
    known = {key: overrides[key] for key in overrides if key in _MUTABLE_SPECS_BY_KEY}
    if not known:
        return settings
    updates: dict[str, object] = {}
    for key, raw in known.items():
        try:
            updates[_MUTABLE_SPECS_BY_KEY[key].attribute] = parse_setting_override(key, raw)
        except SettingValidationError as exc:
            logger.warning("Ignoring invalid persisted setting %s: %s", key, exc)
    # Enforce overlap vs chunk size using the resulting effective values.
    updated = replace(settings, **updates) if updates else settings
    if updated.review_chunk_overlap_chars > updated.review_chunk_chars:
        logger.warning(
            "Ignoring invalid persisted chunk overlap %s larger than chunk size %s.",
            updated.review_chunk_overlap_chars,
            updated.review_chunk_chars,
        )
        updated = replace(updated, review_chunk_overlap_chars=settings.review_chunk_overlap_chars)
    return updated
