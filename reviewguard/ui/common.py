"""Dependency-injected page helpers shared by the Phase 7 Streamlit pages.

All database errors are converted to safe, user-facing warnings instead of
escaping into Streamlit. Every helper opens short-lived connections and
closes them (handled by :class:`reviewguard.storage.Database`).
"""

from __future__ import annotations

import logging
from typing import Any

from reviewguard.config import (
    MUTABLE_SETTING_SPECS,
    Settings,
    apply_setting_overrides,
    is_default_production_database,
    is_test_process,
)
from reviewguard.storage import (
    BenchmarkRepository,
    Database,
    ReviewRepository,
    SettingsRepository,
    StorageError,
)

logger = logging.getLogger(__name__)


def open_database(settings: Settings) -> Database:
    """Return a :class:`Database` for the configured SQLite path.

    As a safety net, test processes never open the default production database
    file even if they accidentally call ``get_settings()``; an isolated
    in-memory database is returned instead.
    """
    if is_test_process() and is_default_production_database(settings.database_path):
        logger.warning(
            "Refusing to open the default production database during tests; "
            "using an isolated in-memory database instead."
        )
        return Database(":memory:")
    return Database(settings.database_path)


def validate_database_access(database: Database) -> str | None:
    """Initialize the database and return ``None`` when usable.

    Returns a readable error message instead of raising when the path is
    invalid, is a directory, or SQLite cannot open/write the file.
    """
    try:
        database.initialize()
    except StorageError as exc:
        return str(exc)
    except Exception as exc:  # defensive: a bad path must never crash a page
        logger.exception("Unexpected database error while initializing %s", database.path)
        return f"{exc.__class__.__name__}: {exc}"
    return None


def load_effective_settings(base: Settings) -> Settings:
    """Apply valid non-secret overrides stored in SQLite to ``base``.

    Database errors are logged and ignored so the app still starts with the
    environment/``.env`` configuration (fully backwards compatible).
    """
    database = open_database(base)
    try:
        if is_test_process() and is_default_production_database(base.database_path):
            # Never read/create the production database from tests.
            return base
        overrides = SettingsRepository(database).get_all()
    except Exception as exc:
        logger.warning(
            "Could not load persisted settings from %s; using environment configuration: %s",
            database.path,
            exc,
        )
        return base
    return apply_setting_overrides(base, overrides)


def persisted_override_keys() -> tuple[str, ...]:
    """Return the mutable setting keys that may be stored in SQLite."""
    return tuple(spec.key for spec in MUTABLE_SETTING_SPECS)


def export_bundle(record: Any) -> dict[str, str]:
    """Build JSON/Markdown/HTML report payloads for a persisted record."""
    from reviewguard.reporting import report_formats

    return report_formats(record)
