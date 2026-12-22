"""SQLite persistence layer for ReviewGuard AI (Phase 7).

Public entry points:

* :class:`Database` - local SQLite file, connection management, migrations.
* :class:`ReviewRepository` / :class:`BenchmarkRepository` - idempotent
  transactional persistence and querying.
* :class:`SettingsRepository` - non-secret application setting overrides.
* :func:`get_dashboard_stats` - dashboard aggregates queried from SQLite.
"""

from __future__ import annotations

from reviewguard.storage.database import (
    Database,
    DatabaseUnavailableError,
    StorageError,
    StorageValidationError,
)
from reviewguard.storage.migrations import (
    apply_migrations,
    current_version,
    missing_core_tables,
)
from reviewguard.storage.models import (
    SEVERITY_ORDER,
    DashboardStats,
    PersistedReview,
    ReviewListItem,
    review_type_for_source,
    utc_now_iso,
)
from reviewguard.storage.repositories import (
    BenchmarkRepository,
    ReviewRepository,
    SettingsRepository,
    get_dashboard_stats,
    review_idempotency_key,
    review_settings_metadata,
)
from reviewguard.storage.schema import (
    ALL_TABLES,
    APP_SETTINGS_TABLE,
    CORE_TABLES,
    MIGRATIONS,
    SCHEMA_MIGRATIONS_TABLE,
    SCHEMA_VERSION,
)

__all__ = [
    "ALL_TABLES",
    "APP_SETTINGS_TABLE",
    "BenchmarkRepository",
    "CORE_TABLES",
    "DashboardStats",
    "Database",
    "DatabaseUnavailableError",
    "MIGRATIONS",
    "PersistedReview",
    "ReviewListItem",
    "ReviewRepository",
    "SCHEMA_MIGRATIONS_TABLE",
    "SCHEMA_VERSION",
    "SEVERITY_ORDER",
    "SettingsRepository",
    "StorageError",
    "StorageValidationError",
    "apply_migrations",
    "current_version",
    "get_dashboard_stats",
    "missing_core_tables",
    "review_idempotency_key",
    "review_settings_metadata",
    "review_type_for_source",
    "utc_now_iso",
]
