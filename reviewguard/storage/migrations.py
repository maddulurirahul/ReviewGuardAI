"""Ordered schema migrations and migration tracking for the SQLite database."""

from __future__ import annotations

import logging
import sqlite3
from datetime import datetime, timezone

from reviewguard.storage.schema import (
    ALL_TABLES,
    CORE_TABLES,
    INITIAL_SCHEMA_STATEMENTS,
    MIGRATIONS,
    SCHEMA_MIGRATIONS_TABLE,
    SCHEMA_VERSION,
)

logger = logging.getLogger(__name__)

_MIGRATIONS_TABLE_SQL = f"""
CREATE TABLE IF NOT EXISTS {SCHEMA_MIGRATIONS_TABLE} (
    version INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    applied_at TEXT NOT NULL
)
"""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _table_exists(connection: sqlite3.Connection, table: str) -> bool:
    row = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name = ?",
        (table,),
    ).fetchone()
    return row is not None


def missing_core_tables(connection: sqlite3.Connection) -> list[str]:
    """Return core table names that do not exist in the database."""
    return [table for table in CORE_TABLES if not _table_exists(connection, table)]


def current_version(connection: sqlite3.Connection) -> int:
    """Return the highest migration version recorded (0 when none)."""
    if not _table_exists(connection, SCHEMA_MIGRATIONS_TABLE):
        return 0
    row = connection.execute(
        f"SELECT COALESCE(MAX(version), 0) AS version FROM {SCHEMA_MIGRATIONS_TABLE}"
    ).fetchone()
    return int(row["version"]) if row is not None else 0


def applied_migrations(connection: sqlite3.Connection) -> list[dict[str, object]]:
    """Return all recorded migration rows ordered by version."""
    if not _table_exists(connection, SCHEMA_MIGRATIONS_TABLE):
        return []
    rows = connection.execute(
        f"SELECT version, name, applied_at FROM {SCHEMA_MIGRATIONS_TABLE} ORDER BY version"
    ).fetchall()
    return [
        {"version": int(row["version"]), "name": str(row["name"]), "applied_at": str(row["applied_at"])}
        for row in rows
    ]


def apply_migrations(connection: sqlite3.Connection, *, force_reapply: bool = False) -> int:
    """Create/upgrade the schema and record applied migrations.

    The caller is responsible for beginning/committing the surrounding
    transaction. Existing rows are never destroyed. Returns the schema version.
    """
    connection.execute(_MIGRATIONS_TABLE_SQL)
    version = 0 if force_reapply else current_version(connection)

    for migration in MIGRATIONS:
        already = connection.execute(
            f"SELECT 1 FROM {SCHEMA_MIGRATIONS_TABLE} WHERE version = ?",
            (migration.version,),
        ).fetchone()
        if already is not None and not force_reapply:
            continue
        if force_reapply and migration.version <= current_version(connection):
            # Only idempotent CREATE ... IF NOT EXISTS statements are re-run.
            pass
        for statement in migration.statements:
            connection.execute(statement)
        if already is None:
            connection.execute(
                f"INSERT INTO {SCHEMA_MIGRATIONS_TABLE} (version, name, applied_at) VALUES (?, ?, ?)",
                (migration.version, migration.name, _utc_now()),
            )
        version = max(version, migration.version)
        logger.info("Applied database migration %d (%s)", migration.version, migration.name)

    if missing_core_tables(connection):
        # Defensive final repair: statements are idempotent CREATE IF NOT EXISTS.
        for statement in INITIAL_SCHEMA_STATEMENTS:
            connection.execute(statement)
    return max(version, 0)


__all__ = [
    "ALL_TABLES",
    "CORE_TABLES",
    "MIGRATIONS",
    "SCHEMA_VERSION",
    "applied_migrations",
    "apply_migrations",
    "current_version",
    "missing_core_tables",
]
