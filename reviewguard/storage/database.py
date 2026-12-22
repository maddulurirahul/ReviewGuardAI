"""SQLite connection and transaction management for ReviewGuard AI.

The database is a plain local SQLite file (standard-library ``sqlite3`` only).
Every operation uses parameterised SQL, foreign keys are enabled on every
connection, and connections are always closed after use. Schema creation and
migration tracking live in ``migrations.py`` / ``schema.py``.

No database error is allowed to crash the Streamlit UI: callers catch
:class:`StorageError` (or the more specific subclasses) and show a friendly
message instead.
"""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from reviewguard.storage.migrations import apply_migrations, missing_core_tables

logger = logging.getLogger(__name__)


class StorageError(RuntimeError):
    """Base class for storage problems that callers can display safely."""


class DatabaseUnavailableError(StorageError):
    """The database file cannot be opened, created, read or written."""


class StorageValidationError(StorageError):
    """Data failed validation before it was persisted."""


class Database:
    """A local SQLite database with schema migration and safe transactions."""

    def __init__(self, path: str | Path, *, timeout: float = 10.0) -> None:
        if path is not None and str(path).strip() == ":memory:":
            self.path = Path(":memory:")
            self._memory = True
        else:
            if path is None or (isinstance(path, str) and not path.strip()):
                raise DatabaseUnavailableError("Database path is empty.")
            self.path = Path(path).expanduser()
            self._memory = False
        self.timeout = float(timeout)
        self._memory_connection: sqlite3.Connection | None = None
        self._initialized = False

    # -- connection helpers -------------------------------------------------
    def _prepare_parent(self) -> None:
        if self._memory:
            return
        try:
            if self.path.exists() and self.path.is_dir():
                raise DatabaseUnavailableError(
                    f"Database path is a directory, not a file: {self.path}"
                )
            self.path.parent.mkdir(parents=True, exist_ok=True)
        except DatabaseUnavailableError:
            raise
        except OSError as exc:
            raise DatabaseUnavailableError(
                f"Could not create the database folder {self.path.parent}: {exc}"
            ) from exc

    def _new_connection(self) -> sqlite3.Connection:
        self._prepare_parent()
        try:
            if self._memory:
                if self._memory_connection is None:
                    self._memory_connection = sqlite3.connect(
                        ":memory:",
                        timeout=self.timeout,
                        check_same_thread=False,
                    )
                connection = self._memory_connection
            else:
                connection = sqlite3.connect(
                    str(self.path),
                    timeout=self.timeout,
                    check_same_thread=False,
                )
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute(f"PRAGMA busy_timeout = {int(self.timeout * 1000)}")
            return connection
        except sqlite3.Error as exc:
            raise DatabaseUnavailableError(
                f"Could not open SQLite database at {self.path}: {exc}"
            ) from exc

    @contextmanager
    def read(self) -> Iterator[sqlite3.Connection]:
        """Yield a read-only-use connection and always close it."""
        connection = self._new_connection()
        try:
            yield connection
        except sqlite3.Error as exc:
            raise DatabaseUnavailableError(f"Database read failed: {exc}") from exc
        finally:
            if not self._memory:
                connection.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Yield a connection inside an atomic ``BEGIN IMMEDIATE`` transaction.

        Any exception rolls the whole transaction back; the connection is
        always closed afterwards.
        """
        connection = self._new_connection()
        try:
            connection.execute("BEGIN IMMEDIATE")
            yield connection
            connection.execute("COMMIT")
        except StorageError:
            try:
                connection.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise
        except sqlite3.Error as exc:
            try:
                connection.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise DatabaseUnavailableError(f"Database transaction failed: {exc}") from exc
        except Exception:
            try:
                connection.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise
        finally:
            if not self._memory:
                connection.close()

    def close(self) -> None:
        """Close the shared in-memory connection (no-op for file databases)."""
        if self._memory_connection is not None:
            try:
                self._memory_connection.close()
            finally:
                self._memory_connection = None

    def __del__(self) -> None:
        # Ensure in-memory connections do not leak when a Database is dropped.
        try:
            self.close()
        except Exception:
            pass

    # -- schema / migrations ------------------------------------------------
    def initialize(self) -> None:
        """Create the database file if needed and apply pending migrations."""
        connection = self._new_connection()
        try:
            connection.execute("BEGIN IMMEDIATE")
            apply_migrations(connection)
            if missing_core_tables(connection):
                # A migration was recorded but a table is missing (for example
                # an old/partial file); re-running idempotent CREATE statements
                # repairs the schema without touching existing rows.
                logger.warning("Database %s is missing tables; repairing schema.", self.path)
                apply_migrations(connection, force_reapply=True)
            connection.execute("COMMIT")
            self._initialized = True
        except StorageError:
            try:
                connection.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise
        except sqlite3.Error as exc:
            try:
                connection.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise DatabaseUnavailableError(
                f"Could not initialize SQLite database at {self.path}: {exc}"
            ) from exc
        finally:
            if not self._memory:
                connection.close()

    def ensure_initialized(self) -> None:
        if not self._initialized:
            self.initialize()

    def table_names(self) -> list[str]:
        """Return the sorted list of user tables in the database."""
        with self.read() as connection:
            rows = connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
        return [str(row["name"]) for row in rows]
