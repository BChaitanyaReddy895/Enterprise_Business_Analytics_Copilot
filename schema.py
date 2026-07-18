"""
Schema discovery module for Enterprise Business Analytics Copilot.

Reads SQLite metadata at startup and exposes a cached in-memory
representation of tables, columns, and data types. Used by the SQL
generator and validator to ensure queries reference valid objects.
"""

import sqlite3
from dataclasses import dataclass, field

from config import TABLE_NAME
from database import connect_database, close_connection
from logger import get_logger

_log = get_logger(__name__)


@dataclass
class ColumnInfo:
    """Metadata for a single database column."""
    name: str
    data_type: str
    nullable: bool
    primary_key: bool


@dataclass
class TableSchema:
    """Metadata for a single database table."""
    name: str
    columns: list[ColumnInfo] = field(default_factory=list)

    @property
    def column_names(self) -> list[str]:
        """Return a plain list of column name strings."""
        return [c.name for c in self.columns]


class SchemaManager:
    """Discovers and caches the SQLite database schema.

    Typical usage::

        sm = SchemaManager()
        sm.discover()
        print(sm.available_columns("superstore"))
    """

    def __init__(self) -> None:
        self._tables: dict[str, TableSchema] = {}

    # ── Discovery ─────────────────────────────────────────────────────────

    def discover(self) -> None:
        """Read schema from the SQLite database and cache it in memory."""
        conn = connect_database()
        try:
            self._discover_tables(conn)
        finally:
            close_connection(conn)
        _log.info("Schema discovery complete. Tables: %s", list(self._tables.keys()))

    def _discover_tables(self, conn: sqlite3.Connection) -> None:
        """Populate ``_tables`` from ``sqlite_master``."""
        cursor = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        )
        for row in cursor.fetchall():
            table_name: str = row[0]
            columns = self._discover_columns(conn, table_name)
            self._tables[table_name] = TableSchema(name=table_name, columns=columns)
            _log.debug(
                "Table '%s' — %d columns: %s",
                table_name,
                len(columns),
                [c.name for c in columns],
            )

    @staticmethod
    def _discover_columns(conn: sqlite3.Connection, table: str) -> list[ColumnInfo]:
        """Return column metadata for *table*."""
        cursor = conn.execute(f"PRAGMA table_info([{table}])")
        columns: list[ColumnInfo] = []
        for row in cursor.fetchall():
            columns.append(
                ColumnInfo(
                    name=row[1],
                    data_type=row[2] if row[2] else "TEXT",
                    nullable=not bool(row[3]),
                    primary_key=bool(row[5]),
                )
            )
        return columns

    # ── Public Query API ──────────────────────────────────────────────────

    def table_exists(self, name: str) -> bool:
        """Check whether *name* is a known table.

        Args:
            name: Table name (case-insensitive).

        Returns:
            ``True`` if the table exists.
        """
        return name.lower() in {t.lower() for t in self._tables}

    def column_exists(self, table: str, column: str) -> bool:
        """Check whether *column* exists in *table*.

        Args:
            table: Table name.
            column: Column name (case-insensitive).

        Returns:
            ``True`` if the column exists.
        """
        schema = self._tables.get(table)
        if schema is None:
            return False
        return column.lower() in {c.lower() for c in schema.column_names}

    def available_columns(self, table: str | None = None) -> list[str]:
        """Return column names for *table* (defaults to main table).

        Args:
            table: Table name. Defaults to the configured ``TABLE_NAME``.

        Returns:
            List of column name strings.
        """
        table = table or TABLE_NAME
        schema = self._tables.get(table)
        if schema is None:
            return []
        return schema.column_names

    def available_tables(self) -> list[str]:
        """Return all discovered table names.

        Returns:
            List of table name strings.
        """
        return list(self._tables.keys())

    def get_schema_description(self, table: str | None = None) -> str:
        """Return a human-readable schema description suitable for LLM context.

        Args:
            table: Table name. Defaults to the configured ``TABLE_NAME``.

        Returns:
            Formatted multi-line string describing the table's columns and types.
        """
        table = table or TABLE_NAME
        schema = self._tables.get(table)
        if schema is None:
            return f"Table '{table}' not found."

        lines = [f"Table: {schema.name}", "Columns:"]
        for col in schema.columns:
            lines.append(f"  - {col.name} ({col.data_type})")
        return "\n".join(lines)

    def get_column_types(self, table: str | None = None) -> dict[str, str]:
        """Return a mapping of column names to their data types.

        Args:
            table: Table name. Defaults to the configured ``TABLE_NAME``.

        Returns:
            Dict of ``{column_name: data_type}``.
        """
        table = table or TABLE_NAME
        schema = self._tables.get(table)
        if schema is None:
            return {}
        return {col.name: col.data_type for col in schema.columns}
