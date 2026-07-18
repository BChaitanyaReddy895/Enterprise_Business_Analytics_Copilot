"""
Database module for Enterprise Business Analytics Copilot.

Encapsulates all SQLite interactions behind a clean interface:
    * connect_database()
    * execute_query()
    * fetch_dataframe()
    * close_connection()

Every function handles exceptions gracefully and logs diagnostics.
No SQL logic or business rules live here.
"""

import sqlite3
from typing import Any, Optional

import pandas as pd

from config import DATABASE_PATH
from logger import get_logger

_log = get_logger(__name__)


def connect_database() -> sqlite3.Connection:
    """Open (or create) the SQLite database and return a connection.

    The connection is configured with ``row_factory = sqlite3.Row`` for
    convenient dict-like access when using raw cursors.

    Returns:
        An open :class:`sqlite3.Connection`.

    Raises:
        RuntimeError: If the connection cannot be established.
    """
    try:
        conn = sqlite3.connect(str(DATABASE_PATH), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        _log.info("Connected to database at %s", DATABASE_PATH)
        return conn
    except sqlite3.Error as exc:
        _log.error("Failed to connect to database: %s", exc)
        raise RuntimeError(f"Database connection failed: {exc}") from exc


def execute_query(
    conn: sqlite3.Connection,
    sql: str,
    params: Optional[tuple[Any, ...]] = None,
) -> sqlite3.Cursor:
    """Execute a SQL statement and return the cursor.

    Args:
        conn: Active database connection.
        sql: SQL statement.
        params: Optional bind parameters.

    Returns:
        The :class:`sqlite3.Cursor` after execution.

    Raises:
        RuntimeError: On any SQL error.
    """
    try:
        cursor = conn.cursor()
        if params:
            cursor.execute(sql, params)
        else:
            cursor.execute(sql)
        conn.commit()
        _log.debug("Executed SQL: %s", sql[:200])
        return cursor
    except sqlite3.Error as exc:
        _log.error("SQL execution error: %s | SQL: %s", exc, sql[:200])
        raise RuntimeError(f"SQL execution failed: {exc}") from exc


def fetch_dataframe(
    conn: sqlite3.Connection,
    sql: str,
    params: Optional[tuple[Any, ...]] = None,
) -> pd.DataFrame:
    """Execute a SELECT query and return the results as a pandas DataFrame.

    Args:
        conn: Active database connection.
        sql: SELECT SQL statement.
        params: Optional bind parameters.

    Returns:
        A :class:`pd.DataFrame` with query results.  Returns an empty
        DataFrame on error.
    """
    try:
        df = pd.read_sql_query(sql, conn, params=params)
        _log.info("Query returned %d rows × %d columns.", df.shape[0], df.shape[1])
        return df
    except (sqlite3.Error, pd.errors.DatabaseError) as exc:
        _log.error("fetch_dataframe error: %s | SQL: %s", exc, sql[:200])
        return pd.DataFrame()


def close_connection(conn: sqlite3.Connection) -> None:
    """Safely close a database connection.

    Args:
        conn: The connection to close.
    """
    try:
        conn.close()
        _log.info("Database connection closed.")
    except sqlite3.Error as exc:
        _log.warning("Error closing database connection: %s", exc)


def table_row_count(conn: sqlite3.Connection, table: str) -> int:
    """Return the number of rows in *table*, or ``0`` on error.

    Args:
        conn: Active database connection.
        table: Table name.

    Returns:
        Row count as an integer.
    """
    try:
        cursor = conn.execute(f"SELECT COUNT(*) FROM [{table}]")
        count: int = cursor.fetchone()[0]
        return count
    except sqlite3.Error:
        return 0
