"""
Data loading module for Enterprise Business Analytics Copilot.

Responsible for one-time ingestion of the Superstore CSV into SQLite:
    1. Read CSV
    2. Clean column names
    3. Convert date columns & add helpers
    4. Write to SQLite
    5. Create indexes

Idempotent — skips import when the database and table already contain data.
"""

import shutil
from pathlib import Path

import pandas as pd

from config import CSV_FILE_PATH, DATABASE_PATH, TABLE_NAME, INDEX_COLUMNS, DATA_DIR
from database import connect_database, close_connection, table_row_count
from logger import get_logger
from utils import clean_all_columns, detect_date_columns, convert_date_columns, add_date_helper_columns

_log = get_logger(__name__)

# Original CSV location (as specified by user)
_ORIGINAL_CSV: Path = Path(r"C:\Users\chait\OneDrive\Desktop\OneTapp\superstore.csv")


def _ensure_csv_available() -> Path:
    """Make sure the CSV exists in the project ``data/`` directory.

    If the file is not in ``data/`` but exists at the original location,
    it is copied (not moved) so the original remains untouched.

    Returns:
        Resolved path to the CSV.

    Raises:
        FileNotFoundError: If the CSV cannot be located anywhere.
    """
    if CSV_FILE_PATH.exists():
        return CSV_FILE_PATH

    if _ORIGINAL_CSV.exists():
        _log.info("Copying CSV from %s → %s", _ORIGINAL_CSV, CSV_FILE_PATH)
        shutil.copy2(str(_ORIGINAL_CSV), str(CSV_FILE_PATH))
        return CSV_FILE_PATH

    raise FileNotFoundError(
        f"Superstore CSV not found at {CSV_FILE_PATH} or {_ORIGINAL_CSV}. "
        "Please place the file in the data/ directory."
    )


def _read_csv(path: Path) -> pd.DataFrame:
    """Read the CSV with sensible defaults.

    Args:
        path: Path to the CSV file.

    Returns:
        Raw DataFrame as read from disk.
    """
    _log.info("Reading CSV from %s …", path)
    df = pd.read_csv(str(path), encoding="utf-8", encoding_errors="replace")
    _log.info("CSV loaded: %d rows × %d columns.", df.shape[0], df.shape[1])
    return df


def _prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Clean columns, convert dates, and add helper columns.

    Args:
        df: Raw DataFrame.

    Returns:
        Cleaned and enriched DataFrame.
    """
    df = clean_all_columns(df)
    date_cols = detect_date_columns(df)
    df = convert_date_columns(df, date_cols)
    df = add_date_helper_columns(df, date_col="order_date")
    return df


def _create_indexes(conn, table: str) -> None:
    """Create non-unique indexes on frequently queried columns.

    Args:
        conn: Active SQLite connection.
        table: Target table name.
    """
    existing_cols_cursor = conn.execute(f"PRAGMA table_info([{table}])")
    existing_cols = {row[1] for row in existing_cols_cursor.fetchall()}

    for col in INDEX_COLUMNS:
        if col not in existing_cols:
            _log.warning("Skipping index on '%s' — column not in table.", col)
            continue
        idx_name = f"idx_{table}_{col}"
        sql = f'CREATE INDEX IF NOT EXISTS [{idx_name}] ON [{table}] ([{col}])'
        try:
            conn.execute(sql)
            _log.info("Created index %s.", idx_name)
        except Exception as exc:
            _log.warning("Could not create index %s: %s", idx_name, exc)
    conn.commit()


def load_data() -> None:
    """Orchestrate the full CSV → SQLite import pipeline.

    Idempotent: if the database file and table already contain data,
    the import is skipped entirely.
    """
    # Check if already imported
    if DATABASE_PATH.exists():
        conn = connect_database()
        try:
            count = table_row_count(conn, TABLE_NAME)
            if count > 0:
                _log.info(
                    "Database already contains %d rows in '%s'. Skipping import.",
                    count, TABLE_NAME,
                )
                return
        finally:
            close_connection(conn)

    csv_path = _ensure_csv_available()
    df = _read_csv(csv_path)
    df = _prepare_dataframe(df)

    conn = connect_database()
    try:
        df.to_sql(TABLE_NAME, conn, if_exists="replace", index=False)
        _log.info("Wrote %d rows to table '%s'.", len(df), TABLE_NAME)
        _create_indexes(conn, TABLE_NAME)
    finally:
        close_connection(conn)

    _log.info("Data import complete.")


if __name__ == "__main__":
    load_data()
