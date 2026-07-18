"""
Utility helpers for Enterprise Business Analytics Copilot.

Contains reusable pure-functions for column cleaning, date handling,
formatting, and SQL sanitisation. No module-level side effects.
"""

import re
from typing import Optional

import pandas as pd

from logger import get_logger

_log = get_logger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Column Cleaning
# ──────────────────────────────────────────────────────────────────────────────

def clean_column_name(name: str) -> str:
    """Normalise a raw column header to a clean, SQL-safe identifier.

    Rules:
        * Convert to lowercase.
        * Replace spaces, hyphens, dots with underscores.
        * Collapse consecutive underscores.
        * Strip leading/trailing underscores.
        * Remove any remaining non-alphanumeric/non-underscore characters.

    Args:
        name: Raw column header string.

    Returns:
        A cleaned column name suitable for SQLite.
    """
    cleaned = name.strip().lower()
    cleaned = re.sub(r"[\s\-\.]+", "_", cleaned)
    cleaned = re.sub(r"[^a-z0-9_]", "", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned)
    cleaned = cleaned.strip("_")
    return cleaned if cleaned else "unnamed_column"


def clean_all_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename every column in a DataFrame using :func:`clean_column_name`.

    Args:
        df: Source DataFrame.

    Returns:
        DataFrame with cleaned column names.
    """
    rename_map = {col: clean_column_name(col) for col in df.columns}
    _log.debug("Column rename map: %s", rename_map)
    return df.rename(columns=rename_map)


# ──────────────────────────────────────────────────────────────────────────────
# Date Handling
# ──────────────────────────────────────────────────────────────────────────────

def detect_date_columns(df: pd.DataFrame) -> list[str]:
    """Heuristically identify columns that contain date-like data.

    A column is considered date-like if:
        * Its dtype is already ``datetime64``, **or**
        * Its name contains 'date', **or**
        * A sample of non-null values successfully parses as dates.

    Args:
        df: Source DataFrame.

    Returns:
        List of column names identified as date columns.
    """
    date_cols: list[str] = []
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            date_cols.append(col)
            continue
        if "date" in col.lower():
            date_cols.append(col)
            continue
        if df[col].dtype == object:
            sample = df[col].dropna().head(20)
            if len(sample) == 0:
                continue
            try:
                pd.to_datetime(sample, infer_datetime_format=True)
                date_cols.append(col)
            except (ValueError, TypeError):
                pass
    _log.info("Detected date columns: %s", date_cols)
    return date_cols


def convert_date_columns(df: pd.DataFrame, date_cols: list[str]) -> pd.DataFrame:
    """Convert identified columns to ``datetime64`` dtype.

    Args:
        df: Source DataFrame.
        date_cols: Column names to convert.

    Returns:
        DataFrame with converted date columns.
    """
    for col in date_cols:
        if not pd.api.types.is_datetime64_any_dtype(df[col]):
            try:
                df[col] = pd.to_datetime(df[col], errors="coerce")
                _log.info("Converted column '%s' to datetime.", col)
            except Exception as exc:
                _log.warning("Failed to convert '%s' to datetime: %s", col, exc)
    return df


def add_date_helper_columns(df: pd.DataFrame, date_col: str = "order_date") -> pd.DataFrame:
    """Generate year, month, quarter, day, and weeknum columns from a date column.

    Only adds columns that do not already exist in the DataFrame.

    Args:
        df: Source DataFrame.
        date_col: Name of the datetime source column.

    Returns:
        DataFrame with helper date columns added.
    """
    if date_col not in df.columns:
        _log.warning("Date column '%s' not found. Skipping helper columns.", date_col)
        return df

    if not pd.api.types.is_datetime64_any_dtype(df[date_col]):
        _log.warning("Column '%s' is not datetime. Attempting conversion.", date_col)
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

    helper_map = {
        "year": lambda s: s.dt.year,
        "month": lambda s: s.dt.month,
        "quarter": lambda s: s.dt.quarter,
        "day": lambda s: s.dt.day,
        "weeknum": lambda s: s.dt.isocalendar().week.astype(int),
    }
    for col_name, extractor in helper_map.items():
        if col_name not in df.columns:
            try:
                df[col_name] = extractor(df[date_col])
                _log.info("Added helper column '%s'.", col_name)
            except Exception as exc:
                _log.warning("Could not add '%s': %s", col_name, exc)
    return df


# ──────────────────────────────────────────────────────────────────────────────
# SQL Cleaning
# ──────────────────────────────────────────────────────────────────────────────

def clean_sql(raw_sql: str) -> str:
    """Strip Markdown fences, whitespace and trailing semicolons from LLM SQL output.

    Args:
        raw_sql: Raw text returned by the LLM.

    Returns:
        Cleaned SQL string ready for execution.
    """
    sql = raw_sql.strip()
    # Remove markdown code fences
    sql = re.sub(r"^```(?:sql)?\s*", "", sql, flags=re.IGNORECASE)
    sql = re.sub(r"\s*```$", "", sql, flags=re.IGNORECASE)
    sql = sql.strip().rstrip(";").strip()
    return sql


# ──────────────────────────────────────────────────────────────────────────────
# Formatting Helpers
# ──────────────────────────────────────────────────────────────────────────────

def format_currency(value: float, symbol: str = "$", decimals: int = 2) -> str:
    """Format a numeric value as currency.

    Args:
        value: The numeric value.
        symbol: Currency symbol (default ``$``).
        decimals: Decimal places.

    Returns:
        Formatted string, e.g. ``$1,234.56``.
    """
    try:
        return f"{symbol}{value:,.{decimals}f}"
    except (TypeError, ValueError):
        return str(value)


def format_percentage(value: float, decimals: int = 1) -> str:
    """Format a numeric value as a percentage string.

    Args:
        value: The numeric value (already multiplied by 100 if needed).
        decimals: Decimal places.

    Returns:
        Formatted string, e.g. ``31.8%``.
    """
    try:
        return f"{value:,.{decimals}f}%"
    except (TypeError, ValueError):
        return str(value)


def format_number(value: float, decimals: int = 0) -> str:
    """Format a number with thousands separators.

    Args:
        value: The numeric value.
        decimals: Decimal places.

    Returns:
        Formatted string, e.g. ``51,290``.
    """
    try:
        return f"{value:,.{decimals}f}"
    except (TypeError, ValueError):
        return str(value)


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Division that returns *default* when the denominator is zero or invalid.

    Args:
        numerator: Top value.
        denominator: Bottom value.
        default: Fallback value.

    Returns:
        Division result or *default*.
    """
    try:
        if denominator == 0:
            return default
        return numerator / denominator
    except (TypeError, ZeroDivisionError):
        return default


def truncate_text(text: str, max_length: int = 500) -> str:
    """Truncate a string to *max_length* characters, appending '…' if clipped.

    Args:
        text: Input string.
        max_length: Maximum character count.

    Returns:
        Truncated string.
    """
    if len(text) <= max_length:
        return text
    return text[: max_length - 1] + "…"


def dataframe_to_summary(df: pd.DataFrame, max_rows: int = 20) -> str:
    """Convert a DataFrame to a compact text summary suitable for LLM context.

    Includes column names, dtypes, shape, and the first *max_rows* rows
    rendered as a tab-separated table.

    Args:
        df: Source DataFrame.
        max_rows: Maximum rows to include.

    Returns:
        Human-readable text summary.
    """
    lines = [
        f"Shape: {df.shape[0]} rows × {df.shape[1]} columns",
        f"Columns: {', '.join(df.columns.tolist())}",
        "",
        df.head(max_rows).to_string(index=False),
    ]
    return "\n".join(lines)


def compute_basic_statistics(df: pd.DataFrame) -> dict:
    """Compute basic descriptive statistics for every numeric column.

    Args:
        df: Source DataFrame.

    Returns:
        Dictionary mapping column names to stat dicts (sum, mean, min, max, count).
    """
    stats: dict = {}
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    for col in numeric_cols:
        series = df[col].dropna()
        stats[col] = {
            "sum": round(float(series.sum()), 2),
            "mean": round(float(series.mean()), 2),
            "min": round(float(series.min()), 2),
            "max": round(float(series.max()), 2),
            "count": int(series.count()),
        }
    return stats
