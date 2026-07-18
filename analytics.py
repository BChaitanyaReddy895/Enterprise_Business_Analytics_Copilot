"""
Analytics engine for Enterprise Business Analytics Copilot.

ALL mathematical computations happen here — the LLM is never used for
calculations. Each function accepts a DataFrame and returns a tuple of
``(result_dataframe, summary_statistics_dict)``.
"""

from typing import Any

import pandas as pd
import numpy as np

from logger import get_logger
from utils import safe_divide

_log = get_logger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# Individual Analytics Functions
# ═══════════════════════════════════════════════════════════════════════════════

def sales_growth(df: pd.DataFrame, period_col: str = "year") -> tuple[pd.DataFrame, dict]:
    """Compute period-over-period sales growth.

    Args:
        df: Must contain ``period_col`` and a sales-like numeric column.
        period_col: Column to group periods by.

    Returns:
        (DataFrame with growth %, summary stats).
    """
    sales_col = _find_numeric_column(df, ["total_sales", "sales", "sum_sales"])
    if sales_col is None or period_col not in df.columns:
        return df, {"note": "Required columns not available for growth calculation."}

    result = df.sort_values(period_col).copy()
    result["previous_sales"] = result[sales_col].shift(1)
    result["growth_pct"] = result.apply(
        lambda r: round(safe_divide(r[sales_col] - r["previous_sales"], r["previous_sales"]) * 100, 2)
        if pd.notna(r["previous_sales"]) else None,
        axis=1,
    )
    stats = {
        "avg_growth_pct": round(float(result["growth_pct"].dropna().mean()), 2) if result["growth_pct"].dropna().any() else 0,
        "max_growth_pct": round(float(result["growth_pct"].dropna().max()), 2) if result["growth_pct"].dropna().any() else 0,
        "min_growth_pct": round(float(result["growth_pct"].dropna().min()), 2) if result["growth_pct"].dropna().any() else 0,
    }
    return result, stats


def profit_margin(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Compute profit margin percentage.

    Formula: ``(profit / sales) * 100``
    """
    profit_col = _find_numeric_column(df, ["total_profit", "profit", "sum_profit"])
    sales_col = _find_numeric_column(df, ["total_sales", "sales", "sum_sales"])
    if profit_col is None or sales_col is None:
        return df, {"note": "Profit and Sales columns required for margin calculation."}

    result = df.copy()
    result["profit_margin_pct"] = result.apply(
        lambda r: round(safe_divide(r[profit_col], r[sales_col]) * 100, 2), axis=1
    )
    stats = {
        "avg_margin_pct": round(float(result["profit_margin_pct"].mean()), 2),
        "max_margin_pct": round(float(result["profit_margin_pct"].max()), 2),
        "min_margin_pct": round(float(result["profit_margin_pct"].min()), 2),
    }
    return result, stats


def contribution_percentage(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Compute each row's percentage contribution to the total.

    Uses the first numeric column found.
    """
    numeric_col = _first_numeric_column(df)
    if numeric_col is None:
        return df, {"note": "No numeric column found for contribution."}

    total = df[numeric_col].sum()
    result = df.copy()
    result["contribution_pct"] = result[numeric_col].apply(
        lambda v: round(safe_divide(v, total) * 100, 2)
    )
    stats = {
        "total": round(float(total), 2),
        "largest_contribution_pct": round(float(result["contribution_pct"].max()), 2),
        "smallest_contribution_pct": round(float(result["contribution_pct"].min()), 2),
    }
    return result, stats


def average_sales(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Compute average sales across records."""
    sales_col = _find_numeric_column(df, ["total_sales", "sales", "sum_sales", "avg_sales"])
    if sales_col is None:
        return df, {"note": "Sales column not found."}

    avg = round(float(df[sales_col].mean()), 2)
    stats = {
        "average_sales": avg,
        "total_sales": round(float(df[sales_col].sum()), 2),
        "record_count": len(df),
    }
    return df, stats


def moving_average(df: pd.DataFrame, window: int = 3, period_col: str | None = None) -> tuple[pd.DataFrame, dict]:
    """Compute a rolling mean on the first numeric column."""
    numeric_col = _first_numeric_column(df)
    if numeric_col is None:
        return df, {"note": "No numeric column for moving average."}

    result = df.copy()
    if period_col and period_col in result.columns:
        result = result.sort_values(period_col)
    result[f"moving_avg_{window}"] = result[numeric_col].rolling(window=window, min_periods=1).mean().round(2)
    stats = {
        "window": window,
        "latest_moving_avg": round(float(result[f"moving_avg_{window}"].iloc[-1]), 2),
    }
    return result, stats


def ranking(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Rank rows by the first numeric column (descending)."""
    numeric_col = _first_numeric_column(df)
    if numeric_col is None:
        return df, {"note": "No numeric column for ranking."}

    result = df.sort_values(numeric_col, ascending=False).reset_index(drop=True).copy()
    result["rank"] = range(1, len(result) + 1)
    stats = {
        "top_value": round(float(result[numeric_col].iloc[0]), 2) if len(result) > 0 else 0,
        "bottom_value": round(float(result[numeric_col].iloc[-1]), 2) if len(result) > 0 else 0,
        "count": len(result),
    }
    return result, stats


def trend_analysis(df: pd.DataFrame, period_col: str | None = None) -> tuple[pd.DataFrame, dict]:
    """Analyse chronological trend using the first numeric column."""
    numeric_col = _first_numeric_column(df)
    if numeric_col is None:
        return df, {"note": "No numeric column for trend analysis."}

    result = df.copy()
    if period_col and period_col in result.columns:
        result = result.sort_values(period_col)

    values = result[numeric_col].dropna()
    if len(values) >= 2:
        first_val, last_val = float(values.iloc[0]), float(values.iloc[-1])
        overall_change = round(safe_divide(last_val - first_val, first_val) * 100, 2)
        direction = "upward" if last_val > first_val else "downward" if last_val < first_val else "flat"
    else:
        overall_change = 0.0
        direction = "insufficient data"

    stats = {
        "direction": direction,
        "overall_change_pct": overall_change,
        "period_count": len(result),
        "avg_value": round(float(values.mean()), 2) if len(values) > 0 else 0,
    }
    return result, stats


def correlation_analysis(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Compute Pearson correlation between all numeric columns."""
    numeric_df = df.select_dtypes(include="number")
    if numeric_df.shape[1] < 2:
        return df, {"note": "At least two numeric columns required for correlation."}

    corr_matrix = numeric_df.corr(method="pearson").round(4)
    # Find the strongest non-trivial correlation
    mask = np.triu(np.ones(corr_matrix.shape, dtype=bool), k=1)
    upper = corr_matrix.where(mask)
    max_corr = upper.stack().abs().max() if not upper.stack().empty else 0
    max_pair = upper.stack().abs().idxmax() if not upper.stack().empty else ("N/A", "N/A")

    stats = {
        "strongest_correlation": round(float(max_corr), 4),
        "strongest_pair": f"{max_pair[0]} & {max_pair[1]}",
        "columns_analysed": numeric_df.columns.tolist(),
    }
    return corr_matrix.reset_index(), stats


def month_over_month_growth(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Compute MoM growth."""
    return sales_growth(df, period_col="month")


def year_over_year_growth(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Compute YoY growth."""
    return sales_growth(df, period_col="year")


def weekly_growth(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Compute week-over-week growth."""
    return sales_growth(df, period_col="weeknum")


def quarterly_growth(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Compute quarter-over-quarter growth."""
    return sales_growth(df, period_col="quarter")


def category_contribution(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Compute contribution breakdown (uses contribution_percentage)."""
    return contribution_percentage(df)


def region_contribution(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Compute region-level contribution breakdown."""
    return contribution_percentage(df)


def discount_analysis(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Analyse discount patterns."""
    discount_col = _find_numeric_column(df, ["avg_discount", "discount", "total_discount"])
    if discount_col is None:
        return df, {"note": "Discount column not found."}

    stats = {
        "avg_discount": round(float(df[discount_col].mean()), 4),
        "max_discount": round(float(df[discount_col].max()), 4),
        "min_discount": round(float(df[discount_col].min()), 4),
        "std_discount": round(float(df[discount_col].std()), 4),
    }
    return df, stats


def shipping_analysis(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Analyse shipping cost patterns."""
    ship_col = _find_numeric_column(df, ["total_shipping_cost", "shipping_cost", "avg_shipping_cost"])
    if ship_col is None:
        return df, {"note": "Shipping cost column not found."}

    stats = {
        "avg_shipping_cost": round(float(df[ship_col].mean()), 2),
        "total_shipping_cost": round(float(df[ship_col].sum()), 2),
        "max_shipping_cost": round(float(df[ship_col].max()), 2),
    }
    return df, stats


def customer_segment_analysis(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Analyse customer segment distribution."""
    result, stats = contribution_percentage(df)
    seg_col = _find_string_column(df, ["segment", "customer_segment"])
    if seg_col and len(df) > 0:
        stats["segments"] = df[seg_col].unique().tolist()
    return result, stats


# ═══════════════════════════════════════════════════════════════════════════════
# Dispatcher
# ═══════════════════════════════════════════════════════════════════════════════

def apply_analytics(df: pd.DataFrame, intent: dict[str, Any]) -> tuple[pd.DataFrame, dict]:
    """Select and apply the appropriate analytics function(s) based on intent.

    Args:
        df: Query result DataFrame.
        intent: Structured intent dictionary from the LLM.

    Returns:
        (enriched_dataframe, summary_statistics).
    """
    if df.empty:
        return df, {"note": "No data to analyse."}

    intent_type = (intent.get("intent") or "").lower()
    metric = (intent.get("metric") or "").lower()
    dimension = (intent.get("dimension") or "").lower()

    _log.info("Applying analytics — intent: %s, metric: %s, dimension: %s", intent_type, metric, dimension)

    # Determine the best period column for time-based analytics
    period_col = _resolve_period_column(df, dimension, intent)

    # Route to the right function
    if intent_type == "growth":
        if "month" in dimension:
            return month_over_month_growth(df)
        if "quarter" in dimension:
            return quarterly_growth(df)
        if "week" in dimension:
            return weekly_growth(df)
        return year_over_year_growth(df)

    if intent_type == "trend":
        return trend_analysis(df, period_col=period_col)

    if intent_type == "correlation":
        return correlation_analysis(df)

    if intent_type == "contribution":
        return contribution_percentage(df)

    if intent_type == "distribution":
        return contribution_percentage(df)

    if intent_type == "ranking":
        return ranking(df)

    if intent_type == "comparison":
        result, stats = contribution_percentage(df)
        # Also add profit margin if both columns present
        profit_col = _find_numeric_column(df, ["total_profit", "profit"])
        sales_col = _find_numeric_column(df, ["total_sales", "sales"])
        if profit_col and sales_col:
            result, margin_stats = profit_margin(result)
            stats.update(margin_stats)
        return result, stats

    if intent_type == "analysis":
        if "discount" in metric:
            return discount_analysis(df)
        if "shipping" in metric or "ship" in metric:
            return shipping_analysis(df)
        if "segment" in metric or "segment" in dimension:
            return customer_segment_analysis(df)
        if "profit" in metric and "margin" in metric:
            return profit_margin(df)

    # Default: compute contribution + ranking
    result, stats = contribution_percentage(df)
    if len(df) > 1:
        result, rank_stats = ranking(result)
        stats.update(rank_stats)
    return result, stats


# ═══════════════════════════════════════════════════════════════════════════════
# Internal Helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _find_numeric_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    """Return the first candidate column that exists and is numeric."""
    for col in candidates:
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
            return col
    return None


def _find_string_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    """Return the first candidate column that exists and is string/object."""
    for col in candidates:
        if col in df.columns:
            return col
    return None


def _first_numeric_column(df: pd.DataFrame) -> str | None:
    """Return the first numeric column in the DataFrame."""
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    return numeric_cols[0] if numeric_cols else None


def _resolve_period_column(df: pd.DataFrame, dimension: str, intent: dict) -> str | None:
    """Determine which column represents the time period axis."""
    period_candidates = ["month", "year", "quarter", "weeknum", "day", "order_date"]
    # Prefer the dimension if it's a known period column
    if dimension in period_candidates and dimension in df.columns:
        return dimension
    # Fall back to first available period column in the DataFrame
    for col in period_candidates:
        if col in df.columns:
            return col
    return None
