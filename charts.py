"""
Chart engine for Enterprise Business Analytics Copilot.

Automatically selects the appropriate Plotly visualization based on the
extracted intent. Every chart includes title, axis labels, hover info,
and responsive layout with a professional colour palette.
"""

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from logger import get_logger

_log = get_logger(__name__)

# ── Professional colour palette ──────────────────────────────────────────────
_COLORS = [
    "#4361EE", "#3A0CA3", "#7209B7", "#F72585", "#4CC9F0",
    "#06D6A0", "#FFD166", "#EF476F", "#118AB2", "#073B4C",
]

_LAYOUT_DEFAULTS: dict[str, Any] = {
    "template": "plotly_white",
    "font": {"family": "Inter, sans-serif", "size": 13},
    "margin": {"l": 60, "r": 30, "t": 50, "b": 60},
    "hoverlabel": {"font_size": 12},
    "colorway": _COLORS,
    "height": 480,
}


# ═══════════════════════════════════════════════════════════════════════════════
# Public Interface
# ═══════════════════════════════════════════════════════════════════════════════

def create_chart(df: pd.DataFrame, intent: dict[str, Any]) -> go.Figure | None:
    """Create a Plotly figure based on the intent and data.

    Args:
        df: Result DataFrame (possibly enriched by analytics).
        intent: Structured intent dictionary.

    Returns:
        A :class:`plotly.graph_objects.Figure`, or ``None`` when a chart
        is not appropriate (e.g., single scalar result).
    """
    if df.empty or df.shape[0] < 1:
        _log.info("Skipping chart — no data.")
        return None

    intent_type = (intent.get("intent") or "").lower()
    metric = (intent.get("metric") or "").lower()
    dimension = (intent.get("dimension") or "").lower()

    chart_map = {
        "trend": _line_chart,
        "ranking": _horizontal_bar_chart,
        "comparison": _grouped_bar_chart,
        "contribution": _pie_chart,
        "distribution": _histogram,
        "correlation": _scatter_plot,
        "growth": _line_chart,
        "analysis": _auto_select,
        "aggregation": _auto_select,
    }

    builder = chart_map.get(intent_type, _auto_select)
    try:
        fig = builder(df, intent, metric, dimension)
        if fig is not None:
            fig.update_layout(**_LAYOUT_DEFAULTS)
        return fig
    except Exception as exc:
        _log.error("Chart creation failed: %s", exc)
        return None


# ═══════════════════════════════════════════════════════════════════════════════
# Chart Builders
# ═══════════════════════════════════════════════════════════════════════════════

def _line_chart(df: pd.DataFrame, intent: dict, metric: str, dimension: str) -> go.Figure | None:
    """Line chart for trends and growth."""
    x_col = _resolve_x(df, dimension)
    y_col = _resolve_y(df, metric)
    if x_col is None or y_col is None:
        return None

    fig = px.line(
        df, x=x_col, y=y_col,
        title=_build_title(metric, "Trend", dimension),
        markers=True,
    )
    fig.update_traces(line={"width": 2.5}, marker={"size": 7})
    fig.update_xaxes(title_text=_label(x_col))
    fig.update_yaxes(title_text=_label(y_col))
    return fig


def _horizontal_bar_chart(df: pd.DataFrame, intent: dict, metric: str, dimension: str) -> go.Figure | None:
    """Horizontal bar chart for rankings."""
    x_col = _resolve_y(df, metric)  # value axis
    y_col = _resolve_x(df, dimension)  # label axis
    if x_col is None or y_col is None:
        return None

    # Show top rows sorted
    plot_df = df.head(20).sort_values(x_col, ascending=True)
    fig = px.bar(
        plot_df, x=x_col, y=y_col,
        orientation="h",
        title=_build_title(metric, "Ranking", dimension),
        color=x_col,
        color_continuous_scale="Viridis",
    )
    fig.update_xaxes(title_text=_label(x_col))
    fig.update_yaxes(title_text=_label(y_col))
    fig.update_layout(showlegend=False)
    return fig


def _grouped_bar_chart(df: pd.DataFrame, intent: dict, metric: str, dimension: str) -> go.Figure | None:
    """Grouped bar chart for comparisons."""
    x_col = _resolve_x(df, dimension)
    y_col = _resolve_y(df, metric)
    if x_col is None or y_col is None:
        return None

    # Check for a secondary grouping column
    color_col = _find_color_column(df, x_col, y_col)

    fig = px.bar(
        df.head(30), x=x_col, y=y_col,
        color=color_col,
        barmode="group",
        title=_build_title(metric, "Comparison", dimension),
    )
    fig.update_xaxes(title_text=_label(x_col))
    fig.update_yaxes(title_text=_label(y_col))
    return fig


def _pie_chart(df: pd.DataFrame, intent: dict, metric: str, dimension: str) -> go.Figure | None:
    """Pie chart for contribution analysis."""
    label_col = _resolve_x(df, dimension)
    value_col = _resolve_y(df, metric)
    if label_col is None or value_col is None:
        return None

    fig = px.pie(
        df.head(15), names=label_col, values=value_col,
        title=_build_title(metric, "Contribution", dimension),
        hole=0.4,
    )
    fig.update_traces(textinfo="percent+label", textposition="outside")
    return fig


def _histogram(df: pd.DataFrame, intent: dict, metric: str, dimension: str) -> go.Figure | None:
    """Histogram for distribution analysis."""
    col = _resolve_y(df, metric) or _first_numeric(df)
    if col is None:
        return None

    fig = px.histogram(
        df, x=col,
        title=_build_title(col, "Distribution", ""),
        nbins=30,
    )
    fig.update_xaxes(title_text=_label(col))
    fig.update_yaxes(title_text="Frequency")
    return fig


def _scatter_plot(df: pd.DataFrame, intent: dict, metric: str, dimension: str) -> go.Figure | None:
    """Scatter plot for correlation analysis."""
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    if len(numeric_cols) < 2:
        return None

    x_col, y_col = numeric_cols[0], numeric_cols[1]
    fig = px.scatter(
        df, x=x_col, y=y_col,
        title=f"Correlation: {_label(x_col)} vs {_label(y_col)}",
        trendline="ols" if len(df) >= 3 else None,
    )
    fig.update_xaxes(title_text=_label(x_col))
    fig.update_yaxes(title_text=_label(y_col))
    return fig


def _auto_select(df: pd.DataFrame, intent: dict, metric: str, dimension: str) -> go.Figure | None:
    """Heuristic chart selection when the intent doesn't map cleanly."""
    if df.shape[0] == 1:
        return None  # single row — metric cards are better

    x_col = _resolve_x(df, dimension)
    y_col = _resolve_y(df, metric)

    if x_col is None or y_col is None:
        return None

    # Decide: bar for ≤ 20 categories, line if there's a time-ish dimension
    time_cols = {"year", "month", "quarter", "weeknum", "day", "order_date"}
    if x_col in time_cols:
        return _line_chart(df, intent, metric, dimension)
    if df.shape[0] <= 20:
        return _horizontal_bar_chart(df, intent, metric, dimension)
    return _grouped_bar_chart(df, intent, metric, dimension)


# ═══════════════════════════════════════════════════════════════════════════════
# Internal Helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _resolve_x(df: pd.DataFrame, dimension: str) -> str | None:
    """Find the best column for the X axis (categorical / time)."""
    if dimension and dimension in df.columns:
        return dimension
    # Fall back: first non-numeric column
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            return col
    return df.columns[0] if len(df.columns) > 0 else None


def _resolve_y(df: pd.DataFrame, metric: str) -> str | None:
    """Find the best column for the Y axis (numeric)."""
    # Try common aliases based on metric name
    candidates = [
        f"total_{metric}", f"sum_{metric}", metric,
        f"avg_{metric}", f"count_{metric}",
    ]
    for c in candidates:
        if c in df.columns and pd.api.types.is_numeric_dtype(df[c]):
            return c
    # Fall back: first numeric column
    return _first_numeric(df)


def _first_numeric(df: pd.DataFrame) -> str | None:
    """Return the name of the first numeric column."""
    nums = df.select_dtypes(include="number").columns.tolist()
    return nums[0] if nums else None


def _find_color_column(df: pd.DataFrame, x_col: str, y_col: str) -> str | None:
    """Find a secondary categorical column for colour grouping."""
    for col in df.columns:
        if col not in (x_col, y_col) and not pd.api.types.is_numeric_dtype(df[col]):
            if df[col].nunique() <= 10:
                return col
    return None


def _label(col_name: str) -> str:
    """Convert a snake_case column name to a human-readable title."""
    return col_name.replace("_", " ").title()


def _build_title(metric: str, chart_type: str, dimension: str) -> str:
    """Construct a descriptive chart title."""
    parts = [_label(metric) if metric else "", chart_type]
    if dimension:
        parts.append(f"by {_label(dimension)}")
    return " ".join(p for p in parts if p)
