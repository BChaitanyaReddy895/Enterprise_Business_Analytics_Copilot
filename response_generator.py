"""
Response generation module for Enterprise Business Analytics Copilot.

Orchestrates the final user-facing response by:
    1. Computing a deterministic confidence score.
    2. Calling the LLM for a business narrative.
    3. Packaging everything into a structured response dict.
"""

import json
from typing import Any

import pandas as pd

from llm import generate_business_response
from logger import get_logger
from utils import dataframe_to_summary, compute_basic_statistics

_log = get_logger(__name__)


def generate_response(
    question: str,
    df: pd.DataFrame,
    intent: dict[str, Any],
    analytics_stats: dict[str, Any],
    schema_valid: bool = True,
    sql_success: bool = True,
) -> dict[str, Any]:
    """Produce the complete response payload for display.

    Args:
        question: Original user question.
        df: Query result DataFrame (possibly enriched by analytics).
        intent: Structured intent dictionary.
        analytics_stats: Summary statistics from the analytics engine.
        schema_valid: Whether schema validation passed.
        sql_success: Whether SQL execution succeeded.

    Returns:
        A dict with keys:
            ``summary``, ``key_findings``, ``recommendations``,
            ``confidence``, ``confidence_detail``, ``raw_response``.
    """
    confidence, confidence_detail = compute_confidence(
        schema_valid=schema_valid,
        sql_success=sql_success,
        row_count=len(df),
        analytics_stats=analytics_stats,
    )

    # Build data summary for the LLM
    data_summary = dataframe_to_summary(df, max_rows=25)
    basic_stats = compute_basic_statistics(df)

    # Merge analytics stats with basic stats
    combined_stats = {**basic_stats, **analytics_stats}
    stats_text = json.dumps(combined_stats, indent=2, default=str)

    # Call LLM for narrative
    try:
        raw_response = generate_business_response(
            question=question,
            data_summary=data_summary,
            statistics=stats_text,
            row_count=len(df),
        )
    except RuntimeError as exc:
        _log.error("Business response generation failed: %s", exc)
        raw_response = _fallback_response(df, combined_stats)

    # Parse sections from the LLM response
    parsed = _parse_sections(raw_response)

    return {
        "summary": parsed.get("summary", ""),
        "key_findings": parsed.get("key_findings", ""),
        "recommendations": parsed.get("recommendations", ""),
        "confidence": confidence,
        "confidence_detail": confidence_detail,
        "raw_response": raw_response,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Confidence Score
# ─────────────────────────────────────────────────────────────────────────────

def compute_confidence(
    schema_valid: bool,
    sql_success: bool,
    row_count: int,
    analytics_stats: dict[str, Any],
) -> tuple[str, str]:
    """Compute a deterministic confidence score.

    Rules:
        * **High** — schema valid, SQL succeeded, ≥ 5 rows, no error notes.
        * **Medium** — schema valid, SQL succeeded, 1-4 rows or some missing values.
        * **Low** — any failure, 0 rows, or unsupported question.

    Returns:
        ``(confidence_label, explanation_string)``.
    """
    has_note = "note" in analytics_stats

    if not schema_valid:
        return "Low", "Schema validation failed — required columns may be missing."

    if not sql_success:
        return "Low", "SQL execution failed."

    if row_count == 0:
        return "Low", "Query returned no results."

    if has_note:
        return "Medium", f"Partial analysis: {analytics_stats.get('note', '')}"

    if row_count < 5:
        return "Medium", f"Small result set ({row_count} rows) — interpret with caution."

    return "High", "Schema validated, query executed successfully, sufficient data returned."


# ─────────────────────────────────────────────────────────────────────────────
# Internal Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _parse_sections(response: str) -> dict[str, str]:
    """Parse the LLM response into Summary / Key Findings / Recommendations.

    Looks for markdown headers (``**Section:**`` or ``## Section``).
    Falls back to treating the full text as a summary.
    """
    sections: dict[str, str] = {
        "summary": "",
        "key_findings": "",
        "recommendations": "",
    }

    current_section: str | None = None
    buffer: list[str] = []

    for line in response.split("\n"):
        lower = line.lower().strip()
        matched_section = None

        if "summary" in lower and ("**" in line or "##" in line or ":" in lower):
            matched_section = "summary"
        elif "key finding" in lower and ("**" in line or "##" in line or ":" in lower):
            matched_section = "key_findings"
        elif "recommendation" in lower and ("**" in line or "##" in line or ":" in lower):
            matched_section = "recommendations"

        if matched_section is not None:
            # Save previous section
            if current_section and buffer:
                sections[current_section] = "\n".join(buffer).strip()
            current_section = matched_section
            buffer = []
            # If the section header also contains content after a colon, capture it
            parts = line.split(":", 1)
            if len(parts) > 1 and parts[1].strip():
                buffer.append(parts[1].strip())
        else:
            buffer.append(line)

    # Save last section
    if current_section and buffer:
        sections[current_section] = "\n".join(buffer).strip()

    # If nothing was parsed into sections, use the whole response as summary
    if not any(sections.values()):
        sections["summary"] = response.strip()

    return sections


def _fallback_response(df: pd.DataFrame, stats: dict) -> str:
    """Generate a basic response when the LLM is unavailable."""
    lines = ["**Summary**"]
    if df.empty:
        lines.append("The query returned no results.")
    else:
        lines.append(f"The query returned {len(df)} rows across {len(df.columns)} columns.")

    lines.append("\n**Key Findings**")
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    for col in numeric_cols[:5]:
        col_stats = stats.get(col, {})
        if col_stats:
            lines.append(
                f"• {col.replace('_', ' ').title()}: "
                f"Sum = {col_stats.get('sum', 'N/A')}, "
                f"Avg = {col_stats.get('mean', 'N/A')}"
            )

    lines.append("\n**Business Recommendations**")
    lines.append("• Review the data in the results table for detailed analysis.")
    return "\n".join(lines)
