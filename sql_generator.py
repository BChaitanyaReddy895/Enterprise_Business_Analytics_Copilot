"""
SQL generation orchestration module for Enterprise Business Analytics Copilot.

Coordinates the full SQL generation pipeline:
    1. Calls LLM to generate SQL from question + intent + schema.
    2. Validates the resulting SQL for safety and schema correctness.
    3. Returns the validated SQL or an error message.

This module does NOT execute SQL — that responsibility belongs to the
database module.
"""

from typing import Any

from config import TABLE_NAME
from llm import generate_sql as llm_generate_sql
from logger import get_logger
from schema import SchemaManager
from sql_validator import validate_sql

_log = get_logger(__name__)


def generate_and_validate_sql(
    question: str,
    intent: dict[str, Any],
    schema_manager: SchemaManager,
) -> tuple[bool, str, str]:
    """Generate SQL from a question and validate it before execution.

    Args:
        question: The user's natural language question.
        intent: Structured intent dict from the LLM.
        schema_manager: Discovered schema manager instance.

    Returns:
        A tuple ``(success, sql, error_message)``.
        On success: ``(True, sql_string, "")``.
        On failure: ``(False, "", error_string)``.
    """
    schema_desc = schema_manager.get_schema_description()

    # ── Step 1: Generate SQL via LLM ─────────────────────────────────────
    try:
        sql = llm_generate_sql(
            question=question,
            intent=intent,
            schema_description=schema_desc,
            table_name=TABLE_NAME,
        )
    except RuntimeError as exc:
        _log.error("SQL generation failed: %s", exc)
        return False, "", f"Failed to generate SQL: {exc}"

    if not sql:
        _log.warning("LLM returned empty SQL.")
        return False, "", "The AI could not generate a query for this question."

    # ── Step 2: Validate SQL ─────────────────────────────────────────────
    is_valid, error = validate_sql(sql, schema_manager)
    if not is_valid:
        _log.warning("Generated SQL failed validation: %s", error)
        return False, sql, f"Generated SQL is invalid: {error}"

    _log.info("SQL generated and validated successfully.")
    return True, sql, ""
