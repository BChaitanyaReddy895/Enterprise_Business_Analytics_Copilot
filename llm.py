"""
LLM integration module for Enterprise Business Analytics Copilot.

Wraps all Google Gemini API calls behind three domain-specific functions:
    * extract_intent()   — structured intent from a natural language question
    * generate_sql()     — SELECT query from intent + schema
    * generate_business_response() — narrative insight from query results

Includes retry logic, exception handling, and clean output parsing.
"""

import json
import time
from typing import Any

import google.generativeai as genai

from config import GEMINI_API_KEY, GEMINI_MODEL_NAME, GEMINI_TEMPERATURE, GEMINI_MAX_OUTPUT_TOKENS, GEMINI_RETRY_ATTEMPTS
from logger import get_logger
from prompts import (
    INTENT_EXTRACTION_SYSTEM,
    INTENT_EXTRACTION_USER,
    SQL_GENERATION_SYSTEM,
    SQL_GENERATION_USER,
    BUSINESS_INSIGHT_SYSTEM,
    BUSINESS_INSIGHT_USER,
)
from utils import clean_sql

_log = get_logger(__name__)

# Module-level initialisation flag
_initialised: bool = False


def _ensure_initialised() -> None:
    """Configure the Gemini SDK once with the API key."""
    global _initialised
    if _initialised:
        return
    if not GEMINI_API_KEY:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Please add it to your .env file."
        )
    genai.configure(api_key=GEMINI_API_KEY)
    _initialised = True
    _log.info("Gemini API initialised with model '%s'.", GEMINI_MODEL_NAME)


def _call_gemini(system_prompt: str, user_prompt: str) -> str:
    """Make a single Gemini API call with retry logic.

    Args:
        system_prompt: System-level instruction.
        user_prompt: User-level content.

    Returns:
        The model's text response.

    Raises:
        RuntimeError: After exhausting retries.
    """
    _ensure_initialised()

    model = genai.GenerativeModel(
        model_name=GEMINI_MODEL_NAME,
        system_instruction=system_prompt,
        generation_config=genai.GenerationConfig(
            temperature=GEMINI_TEMPERATURE,
            max_output_tokens=GEMINI_MAX_OUTPUT_TOKENS,
        ),
    )

    last_error: Exception | None = None
    for attempt in range(1 + GEMINI_RETRY_ATTEMPTS):
        try:
            response = model.generate_content(user_prompt)
            text = response.text.strip()
            _log.debug("Gemini response (attempt %d): %s", attempt + 1, text[:300])
            return text
        except Exception as exc:
            last_error = exc
            _log.warning("Gemini call failed (attempt %d): %s", attempt + 1, exc)
            if attempt < GEMINI_RETRY_ATTEMPTS:
                delay = 2 * (2 ** attempt)  # 2s, 4s, 8s
                if "429" in str(exc) or "Quota exceeded" in str(exc):
                    delay = 15  # Free tier limits are 15 RPM, wait for token bucket to refill
                _log.info("Retrying in %d seconds...", delay)
                time.sleep(delay)

    raise RuntimeError(f"Gemini API call failed after retries: {last_error}")


# ─────────────────────────────────────────────────────────────────────────────
# Public Interface
# ─────────────────────────────────────────────────────────────────────────────

def extract_intent(question: str, columns: list[str]) -> dict[str, Any]:
    """Use Gemini to extract structured intent from a natural language question.

    Args:
        question: The user's business question.
        columns: List of available column names in the database.

    Returns:
        A dictionary with keys: intent, metric, dimension, filters,
        aggregation, time_period, limit, sort_order.

    Raises:
        RuntimeError: On API failure.
        ValueError: On unparseable response.
    """
    user_prompt = INTENT_EXTRACTION_USER.format(
        question=question,
        columns=", ".join(columns),
    )
    raw = _call_gemini(INTENT_EXTRACTION_SYSTEM, user_prompt)

    # Strip markdown fences if the model wraps JSON
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
    if cleaned.endswith("```"):
        cleaned = cleaned.rsplit("```", 1)[0]
    cleaned = cleaned.strip()

    try:
        intent = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        _log.error("Failed to parse intent JSON: %s | Raw: %s", exc, raw[:300])
        # Attempt to find JSON object in the response
        start = cleaned.find("{")
        end = cleaned.rfind("}") + 1
        if start != -1 and end > start:
            try:
                intent = json.loads(cleaned[start:end])
            except json.JSONDecodeError:
                raise ValueError(f"Could not parse intent from LLM response: {raw[:200]}") from exc
        else:
            raise ValueError(f"Could not parse intent from LLM response: {raw[:200]}") from exc

    _log.info("Extracted intent: %s", intent)
    return intent


def generate_sql(
    question: str,
    intent: dict[str, Any],
    schema_description: str,
    table_name: str,
) -> str:
    """Use Gemini to generate a SELECT SQL query.

    Args:
        question: Original user question.
        intent: Structured intent dictionary.
        schema_description: Human-readable schema from :class:`SchemaManager`.
        table_name: Target table name.

    Returns:
        A clean SQL string (no fences, no trailing semicolons).

    Raises:
        RuntimeError: On API failure.
    """
    system_prompt = SQL_GENERATION_SYSTEM.format(table_name=table_name)
    user_prompt = SQL_GENERATION_USER.format(
        question=question,
        intent=json.dumps(intent, indent=2),
        schema=schema_description,
    )
    raw = _call_gemini(system_prompt, user_prompt)
    sql = clean_sql(raw)
    _log.info("Generated SQL: %s", sql[:300])
    return sql


def generate_business_response(
    question: str,
    data_summary: str,
    statistics: str,
    row_count: int,
) -> str:
    """Use Gemini to produce a professional business insight narrative.

    Args:
        question: Original user question.
        data_summary: Compact text summary of the query result DataFrame.
        statistics: Computed summary statistics as text.
        row_count: Number of rows in the result.

    Returns:
        Formatted business insight text.

    Raises:
        RuntimeError: On API failure.
    """
    user_prompt = BUSINESS_INSIGHT_USER.format(
        question=question,
        data_summary=data_summary,
        statistics=statistics,
        row_count=row_count,
    )
    response = _call_gemini(BUSINESS_INSIGHT_SYSTEM, user_prompt)
    _log.info("Business response generated (%d chars).", len(response))
    return response
