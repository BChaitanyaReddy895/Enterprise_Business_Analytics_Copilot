"""
Input validation module for Enterprise Business Analytics Copilot.

Filters out non-analytical inputs (greetings, empty strings, numeric-only,
punctuation-only, meaningless text) before they reach the LLM pipeline.
"""

import re

from logger import get_logger

_log = get_logger(__name__)

# Greeting patterns — case-insensitive, full-match
_GREETING_PATTERNS: list[str] = [
    r"hi\b.*", r"hello\b.*", r"hey\b.*", r"good\s*(morning|afternoon|evening|night|day).*",
    r"howdy\b.*", r"what'?s?\s*up\b.*", r"sup\b.*",
    r"thanks?\b.*", r"thank\s*you\b.*", r"thx\b.*",
    r"bye\b.*", r"goodbye\b.*", r"see\s*ya\b.*",
    r"ok\b.*", r"okay\b.*", r"sure\b.*", r"yes\b.*", r"no\b.*",
    r"please\b.*", r"help\b.*",
]
_GREETING_RE = re.compile(
    r"^(?:" + "|".join(_GREETING_PATTERNS) + r")$",
    flags=re.IGNORECASE,
)

# Minimum meaningful word count
_MIN_WORD_COUNT: int = 2

# Maximum input length (characters)
_MAX_INPUT_LENGTH: int = 1000


def validate_user_input(query: str) -> tuple[bool, str]:
    """Validate that a user query is a legitimate business analytical question.

    Returns:
        A tuple ``(is_valid, error_message)``. When ``is_valid`` is
        ``True``, ``error_message`` is an empty string.

    Rejection reasons (checked in order):
        1. Empty or whitespace-only.
        2. Exceeds maximum length.
        3. Numeric-only.
        4. Punctuation-only.
        5. Single character.
        6. Greeting / social phrase.
        7. Too few meaningful words.
    """
    # 1. Empty
    if not query or not query.strip():
        _log.info("Rejected input: empty.")
        return False, "Please enter a business analytical question."

    cleaned = query.strip()

    # 2. Too long
    if len(cleaned) > _MAX_INPUT_LENGTH:
        _log.info("Rejected input: too long (%d chars).", len(cleaned))
        return False, (
            f"Your question is too long ({len(cleaned)} characters). "
            f"Please keep it under {_MAX_INPUT_LENGTH} characters."
        )

    # 3. Numeric-only (optionally with spaces/commas/decimals)
    if re.fullmatch(r"[\d\s,.\-+]+", cleaned):
        _log.info("Rejected input: numeric-only.")
        return False, "That looks like a number, not a question. Please ask a business question."

    # 4. Punctuation / symbols only
    if re.fullmatch(r"[^\w\s]+", cleaned):
        _log.info("Rejected input: punctuation-only.")
        return False, "That doesn't look like a question. Please ask a business analytical question."

    # 5. Single character
    if len(cleaned) < 3:
        _log.info("Rejected input: too short.")
        return False, "Your input is too short. Please ask a complete business question."

    # 6. Greeting / social phrase
    if _GREETING_RE.match(cleaned):
        _log.info("Rejected input: greeting/social phrase.")
        return False, (
            "I'm an analytics assistant — I answer business data questions. "
            "Try something like: *Which region generated the highest sales?*"
        )

    # 7. Too few words
    words = cleaned.split()
    if len(words) < _MIN_WORD_COUNT:
        _log.info("Rejected input: only %d word(s).", len(words))
        return False, "Please provide a more detailed business question."

    _log.debug("Input accepted: '%s'", cleaned[:80])
    return True, ""
