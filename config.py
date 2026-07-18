"""
Configuration module for Enterprise Business Analytics Copilot.

Centralizes all application settings, file paths, model configuration,
and environment variable loading. No other module should hardcode paths
or settings.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
load_dotenv()

# ---------------------------------------------------------------------------
# Directory Paths
# ---------------------------------------------------------------------------
BASE_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = BASE_DIR / "data"
DATABASE_DIR: Path = BASE_DIR / "database"
LOGS_DIR: Path = BASE_DIR / "logs"
ASSETS_DIR: Path = BASE_DIR / "assets"

# Ensure directories exist at import time
for _dir in (DATA_DIR, DATABASE_DIR, LOGS_DIR, ASSETS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Data & Database
# ---------------------------------------------------------------------------
CSV_FILE_PATH: Path = DATA_DIR / "superstore.csv"
DATABASE_PATH: Path = DATABASE_DIR / "superstore.db"
TABLE_NAME: str = "superstore"

# ---------------------------------------------------------------------------
# Gemini LLM
# ---------------------------------------------------------------------------
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL_NAME: str = "gemini-1.5-flash"
GEMINI_TEMPERATURE: float = 0.1
GEMINI_MAX_OUTPUT_TOKENS: int = 4096
GEMINI_RETRY_ATTEMPTS: int = 3

# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------
APP_TITLE: str = "Enterprise Business Analytics Copilot"
APP_ICON: str = "📊"
APP_DESCRIPTION: str = (
    "AI-powered enterprise assistant that answers business analytical "
    "questions using Natural Language over structured retail sales data."
)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_FILE: Path = LOGS_DIR / "application.log"
LOG_FORMAT: str = "%(asctime)s | %(levelname)-8s | %(name)-25s | %(message)s"
LOG_DATE_FORMAT: str = "%Y-%m-%d %H:%M:%S"
LOG_MAX_BYTES: int = 5 * 1024 * 1024  # 5 MB
LOG_BACKUP_COUNT: int = 3

# ---------------------------------------------------------------------------
# Index columns for SQLite performance
# ---------------------------------------------------------------------------
INDEX_COLUMNS: list[str] = [
    "order_date",
    "year",
    "month",
    "weeknum",
    "region",
    "category",
    "sub_category",
    "product_name",
]

# ---------------------------------------------------------------------------
# SQL Safety
# ---------------------------------------------------------------------------
DANGEROUS_SQL_KEYWORDS: list[str] = [
    "UPDATE", "DELETE", "INSERT", "DROP", "ALTER",
    "TRUNCATE", "CREATE", "ATTACH", "PRAGMA",
    "EXEC", "EXECUTE", "GRANT", "REVOKE",
]

# ---------------------------------------------------------------------------
# Example Questions (displayed in sidebar)
# ---------------------------------------------------------------------------
EXAMPLE_QUESTIONS: list[str] = [
    "Which region generated highest sales?",
    "Top 10 profitable products.",
    "Monthly sales trend.",
    "Compare East and West region sales.",
    "Average discount by category.",
    "Highest shipping cost region.",
    "Best performing city by sales.",
    "Profit margin by category.",
    "Weekly sales trend.",
    "Customer segment contribution to sales.",
    "Relationship between discount and profit.",
]
