"""
Test suite for Enterprise Business Analytics Copilot.

Contains 30 realistic business questions with expected intent, metric,
dimension, and chart type. Tests the full pipeline:
    Input Validation → Intent Extraction → Schema Validation →
    SQL Generation → SQL Execution → Analytics → Response → Confidence

Usage:
    python test_queries.py           # Quick smoke test (no LLM)
    python test_queries.py --full    # Full pipeline test (requires Gemini API key)
"""

import sys
import json
from typing import Any

import pandas as pd

# ── Ensure project root is importable ────────────────────────────────────────
sys.path.insert(0, ".")

from config import TABLE_NAME, DATABASE_PATH
from database import connect_database, fetch_dataframe, close_connection
from schema import SchemaManager
from validator import validate_user_input
from sql_validator import validate_sql
from analytics import apply_analytics
from utils import compute_basic_statistics
from logger import get_logger
from load_data import load_data

_log = get_logger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# Test Cases — 30 Business Questions
# ═══════════════════════════════════════════════════════════════════════════════

TEST_CASES: list[dict[str, Any]] = [
    # ── Sales ────────────────────────────────────────────────────────────
    {"question": "Which region generated highest sales?", "intent": "ranking", "metric": "sales", "dimension": "region", "chart": "horizontal_bar"},
    {"question": "Total sales by category", "intent": "comparison", "metric": "sales", "dimension": "category", "chart": "grouped_bar"},
    {"question": "What are the total sales for each year?", "intent": "trend", "metric": "sales", "dimension": "year", "chart": "line"},
    {"question": "Average sales per order", "intent": "aggregation", "metric": "sales", "dimension": None, "chart": None},

    # ── Profit ───────────────────────────────────────────────────────────
    {"question": "Which region has the highest profit?", "intent": "ranking", "metric": "profit", "dimension": "region", "chart": "horizontal_bar"},
    {"question": "Profit margin by category", "intent": "analysis", "metric": "profit", "dimension": "category", "chart": "grouped_bar"},
    {"question": "Top 5 most profitable products", "intent": "ranking", "metric": "profit", "dimension": "product_name", "chart": "horizontal_bar"},
    {"question": "Bottom 5 products by profit", "intent": "ranking", "metric": "profit", "dimension": "product_name", "chart": "horizontal_bar"},

    # ── Category & Sub-category ──────────────────────────────────────────
    {"question": "Sales breakdown by sub-category", "intent": "comparison", "metric": "sales", "dimension": "sub_category", "chart": "grouped_bar"},
    {"question": "Top 3 sub-categories by sales", "intent": "ranking", "metric": "sales", "dimension": "sub_category", "chart": "horizontal_bar"},
    {"question": "Category contribution to total sales", "intent": "contribution", "metric": "sales", "dimension": "category", "chart": "pie"},

    # ── Region & Geography ───────────────────────────────────────────────
    {"question": "Compare East and West region sales", "intent": "comparison", "metric": "sales", "dimension": "region", "chart": "grouped_bar"},
    {"question": "Sales by state", "intent": "comparison", "metric": "sales", "dimension": "state", "chart": "grouped_bar"},
    {"question": "Best performing city by sales", "intent": "ranking", "metric": "sales", "dimension": "city", "chart": "horizontal_bar"},
    {"question": "Highest shipping cost region", "intent": "ranking", "metric": "shipping_cost", "dimension": "region", "chart": "horizontal_bar"},

    # ── Customer Segment ─────────────────────────────────────────────────
    {"question": "Customer segment contribution to sales", "intent": "contribution", "metric": "sales", "dimension": "segment", "chart": "pie"},
    {"question": "Average sales by customer segment", "intent": "comparison", "metric": "sales", "dimension": "segment", "chart": "grouped_bar"},

    # ── Discount ─────────────────────────────────────────────────────────
    {"question": "Average discount by category", "intent": "analysis", "metric": "discount", "dimension": "category", "chart": "grouped_bar"},
    {"question": "Relationship between discount and profit", "intent": "correlation", "metric": "discount", "dimension": "profit", "chart": "scatter"},

    # ── Shipping ─────────────────────────────────────────────────────────
    {"question": "Shipping cost analysis by ship mode", "intent": "analysis", "metric": "shipping_cost", "dimension": "ship_mode", "chart": "grouped_bar"},

    # ── Weekly Trend ─────────────────────────────────────────────────────
    {"question": "Weekly sales trend", "intent": "trend", "metric": "sales", "dimension": "weeknum", "chart": "line"},

    # ── Monthly Trend ────────────────────────────────────────────────────
    {"question": "Monthly sales trend", "intent": "trend", "metric": "sales", "dimension": "month", "chart": "line"},

    # ── Quarterly Trend ──────────────────────────────────────────────────
    {"question": "Quarterly profit trend", "intent": "trend", "metric": "profit", "dimension": "quarter", "chart": "line"},

    # ── Growth ───────────────────────────────────────────────────────────
    {"question": "Year over year sales growth", "intent": "growth", "metric": "sales", "dimension": "year", "chart": "line"},
    {"question": "Monthly sales growth rate", "intent": "growth", "metric": "sales", "dimension": "month", "chart": "line"},

    # ── Top N / Bottom N ─────────────────────────────────────────────────
    {"question": "Top 10 profitable products", "intent": "ranking", "metric": "profit", "dimension": "product_name", "chart": "horizontal_bar"},
    {"question": "Top 10 customers by sales", "intent": "ranking", "metric": "sales", "dimension": "customer_name", "chart": "horizontal_bar"},

    # ── Comparison ───────────────────────────────────────────────────────
    {"question": "Compare Technology and Office Supplies sales", "intent": "comparison", "metric": "sales", "dimension": "category", "chart": "grouped_bar"},
    {"question": "Order priority distribution", "intent": "distribution", "metric": "quantity", "dimension": "order_priority", "chart": "pie"},

    # ── Ranking ──────────────────────────────────────────────────────────
    {"question": "Which country has the highest sales?", "intent": "ranking", "metric": "sales", "dimension": "country", "chart": "horizontal_bar"},
]


# ═══════════════════════════════════════════════════════════════════════════════
# Test Functions
# ═══════════════════════════════════════════════════════════════════════════════

def test_input_validation() -> int:
    """Test that valid questions pass and invalid inputs are rejected."""
    print("\n" + "=" * 60)
    print("TEST: Input Validation")
    print("=" * 60)
    passed = 0
    total = 0

    # Valid questions should pass
    for tc in TEST_CASES:
        total += 1
        is_valid, error = validate_user_input(tc["question"])
        if is_valid:
            passed += 1
        else:
            print(f"  FAIL Should have accepted: '{tc['question']}' — {error}")

    # Invalid inputs should be rejected
    invalid_inputs = [
        "", "   ", "hello", "hi", "good morning", "thanks",
        "12345", "!!!", "?", "ok", "a",
    ]
    for inp in invalid_inputs:
        total += 1
        is_valid, error = validate_user_input(inp)
        if not is_valid:
            passed += 1
        else:
            print(f"  FAIL Should have rejected: '{inp}'")

    print(f"  Result: {passed}/{total} passed")
    return passed == total


def test_schema_discovery() -> int:
    """Test that schema discovery finds the superstore table and columns."""
    print("\n" + "=" * 60)
    print("TEST: Schema Discovery")
    print("=" * 60)

    sm = SchemaManager()
    sm.discover()

    checks = 0
    passed = 0

    # Table exists
    checks += 1
    if sm.table_exists(TABLE_NAME):
        passed += 1
        print(f"  PASS Table '{TABLE_NAME}' found.")
    else:
        print(f"  FAIL Table '{TABLE_NAME}' not found!")

    # Key columns exist
    key_columns = ["sales", "profit", "region", "category", "sub_category",
                    "product_name", "order_date", "year", "month"]
    for col in key_columns:
        checks += 1
        if sm.column_exists(TABLE_NAME, col):
            passed += 1
        else:
            print(f"  FAIL Column '{col}' not found!")

    # Schema description is non-empty
    checks += 1
    desc = sm.get_schema_description()
    if len(desc) > 50:
        passed += 1
        print(f"  PASS Schema description: {len(desc)} chars.")
    else:
        print(f"  FAIL Schema description too short.")

    print(f"  Result: {passed}/{checks} passed")
    return passed == checks


def test_sql_safety() -> int:
    """Test that dangerous SQL is rejected."""
    print("\n" + "=" * 60)
    print("TEST: SQL Safety Validation")
    print("=" * 60)

    sm = SchemaManager()
    sm.discover()

    dangerous_queries = [
        "DROP TABLE superstore",
        "DELETE FROM superstore WHERE 1=1",
        "INSERT INTO superstore VALUES (1,2,3)",
        "UPDATE superstore SET sales=0",
        "ALTER TABLE superstore ADD evil TEXT",
        "TRUNCATE TABLE superstore",
        "CREATE TABLE evil (id INT)",
        "ATTACH DATABASE 'evil.db' AS evil",
        "PRAGMA table_info(superstore)",
    ]

    safe_queries = [
        f"SELECT region, SUM(sales) AS total_sales FROM {TABLE_NAME} GROUP BY region",
        f"SELECT category, AVG(profit) AS avg_profit FROM {TABLE_NAME} GROUP BY category",
    ]

    passed = 0
    total = 0

    for sql in dangerous_queries:
        total += 1
        is_valid, _ = validate_sql(sql, sm)
        if not is_valid:
            passed += 1
        else:
            print(f"  FAIL Should have rejected: '{sql[:50]}'")

    for sql in safe_queries:
        total += 1
        is_valid, error = validate_sql(sql, sm)
        if is_valid:
            passed += 1
        else:
            print(f"  FAIL Should have accepted: '{sql[:50]}' — {error}")

    print(f"  Result: {passed}/{total} passed")
    return passed == total


def test_database_queries() -> int:
    """Test that basic queries execute and return data."""
    print("\n" + "=" * 60)
    print("TEST: Database Query Execution")
    print("=" * 60)

    conn = connect_database()
    passed = 0
    total = 0

    test_sqls = [
        (f"SELECT region, SUM(sales) AS total_sales FROM {TABLE_NAME} GROUP BY region ORDER BY total_sales DESC", 1),
        (f"SELECT category, SUM(profit) AS total_profit FROM {TABLE_NAME} GROUP BY category", 1),
        (f"SELECT year, SUM(sales) AS total_sales FROM {TABLE_NAME} GROUP BY year ORDER BY year", 1),
        (f"SELECT segment, COUNT(*) AS order_count FROM {TABLE_NAME} GROUP BY segment", 1),
    ]

    for sql, min_rows in test_sqls:
        total += 1
        df = fetch_dataframe(conn, sql)
        if not df.empty and len(df) >= min_rows:
            passed += 1
            print(f"  PASS {sql[:60]}… -> {len(df)} rows")
        else:
            print(f"  FAIL {sql[:60]}… -> empty or too few rows")

    close_connection(conn)
    print(f"  Result: {passed}/{total} passed")
    return passed == total


def test_analytics_engine() -> int:
    """Test analytics functions with real data."""
    print("\n" + "=" * 60)
    print("TEST: Analytics Engine")
    print("=" * 60)

    conn = connect_database()
    passed = 0
    total = 0

    # Test ranking
    total += 1
    df = fetch_dataframe(conn, f"SELECT region, SUM(sales) AS total_sales FROM {TABLE_NAME} GROUP BY region ORDER BY total_sales DESC")
    if not df.empty:
        result, stats = apply_analytics(df, {"intent": "ranking", "metric": "sales", "dimension": "region"})
        if "rank" in result.columns and stats.get("top_value", 0) > 0:
            passed += 1
            print(f"  PASS Ranking: top region sales = {stats['top_value']}")
        else:
            print(f"  FAIL Ranking analytics failed.")

    # Test trend
    total += 1
    df = fetch_dataframe(conn, f"SELECT year, SUM(sales) AS total_sales FROM {TABLE_NAME} GROUP BY year ORDER BY year")
    if not df.empty:
        result, stats = apply_analytics(df, {"intent": "trend", "metric": "sales", "dimension": "year"})
        if "direction" in stats:
            passed += 1
            print(f"  PASS Trend: direction = {stats['direction']}, change = {stats['overall_change_pct']}%")
        else:
            print(f"  FAIL Trend analytics failed.")

    # Test contribution
    total += 1
    df = fetch_dataframe(conn, f"SELECT category, SUM(sales) AS total_sales FROM {TABLE_NAME} GROUP BY category")
    if not df.empty:
        result, stats = apply_analytics(df, {"intent": "contribution", "metric": "sales", "dimension": "category"})
        if "contribution_pct" in result.columns:
            passed += 1
            print(f"  PASS Contribution: largest = {stats['largest_contribution_pct']}%")
        else:
            print(f"  FAIL Contribution analytics failed.")

    # Test correlation
    total += 1
    df = fetch_dataframe(conn, f"SELECT discount, profit, sales FROM {TABLE_NAME} LIMIT 500")
    if not df.empty:
        result, stats = apply_analytics(df, {"intent": "correlation", "metric": "discount", "dimension": "profit"})
        if "strongest_pair" in stats:
            passed += 1
            print(f"  PASS Correlation: strongest pair = {stats['strongest_pair']}")
        else:
            print(f"  FAIL Correlation analytics failed.")

    close_connection(conn)
    print(f"  Result: {passed}/{total} passed")
    return passed == total


def test_full_pipeline() -> int:
    """Full pipeline test (requires Gemini API key). Runs 5 selected questions."""
    print("\n" + "=" * 60)
    print("TEST: Full Pipeline (LLM-dependent)")
    print("=" * 60)

    from llm import extract_intent
    from sql_generator import generate_and_validate_sql
    from response_generator import generate_response
    from charts import create_chart

    conn = connect_database()
    sm = SchemaManager()
    sm.discover()

    selected = TEST_CASES[:5]
    passed = 0
    total = len(selected)

    for tc in selected:
        question = tc["question"]
        print(f"\n  -> '{question}'")
        try:
            # Intent
            intent = extract_intent(question, sm.available_columns())
            print(f"    Intent: {intent.get('intent')}")

            # SQL
            success, sql, error = generate_and_validate_sql(question, intent, sm)
            if not success:
                print(f"    FAIL SQL failed: {error}")
                continue
            print(f"    SQL: {sql[:80]}…")

            # Execute
            df = fetch_dataframe(conn, sql)
            if df.empty:
                print(f"    FAIL Query returned empty results.")
                continue
            print(f"    Rows: {len(df)}")

            # Analytics
            df_enriched, stats = apply_analytics(df, intent)

            # Chart
            fig = create_chart(df_enriched, intent)
            print(f"    Chart: {'PASS' if fig else 'skipped'}")

            # Response
            resp = generate_response(question, df_enriched, intent, stats)
            print(f"    Confidence: {resp['confidence']}")

            passed += 1
            print(f"    PASS")

        except Exception as exc:
            print(f"    FAIL Exception: {exc}")

    close_connection(conn)
    print(f"\n  Result: {passed}/{total} passed")
    return passed == total


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    """Run tests."""
    print("=" * 60)
    print("Enterprise Business Analytics Copilot — Test Suite")
    print("=" * 60)

    # Ensure data is loaded
    load_data()

    results: list[tuple[str, bool]] = []

    results.append(("Input Validation", bool(test_input_validation())))
    results.append(("Schema Discovery", bool(test_schema_discovery())))
    results.append(("SQL Safety", bool(test_sql_safety())))
    results.append(("Database Queries", bool(test_database_queries())))
    results.append(("Analytics Engine", bool(test_analytics_engine())))

    # Full pipeline only if --full flag passed
    if "--full" in sys.argv:
        results.append(("Full Pipeline", bool(test_full_pipeline())))
    else:
        print("\n  INFO: Skipping full pipeline test. Run with --full to include LLM tests.")

    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    all_passed = True
    for name, result in results:
        status = "PASS" if result else "FAIL"
        print(f"  {status}  {name}")
        if not result:
            all_passed = False

    print("=" * 60)
    if all_passed:
        print("  All tests passed!")
    else:
        print("  Some tests failed. Check output above.")
    print("=" * 60)

    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
