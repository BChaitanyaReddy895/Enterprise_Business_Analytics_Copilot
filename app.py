"""
Enterprise Business Analytics Copilot — Streamlit Application.

This is the entry point: ``streamlit run app.py``

Orchestrates the full pipeline:
    Input → Validate → Extract Intent → Validate Schema →
    Generate SQL → Validate SQL → Execute → Analytics →
    Chart → Business Insight → Display
"""

import json
import time

import pandas as pd
import streamlit as st

from config import (
    APP_TITLE, APP_ICON, APP_DESCRIPTION, GEMINI_API_KEY,
    TABLE_NAME, EXAMPLE_QUESTIONS, DATABASE_PATH,
)
from database import connect_database, fetch_dataframe, close_connection
from load_data import load_data
from schema import SchemaManager
from validator import validate_user_input
from llm import extract_intent
from sql_generator import generate_and_validate_sql
from analytics import apply_analytics
from charts import create_chart
from response_generator import generate_response
from logger import get_logger
from utils import format_currency, format_number

_log = get_logger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# Page Config & Theme
# ═══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title=APP_TITLE,
    page_icon=APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* ---------- General ---------- */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    /* ---------- Header ---------- */
    .main-header {
        background: linear-gradient(135deg, #4361EE 0%, #7209B7 50%, #F72585 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.4rem;
        font-weight: 700;
        margin-bottom: 0;
    }
    .sub-header {
        color: #6B7280;
        font-size: 1.05rem;
        margin-top: -0.5rem;
        margin-bottom: 1.5rem;
    }

    /* ---------- Metric Cards ---------- */
    .metric-card {
        background: linear-gradient(135deg, #f8f9ff 0%, #eef1ff 100%);
        border: 1px solid #e0e5ff;
        border-radius: 12px;
        padding: 1.2rem 1.4rem;
        text-align: center;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 6px 20px rgba(67, 97, 238, 0.12);
    }
    .metric-label {
        font-size: 0.82rem;
        color: #6B7280;
        text-transform: uppercase;
        letter-spacing: 0.6px;
        font-weight: 600;
    }
    .metric-value {
        font-size: 1.6rem;
        font-weight: 700;
        color: #1F2937;
        margin-top: 0.3rem;
    }

    /* ---------- Confidence Badge ---------- */
    .confidence-high {
        background: #ECFDF5; color: #065F46;
        padding: 0.35rem 1rem; border-radius: 20px;
        font-weight: 600; display: inline-block;
        border: 1px solid #A7F3D0;
    }
    .confidence-medium {
        background: #FFFBEB; color: #92400E;
        padding: 0.35rem 1rem; border-radius: 20px;
        font-weight: 600; display: inline-block;
        border: 1px solid #FDE68A;
    }
    .confidence-low {
        background: #FEF2F2; color: #991B1B;
        padding: 0.35rem 1rem; border-radius: 20px;
        font-weight: 600; display: inline-block;
        border: 1px solid #FECACA;
    }

    /* ---------- Insight Sections ---------- */
    .insight-box {
        background: #F9FAFB;
        border-left: 4px solid #4361EE;
        padding: 1rem 1.3rem;
        border-radius: 0 8px 8px 0;
        margin-bottom: 1rem;
    }
    .insight-box h4 {
        margin-top: 0;
        color: #4361EE;
    }

    /* ---------- Footer ---------- */
    .footer {
        text-align: center;
        color: #9CA3AF;
        font-size: 0.8rem;
        padding: 2rem 0 1rem;
        border-top: 1px solid #F3F4F6;
        margin-top: 3rem;
    }

    /* ---------- Sidebar ---------- */
    .sidebar-section {
        background: #F9FAFB;
        border-radius: 8px;
        padding: 0.8rem 1rem;
        margin-bottom: 0.8rem;
    }

    div[data-testid="stExpander"] details summary p {
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# Startup: Data Loading & Schema Discovery (cached)
# ═══════════════════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner="Loading database…")
def _startup():
    """One-time startup: load data, connect, discover schema."""
    load_data()
    conn = connect_database()
    sm = SchemaManager()
    sm.discover()
    return conn, sm


def _check_prerequisites() -> bool:
    """Verify that the API key is configured."""
    if not GEMINI_API_KEY:
        st.error(
            "⚠️ **GEMINI_API_KEY not found.** "
            "Please add `GEMINI_API_KEY=your_key` to a `.env` file in the project root."
        )
        return False
    return True


# ═══════════════════════════════════════════════════════════════════════════════
# Sidebar
# ═══════════════════════════════════════════════════════════════════════════════

def _render_sidebar(schema_manager: SchemaManager) -> None:
    """Render the sidebar with project info, columns, and examples."""
    with st.sidebar:
        st.markdown(f"## {APP_ICON} {APP_TITLE}")
        st.caption(APP_DESCRIPTION)
        st.divider()

        # Architecture
        with st.expander("🏗️ Architecture", expanded=False):
            st.markdown(
                "```\n"
                "User Question\n"
                "  → Input Validation\n"
                "  → Intent Extraction (LLM)\n"
                "  → Schema Validation\n"
                "  → SQL Generation (LLM)\n"
                "  → SQL Validation\n"
                "  → Query Execution\n"
                "  → Analytics Engine\n"
                "  → Chart Generation\n"
                "  → Business Insight (LLM)\n"
                "  → Response Display\n"
                "```"
            )

        # Dataset Info
        with st.expander("📦 Dataset", expanded=False):
            st.markdown(
                f"- **Table:** `{TABLE_NAME}`\n"
                f"- **Database:** `{DATABASE_PATH.name}`\n"
                f"- **Source:** Global Superstore (retail sales)"
            )

        # Available Columns
        with st.expander("📋 Available Columns", expanded=False):
            columns = schema_manager.available_columns()
            for col in columns:
                st.markdown(f"- `{col}`")

        # Example Questions
        with st.expander("💡 Example Questions", expanded=True):
            for q in EXAMPLE_QUESTIONS:
                if st.button(q, key=f"ex_{q}", use_container_width=True):
                    st.session_state["question_input"] = q

        # Tech Stack
        with st.expander("🛠️ Technology Stack", expanded=False):
            st.markdown(
                "- Python 3.13\n"
                "- Streamlit\n"
                "- SQLite\n"
                "- Pandas\n"
                "- Plotly\n"
                "- Google Gemini API"
            )


# ═══════════════════════════════════════════════════════════════════════════════
# Display Helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _display_metric_cards(df: pd.DataFrame) -> None:
    """Render up to 4 metric cards from the first numeric columns."""
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    if not numeric_cols:
        return

    cols = st.columns(min(len(numeric_cols), 4))
    for i, col_name in enumerate(numeric_cols[:4]):
        with cols[i]:
            value = df[col_name].sum() if len(df) > 1 else df[col_name].iloc[0]
            label = col_name.replace("_", " ").title()
            # Choose formatting
            if any(kw in col_name for kw in ["sales", "profit", "cost", "shipping", "revenue"]):
                formatted = format_currency(value)
            elif "pct" in col_name or "margin" in col_name or "contribution" in col_name:
                formatted = f"{value:.1f}%"
            else:
                formatted = format_number(value)
            st.markdown(
                f'<div class="metric-card">'
                f'<div class="metric-label">{label}</div>'
                f'<div class="metric-value">{formatted}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )


def _display_confidence(confidence: str, detail: str) -> None:
    """Render the confidence badge."""
    css_class = f"confidence-{confidence.lower()}"
    icon = {"High": "🟢", "Medium": "🟡", "Low": "🔴"}.get(confidence, "⚪")
    st.markdown(
        f'<span class="{css_class}">{icon} Confidence: {confidence}</span> '
        f'<span style="color:#6B7280;font-size:0.85rem;">&nbsp;{detail}</span>',
        unsafe_allow_html=True,
    )


def _display_insights(response: dict) -> None:
    """Render the structured business insight sections."""
    if response.get("summary"):
        st.markdown(
            f'<div class="insight-box"><h4>📝 Summary</h4>{response["summary"]}</div>',
            unsafe_allow_html=True,
        )
    if response.get("key_findings"):
        st.markdown(
            f'<div class="insight-box"><h4>🔍 Key Findings</h4>{response["key_findings"]}</div>',
            unsafe_allow_html=True,
        )
    if response.get("recommendations"):
        st.markdown(
            f'<div class="insight-box"><h4>💡 Business Recommendations</h4>{response["recommendations"]}</div>',
            unsafe_allow_html=True,
        )


# ═══════════════════════════════════════════════════════════════════════════════
# Main Pipeline
# ═══════════════════════════════════════════════════════════════════════════════

def _run_pipeline(question: str, conn, schema_manager: SchemaManager) -> None:
    """Execute the full analytics pipeline and display results."""
    start_time = time.time()

    # ── Step 1: Input Validation ─────────────────────────────────────────
    with st.status("🔍 Validating your question…", expanded=False):
        is_valid, error = validate_user_input(question)
        if not is_valid:
            st.warning(error)
            return
        st.write("✅ Input validated.")

    # ── Step 2: Intent Extraction ────────────────────────────────────────
    with st.status("🧠 Understanding your question…", expanded=False):
        try:
            columns = schema_manager.available_columns()
            intent = extract_intent(question, columns)
            st.write(f"✅ Intent: **{intent.get('intent', 'N/A')}**")
            st.write(f"   Metric: `{intent.get('metric')}` | Dimension: `{intent.get('dimension')}`")
        except (RuntimeError, ValueError) as exc:
            st.error(f"Could not understand your question: {exc}")
            _log.error("Intent extraction failed: %s", exc)
            return

    # ── Step 3: SQL Generation & Validation ──────────────────────────────
    with st.status("⚡ Generating SQL query…", expanded=False):
        success, sql, error = generate_and_validate_sql(question, intent, schema_manager)
        if not success:
            st.error(f"SQL generation issue: {error}")
            if sql:
                with st.expander("🔎 Generated SQL (invalid)"):
                    st.code(sql, language="sql")
            return
        st.write("✅ SQL generated and validated.")

    # Show generated SQL in an expander
    with st.expander("🔎 Generated SQL", expanded=False):
        st.code(sql, language="sql")

    # ── Step 4: Execute Query ────────────────────────────────────────────
    with st.status("📊 Executing query…", expanded=False):
        df = fetch_dataframe(conn, sql)
        if df.empty:
            st.warning("The query returned no results. Try rephrasing your question.")
            return
        st.write(f"✅ Retrieved **{len(df)}** rows.")

    # ── Step 5: Analytics Engine ─────────────────────────────────────────
    with st.status("🔬 Computing analytics…", expanded=False):
        df_enriched, analytics_stats = apply_analytics(df, intent)
        st.write("✅ Analytics computed.")

    # ── Step 6: Metric Cards ─────────────────────────────────────────────
    st.markdown("---")
    _display_metric_cards(df_enriched)

    # ── Step 7: Chart ────────────────────────────────────────────────────
    fig = create_chart(df_enriched, intent)
    if fig is not None:
        st.plotly_chart(fig, use_container_width=True)

    # ── Step 8: Data Table ───────────────────────────────────────────────
    with st.expander("📋 Result Data", expanded=False):
        st.dataframe(df_enriched, use_container_width=True, hide_index=True)

    # ── Step 9: Business Insight ─────────────────────────────────────────
    with st.status("📝 Generating business insights…", expanded=True):
        response = generate_response(
            question=question,
            df=df_enriched,
            intent=intent,
            analytics_stats=analytics_stats,
        )
        st.write("✅ Insights ready.")

    st.markdown("---")
    _display_insights(response)

    # ── Step 10: Confidence ──────────────────────────────────────────────
    st.markdown("")
    _display_confidence(response["confidence"], response["confidence_detail"])

    # ── Timing ───────────────────────────────────────────────────────────
    elapsed = time.time() - start_time
    st.caption(f"⏱️ Total processing time: {elapsed:.1f}s")
    _log.info("Pipeline completed in %.1fs for question: %s", elapsed, question[:80])


# ═══════════════════════════════════════════════════════════════════════════════
# Application Entry Point
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    """Main application entry point."""
    # Header
    st.markdown('<p class="main-header">📊 Enterprise Business Analytics Copilot</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">AI-powered insights from your retail sales data — ask anything in plain English.</p>', unsafe_allow_html=True)

    if not _check_prerequisites():
        return

    # Startup
    conn, schema_manager = _startup()

    # Sidebar
    _render_sidebar(schema_manager)

    # Question Input
    question = st.text_input(
        "Ask a business question",
        value=st.session_state.get("question_input", ""),
        placeholder="e.g., Which region generated the highest sales?",
        key="question_box",
        label_visibility="collapsed",
    )

    col1, col2 = st.columns([1, 5])
    with col1:
        analyse_clicked = st.button("🚀 Analyze", type="primary", use_container_width=True)

    # Run pipeline
    if analyse_clicked and question:
        # Clear previous example-button state
        if "question_input" in st.session_state:
            del st.session_state["question_input"]
        _run_pipeline(question, conn, schema_manager)
    elif analyse_clicked and not question:
        st.warning("Please enter a business question first.")

    # Footer
    st.markdown(
        '<div class="footer">'
        'Built with ❤️ using Streamlit, Google Gemini, SQLite & Plotly · '
        'Enterprise Business Analytics Copilot © 2026'
        '</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
else:
    main()
