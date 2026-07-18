# Enterprise Business Analytics Copilot

An AI-powered enterprise assistant capable of answering business analytical questions using Natural Language over structured retail sales data.

## Problem Statement
Business analysts often spend significant time writing SQL queries to extract data, followed by writing Python code to compute analytics, and finally creating presentations to communicate insights. This copilot automates the entire process: converting English to SQL, executing it securely against a database, running deterministic mathematical calculations, and generating professional business insights and charts.

## Architecture

```text
User Question
  ↓
Input Validation (Filters greetings, invalid inputs)
  ↓
Intent Extraction (Gemini LLM → Structured JSON)
  ↓
Schema Validation (Ensures required columns exist)
  ↓
SQL Generation (Gemini LLM → Clean SELECT SQL)
  ↓
SQL Validation (Blocks dangerous keywords/DDL/DML)
  ↓
Query Execution (SQLite execution)
  ↓
Analytics Engine (Pure Python/Pandas mathematical computations)
  ↓
Chart Generation (Plotly visualization selection)
  ↓
Business Insight (Gemini LLM → Narrative generation)
  ↓
Response Display (Streamlit UI with Confidence Score)
```

## Technology Stack
- **Frontend & App Framework**: Streamlit
- **Data Manipulation & Analytics**: Pandas, NumPy
- **Visualization**: Plotly
- **Database**: SQLite3
- **LLM Engine**: Google Gemini API (gemini-2.0-flash)
- **Environment**: Python 3.10+

## Folder Structure
```text
Enterprise_Business_Analytics_Copilot/
├── app.py                  # Main Streamlit application entry point
├── config.py               # Centralized configuration & file paths
├── logger.py               # Custom logging setup
├── utils.py                # Helper functions for string/date/data cleaning
├── load_data.py            # Idempotent CSV to SQLite ingestion
├── database.py             # SQLite connection and execution wrapper
├── schema.py               # In-memory schema discovery & caching
├── validator.py            # Natural language input validation
├── sql_validator.py        # Pre-execution SQL safety validation
├── prompts.py              # Centralized LLM system & user prompts
├── llm.py                  # Gemini API wrapper with retry logic
├── sql_generator.py        # Orchestrates SQL generation & validation
├── analytics.py            # 17+ deterministic Python analytics functions
├── charts.py               # Intent-driven Plotly chart generator
├── response_generator.py   # Business insight & confidence score assembler
├── test_queries.py         # 30-question test suite for pipeline validation
├── requirements.txt        # Python dependencies
├── README.md               # Project documentation
├── .env.example            # Environment variables template
├── assets/                 # App assets (icons, images)
├── logs/                   # Application log files
├── database/               # SQLite database storage (superstore.db)
└── data/                   # Raw data files (superstore.csv)
```

## Installation & Setup

1. **Clone or download the project**.

2. **Create and activate a virtual environment** (optional but recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Environment Variables**:
   Copy `.env.example` to `.env` and configure your Gemini API Key:
   ```bash
   GEMINI_API_KEY=your_gemini_api_key_here
   ```

5. **Import Dataset**:
   Place your `superstore.csv` file inside the `data/` directory. The application will automatically ingest it into a SQLite database upon startup.

## How to Run

Launch the Streamlit interface:
```bash
streamlit run app.py
```

Run the test suite (smoke tests):
```bash
python test_queries.py
```

Run the full test suite (including LLM requests):
```bash
python test_queries.py --full
```

## Features
- **Natural Language to SQL**: Converts business English into highly optimized SQL.
- **Deterministic Analytics**: Uses Python for 17 mathematical computations (growth, margin, ranking, correlation) instead of relying on LLM hallucinations.
- **SQL Safety Check**: Pre-execution validation blocks non-SELECT queries and unknown tables/columns.
- **Automated Visualization**: Dynamically selects the best Plotly chart based on the intent of the query.
- **Confidence Scoring**: Deterministic confidence badge (High/Medium/Low) based on schema match, data availability, and query success.
- **Idempotent Data Loading**: Automatically cleans column names, detects dates, adds date-helper columns (year, month, quarter, weeknum), and handles SQLite indexing.

## Supported Analytics
- Sales & Profit Growth (YoY, MoM, WoW, QoQ)
- Profit Margins & Contribution Percentages
- Moving Averages & Trend Analysis
- Top N / Bottom N Rankings
- Pearson Correlation (e.g., Discount vs. Profit)
- Shipping & Discount Analytics

## Future Enhancements
- **Multi-table joins**: Expand schema discovery to support foreign keys and complex joins.
- **Caching optimization**: Use Redis for distributed caching instead of in-memory Streamlit cache.
- **Role-based Access Control (RBAC)**: Ensure data governance for enterprise users.
- **Export options**: Allow users to download insights and charts as PDF reports.

## License
MIT License
