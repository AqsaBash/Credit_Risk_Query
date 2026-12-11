"""
Northbridge Bank - Credit Risk Natural-Language Query Engine (Streamlit app)

Converted from: Bashir_Credit_Risk_Query_Engine_aligned_10_10_26.ipynb

Workflow (unchanged from the notebook):
    1. Intent classification  -> verified template or generated SQL
    2. Query construction     -> template SQL or LLM-generated read-only SQL
    3. Validation gate        -> read-only / approved tables / EXPLAIN / LLM relevance
    4. One retry (generated SQL only)
    5. Escalation to a human analyst if validation still fails
    6. Execution on a read-only SQLite connection
    7. Business narrative generation
"""

import os
import io
import json
import re
import sqlite3
import contextlib
from datetime import datetime

import numpy as np          # kept from the notebook imports
import pandas as pd
import sqlparse             # kept from the notebook imports
import streamlit as st

from langchain_openai import ChatOpenAI

# ----------------------------------------------------------------------------
# Page configuration
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Northbridge Credit Risk Query Engine",
    page_icon="🏦",
    layout="wide",
)

APP_DIR = os.path.dirname(os.path.abspath(__file__))

# ----------------------------------------------------------------------------
# Credentials / configuration
#   Priority: Streamlit secrets -> environment variables -> config.json
#   (config.json is the notebook's original mechanism)
# ----------------------------------------------------------------------------
def _load_config_json():
    for path in (os.path.join(APP_DIR, "config.json"), "config.json"):
        if os.path.exists(path):
            try:
                with open(path, "r") as file:
                    return json.load(file)
            except Exception:
                return {}
    return {}


def get_setting(name, default=None):
    try:
        if name in st.secrets:
            return st.secrets[name]
    except Exception:
        pass
    if os.environ.get(name):
        return os.environ[name]
    return _load_config_json().get(name, default)


OPENAI_API_KEY = get_setting("OPENAI_API_KEY")
OPENAI_API_BASE = get_setting("OPENAI_BASE_URL")
DB_FILE = get_setting("DB_PATH", "credit_risk_portfolio.db")
AUDIT_LOG_PATH = get_setting("AUDIT_LOG_PATH", os.path.join(APP_DIR, "audit_log.jsonl"))

st.title("🏦 Northbridge Bank - Credit Risk Query Engine")
st.caption(
    "Ask routine commercial-lending portfolio questions in plain English. "
    "Every answer shows the SQL used, the raw data returned and a validation status. "
    "Read-only access | Verified templates first | Human escalation for anything unsafe."
)

if not OPENAI_API_KEY:
    st.error(
        "OPENAI_API_KEY was not found. Add it to `.streamlit/secrets.toml`, "
        "set it as an environment variable, or provide it in `config.json`."
    )
    st.stop()

# Store API credentials in environment variables (as in the notebook)
os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY
if OPENAI_API_BASE:
    os.environ["OPENAI_BASE_URL"] = OPENAI_API_BASE


# ----------------------------------------------------------------------------
# LLM setup
# ----------------------------------------------------------------------------
@st.cache_resource
def get_llms():
    primary = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    evaluator = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    return primary, evaluator


llm, evaluator_llm = get_llms()


# ----------------------------------------------------------------------------
# Database loading (read-only)
# ----------------------------------------------------------------------------
def _resolve_db_path(db_file):
    if os.path.exists(db_file):
        return os.path.abspath(db_file)
    candidate = os.path.join(APP_DIR, db_file)
    if os.path.exists(candidate):
        return candidate
    return None


@st.cache_resource
def get_connection(db_path):
    # Read-only URI connection; check_same_thread=False because Streamlit
    # runs script reruns in worker threads.
    return sqlite3.connect(
        f"file:{os.path.abspath(db_path)}?mode=ro",
        uri=True,
        check_same_thread=False,
    )


_resolved_db = _resolve_db_path(DB_FILE)
if _resolved_db is None:
    st.error(
        f"Database file `{DB_FILE}` was not found. Place `credit_risk_portfolio.db` "
        "next to `app.py` (or set DB_PATH)."
    )
    st.stop()

conn = get_connection(_resolved_db)


# ----------------------------------------------------------------------------
# Database schema supplied to the LLM prompts
# ----------------------------------------------------------------------------
database_schema = """
sector_master:
  sector_code (TEXT, PK): internal sector identifier (e.g., SEC_RE, SEC_INFRA)
  sector_name (TEXT): human-readable sector name (e.g., Real Estate, Infrastructure)
  naics_code (TEXT): NAICS industry classification code
  naics_description (TEXT): NAICS code description
  is_sensitive_sector (INTEGER): 1 if sensitive sector, 0 otherwise

loan_master:
  loan_account_number (TEXT, PK): unique loan identifier
  borrower_id (TEXT): borrower identifier (joins to borrower_rating.borrower_id)
  borrower_name (TEXT): registered legal name of the borrower
  borrower_type (TEXT): entity type (C-Corporation, S-Corporation, LLC, LP, Partnership, Sole Proprietorship)
  group_name (TEXT): business group affiliation, NULL if standalone
  state (TEXT): state of registered office
  product_type (TEXT): Term Loan, Working Capital, Cash Credit, Overdraft, Bill Discounting, Letter of Credit
  loan_category (TEXT): Corporate, Mid-Corporate, SME
  sector_code (TEXT, FK): joins to sector_master.sector_code
  sanctioned_amount (REAL): original approved loan amount in USD
  disbursed_amount (REAL): total amount disbursed in USD
  outstanding_principal (REAL): current principal outstanding in USD
  outstanding_interest (REAL): accrued interest outstanding in USD
  total_outstanding (REAL): outstanding_principal + outstanding_interest in USD
  interest_rate (REAL): current interest rate as percentage
  rate_type (TEXT): Fixed, Floating, MCLR-linked, Repo-linked
  sanction_date (DATE): date of original sanction
  maturity_date (DATE): contractual maturity date
  repayment_frequency (TEXT): Monthly, Quarterly, Bullet
  branch_code (TEXT): originating branch identifier
  branch_name (TEXT): originating branch name
  relationship_manager (TEXT): assigned relationship manager name
  is_consortium (INTEGER): 1 if consortium loan, 0 otherwise
  is_restructured (INTEGER): 1 if restructured, 0 otherwise
  restructuring_date (DATE): date of last restructuring, NULL if not restructured
  is_secured (INTEGER): 1 if secured, 0 if unsecured
  days_past_due (INTEGER): current maximum days past due for the loan
  asset_classification (TEXT): Pass, Special Mention, Substandard, Doubtful, Loss
  classification_date (DATE): date current classification was assigned

borrower_rating:
  rating_id (INTEGER, PK): auto-increment identifier
  borrower_id (TEXT, FK): joins to loan_master.borrower_id
  rating_date (DATE): date of rating assessment
  internal_rating (TEXT): bank's internal rating grade (AAA through D, 18-grade scale)
  previous_rating (TEXT): rating grade from prior assessment
  rating_direction (TEXT): Upgraded, Downgraded, Maintained
  external_rating_agency (TEXT): S&P, Moody's, Fitch, DBRS Morningstar, Kroll, or NULL
  external_rating (TEXT): external agency rating
  pd_estimate (REAL): probability of default (decimal, e.g., 0.02 for 2%)
  rating_model_version (TEXT): internal rating model version

provisioning:
  provision_id (INTEGER, PK): auto-increment identifier
  loan_account_number (TEXT, FK): joins to loan_master.loan_account_number
  reporting_date (DATE): quarter-end reporting date
  ifrs9_stage (INTEGER): IFRS 9 stage (1, 2, or 3)
  stage_rationale (TEXT): reason for stage assignment
  pd_12_month (REAL): 12-month probability of default
  pd_lifetime (REAL): lifetime probability of default
  lgd_estimate (REAL): loss given default (decimal)
  ead_amount (REAL): exposure at default in USD
  ecl_amount (REAL): expected credit loss in USD
  provision_held (REAL): provision amount held in USD
  provision_coverage_ratio (REAL): provision_held / total_outstanding * 100
  is_individually_assessed (INTEGER): 1 if individually assessed, 0 if modeled

Available reporting_date values in provisioning: 2024-12-31, 2025-03-31, 2025-06-30, 2025-09-30
Available rating_date values in borrower_rating: 2024-09-30, 2024-12-31, 2025-03-31, 2025-06-30, 2025-09-30
Latest reporting_date: 2025-09-30
Latest rating_date: 2025-09-30
NPA definition: asset_classification IN ('Substandard', 'Doubtful', 'Loss')
"""


# ----------------------------------------------------------------------------
# Ground-truth test cases (test_queries.csv content from the notebook)
# ----------------------------------------------------------------------------
ground_truth = pd.DataFrame([
    {
        "Test Case": "TC-01",
        "User Query": "How much of our book is in real estate, and how much of that is non-performing?",
        "Expected Route": "verified",
        "Expected Query ID": "VQ1",
        "Expected Answer": "Real Estate outstanding ~$1,195M, NPA ~$89.9M"
    },
    {
        "Test Case": "TC-02",
        "User Query": "Show me how our overdue book is distributed across DPD buckets.",
        "Expected Route": "verified",
        "Expected Query ID": "VQ8",
        "Expected Answer": "5 DPD buckets, 90+ has 49 loans / $1,183M"
    },
    {
        "Test Case": "TC-03",
        "User Query": "List every restructured loan, flag which are impaired, and show the overall impaired percentage.",
        "Expected Route": "generated",
        "Expected Query ID": None,
        "Expected Answer": "35 restructured, 24 impaired (68.6%)"
    },
    {
        "Test Case": "TC-04",
        "User Query": "Show me the average interest rate by sector, sorted from highest to lowest.",
        "Expected Route": "generated",
        "Expected Query ID": None,
        "Expected Answer": "10 sectors with average interest rates"
    },
    {
        "Test Case": "TC-05",
        "User Query": "How has the Stage 3 book size and its expected credit loss moved over the last four quarters?",
        "Expected Route": "generated",
        "Expected Query ID": None,
        "Expected Answer": "Stage 3 EAD/ECL trend over 4 quarters"
    }
])


# ----------------------------------------------------------------------------
# Verified Query Template Library
# ----------------------------------------------------------------------------
# VQ1: Sector-wise Outstanding and NPA Breakdown
sql_1 = """
SELECT
    sm.sector_name AS sector,
    ROUND(SUM(lm.total_outstanding) / 1000000.0, 3)
        AS total_outstanding_millions,
    ROUND(
        SUM(
            CASE
                WHEN lm.asset_classification IN
                     ('Substandard', 'Doubtful', 'Loss')
                THEN lm.total_outstanding
                ELSE 0
            END
        ) / 1000000.0,
        3
    ) AS npa_outstanding_millions
FROM loan_master AS lm
JOIN sector_master AS sm
    ON lm.sector_code = sm.sector_code
GROUP BY sm.sector_code, sm.sector_name
ORDER BY SUM(lm.total_outstanding) DESC;
"""

# VQ2: Portfolio Outstanding by Loan Category
sql_2 = """
SELECT
    loan_category,
    COUNT(*) AS loan_count,
    ROUND(SUM(total_outstanding) / 1000000.0, 3)
        AS total_outstanding_millions
FROM loan_master
GROUP BY loan_category
ORDER BY SUM(total_outstanding) DESC;
"""

# VQ3: IFRS 9 Stage-wise ECL Summary
sql_3 = """SELECT
    ifrs9_stage,
    COUNT(DISTINCT loan_account_number) AS loan_count,
    ROUND(SUM(ead_amount) / 1000000.0, 3)
        AS total_ead_millions,
    ROUND(SUM(ecl_amount) / 1000000.0, 3)
        AS total_ecl_millions
FROM provisioning
WHERE reporting_date = '2025-09-30'
GROUP BY ifrs9_stage
ORDER BY ifrs9_stage;"""

# VQ4: Provision Coverage Ratio by Sector
sql_4 = """SELECT
    sm.sector_name AS sector,
    ROUND(AVG(p.provision_coverage_ratio), 4)
        AS average_provision_coverage_ratio
FROM provisioning AS p
JOIN loan_master AS lm
    ON p.loan_account_number = lm.loan_account_number
JOIN sector_master AS sm
    ON lm.sector_code = sm.sector_code
WHERE p.reporting_date = '2025-09-30'
GROUP BY sm.sector_code, sm.sector_name
ORDER BY AVG(p.provision_coverage_ratio) DESC;"""

# VQ5: Top 10 Loan Exposures
sql_5 = """SELECT
    lm.borrower_name,
    sm.sector_name AS sector,
    ROUND(lm.total_outstanding / 1000000.0, 3)
        AS outstanding_millions,
    lm.asset_classification
FROM loan_master AS lm
JOIN sector_master AS sm
    ON lm.sector_code = sm.sector_code
ORDER BY lm.total_outstanding DESC
LIMIT 10;"""

# VQ6: Top 5 Business Group Exposures
sql_6 = """SELECT
    group_name,
    COUNT(*) AS loan_count,
    ROUND(SUM(total_outstanding) / 1000000.0, 3)
        AS total_outstanding_millions
FROM loan_master
WHERE group_name IS NOT NULL
  AND TRIM(group_name) <> ''
GROUP BY group_name
ORDER BY SUM(total_outstanding) DESC
LIMIT 5;"""

# VQ7: All Overdue Loan Accounts
sql_7 = """SELECT
    lm.loan_account_number,
    lm.borrower_name,
    sm.sector_name AS sector,
    ROUND(lm.total_outstanding / 1000000.0, 3)
        AS outstanding_millions,
    lm.days_past_due,
    lm.asset_classification
FROM loan_master AS lm
JOIN sector_master AS sm
    ON lm.sector_code = sm.sector_code
WHERE lm.days_past_due > 0
ORDER BY lm.days_past_due DESC;"""

# VQ8: DPD Bucket Distribution
sql_8 = """SELECT
    CASE
        WHEN days_past_due = 0 THEN '0 (Current)'
        WHEN days_past_due BETWEEN 1 AND 30 THEN '1-30'
        WHEN days_past_due BETWEEN 31 AND 60 THEN '31-60'
        WHEN days_past_due BETWEEN 61 AND 90 THEN '61-90'
        WHEN days_past_due > 90 THEN '90+'
    END AS dpd_bucket,
    COUNT(*) AS loan_count,
    ROUND(SUM(total_outstanding) / 1000000.0, 3)
        AS total_outstanding_millions
FROM loan_master
WHERE days_past_due >= 0
GROUP BY
    CASE
        WHEN days_past_due = 0 THEN '0 (Current)'
        WHEN days_past_due BETWEEN 1 AND 30 THEN '1-30'
        WHEN days_past_due BETWEEN 31 AND 60 THEN '31-60'
        WHEN days_past_due BETWEEN 61 AND 90 THEN '61-90'
        WHEN days_past_due > 90 THEN '90+'
    END
ORDER BY
    CASE
        WHEN days_past_due = 0 THEN 1
        WHEN days_past_due BETWEEN 1 AND 30 THEN 2
        WHEN days_past_due BETWEEN 31 AND 60 THEN 3
        WHEN days_past_due BETWEEN 61 AND 90 THEN 4
        WHEN days_past_due > 90 THEN 5
    END;
"""

# VQ9: Latest Rating Downgrades
sql_9 = """SELECT
    borrower_id,
    previous_rating,
    internal_rating,
    pd_estimate
FROM borrower_rating
WHERE rating_date = '2025-09-30'
  AND rating_direction = 'Downgraded'
ORDER BY pd_estimate DESC;"""

# VQ10: ECL Trend Across Reporting Quarters
sql_10 = """SELECT
    reporting_date,
    ROUND(SUM(ecl_amount) / 1000000.0, 3)
        AS total_ecl_millions
FROM provisioning
GROUP BY reporting_date
ORDER BY reporting_date;"""

verified_query_library = {
    'VQ1': {
        'description': 'Sector-wise total outstanding and NPA amount breakdown across all sectors',
        'sql': sql_1
    },
    'VQ2': {
        'description': 'Total portfolio outstanding broken down by loan category (Corporate, Mid-Corporate, SME)',
        'sql': sql_2
    },
    'VQ3': {
        'description': 'IFRS 9 stage-wise summary showing loan count, exposure at default, and expected credit loss for the latest quarter',
        'sql': sql_3
    },
    'VQ4': {
        'description': 'Average provision coverage ratio by sector for the latest reporting quarter',
        'sql': sql_4
    },
    'VQ5': {
        'description': 'Top 10 largest loan exposures by outstanding amount at the borrower level',
        'sql': sql_5
    },
    'VQ6': {
        'description': 'Top 5 largest exposures aggregated at the business group level',
        'sql': sql_6
    },
    'VQ7': {
        'description': 'All overdue loan accounts with their days past due and asset classification',
        'sql': sql_7
    },
    'VQ8': {
        'description': 'Distribution of loans across days-past-due buckets showing aging profile of the portfolio',
        'sql': sql_8
    },
    'VQ9': {
        'description': 'Borrowers whose internal rating was downgraded in the latest rating cycle',
        'sql': sql_9
    },
    'VQ10': {
        'description': 'Expected credit loss trend across all reporting quarters showing provisioning movement over time',
        'sql': sql_10
    }
}

# Expected row counts used to validate the ten verified templates
expected_rows = {
    'VQ1': 10,
    'VQ2': 3,
    'VQ3': 3,
    'VQ4': 10,
    'VQ5': 10,
    'VQ6': 5,
    'VQ7': 160,
    'VQ8': 5,
    'VQ9': 67,
    'VQ10': 4
}


# ----------------------------------------------------------------------------
# Tool 1: Intent Classification
# ----------------------------------------------------------------------------
def classify_intent(user_query):
    prompt = f"""
You are an intent classifier for Northbridge Bank's internal credit-risk
query engine.

Available verified query templates:
{json.dumps(
    [{"query_id": k, "description": v["description"]}
     for k, v in verified_query_library.items()],
    indent=2
)}

User question:
{user_query}

Instructions:
1. Select a verified template ONLY when its description directly matches
   the user's requested information.
2. If no template clearly matches, select "generated".
3. Never invent a query_id.
4. Return ONLY valid JSON in this exact format:
   {{
     "route": "verified" or "generated",
     "query_id": "VQ1" or null,
     "reason": "brief explanation"
   }}
"""
    try:
        result = llm.invoke(prompt).content.strip()
        result = re.sub(r"```(?:json)?|```", "", result).strip()
        classification = json.loads(result)

        if classification.get("route") == "verified":
            query_id = classification.get("query_id")
            if query_id not in verified_query_library:
                return {
                    "route": "generated",
                    "query_id": None,
                    "reason": "Invalid template ID returned."
                }

        if classification.get("route") not in ["verified", "generated"]:
            raise ValueError("Invalid route.")

        return classification

    except Exception as e:
        return {
            "route": "generated",
            "query_id": None,
            "reason": f"Classification fallback: {str(e)}"
        }


# ----------------------------------------------------------------------------
# Tool 2: Query Generation
# ----------------------------------------------------------------------------
def generate_query(user_query, schema_context):
    """Generate one read-only SQLite SELECT query grounded in the supplied schema."""
    prompt = f"""
You are a read-only SQL generation assistant for Northbridge Bank.

Database schema:
{schema_context}

User question:
{user_query}

Requirements:
- Generate exactly ONE SQLite SELECT query (a WITH ... SELECT is allowed).
- Use only tables and columns present in the supplied schema.
- Use appropriate joins, filters, and aggregations.
- Apply the supplied NPA definition when the question asks about NPA.
- Use the latest reporting date when the question asks for the latest quarter.
- Do not confuse IFRS 9 Stage 3 with NPA classification.
- Do not generate INSERT, UPDATE, DELETE, DROP, ALTER, CREATE, PRAGMA, or ATTACH.
- Do not generate multiple SQL statements.
- Return SQL only, without markdown or explanation.
"""
    response = llm.invoke(prompt).content.strip()
    response = re.sub(r"```(?:sql)?|```", "", response).strip()
    return response


# ----------------------------------------------------------------------------
# Tool 3: Query Validation
# ----------------------------------------------------------------------------
def validate_query(sql, user_query=None, db_connection=None):
    """Basic read-only, approved-table, SQLite syntax, and relevance checks."""
    errors = []

    if not isinstance(sql, str) or not sql.strip():
        return False, ["SQL query is empty."]

    cleaned_sql = re.sub(r"```(?:sql)?|```", "", sql.strip()).strip()

    # Permit one optional trailing semicolon, but reject multiple statements.
    if ";" in cleaned_sql.rstrip(";"):
        errors.append("Multiple SQL statements are not permitted.")
    cleaned_sql = cleaned_sql.rstrip(";").strip()

    if not re.match(r"^(SELECT|WITH)\b", cleaned_sql, re.IGNORECASE):
        errors.append("Only SELECT or WITH queries are permitted.")

    forbidden = [
        "INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "CREATE",
        "REPLACE", "TRUNCATE", "ATTACH", "DETACH", "PRAGMA",
        "VACUUM", "REINDEX"
    ]
    for keyword in forbidden:
        if re.search(rf"\b{keyword}\b", cleaned_sql, re.IGNORECASE):
            errors.append(f"Forbidden SQL keyword detected: {keyword}")

    approved_tables = {
        "loan_master", "sector_master", "borrower_rating", "provisioning"
    }
    referenced_tables = set(re.findall(
        r"\b(?:FROM|JOIN)\s+([A-Za-z_][A-Za-z0-9_]*)",
        cleaned_sql,
        re.IGNORECASE
    ))
    unauthorized = referenced_tables - approved_tables
    if unauthorized:
        errors.append(f"Unauthorized tables referenced: {sorted(unauthorized)}")
    if not referenced_tables:
        errors.append("No approved database table was identified.")

    # Use the pipeline's connection when supplied; otherwise use the app connection.
    connection = db_connection if db_connection is not None else conn
    if not errors:
        try:
            connection.execute("EXPLAIN QUERY PLAN " + cleaned_sql)
        except Exception as e:
            errors.append(f"SQL syntax or schema validation failed: {str(e)}")

    if not errors and user_query:
        relevance_prompt = f"""
User question: {user_query}
Candidate SQL: {cleaned_sql}
Does this SQL correctly answer the question using appropriate tables,
metrics, filters, dates, and aggregations? Return only YES or NO.
"""
        try:
            relevance = llm.invoke(relevance_prompt).content.strip().upper()
            if not relevance.startswith("YES"):
                errors.append("SQL does not appear relevant to the user question.")
        except Exception as e:
            errors.append(f"SQL relevance check failed: {str(e)}")

    return len(errors) == 0, errors


# ----------------------------------------------------------------------------
# Tool 4: Retry Generation
# ----------------------------------------------------------------------------
def retry_generation(user_query, failed_sql, error_message, schema_context):
    """Generate one corrected read-only query after a failed validation attempt."""
    prompt = f"""
You are correcting a failed SQLite query for Northbridge Bank.

Database schema:
{schema_context}

Original user question:
{user_query}

Failed SQL:
{failed_sql}

Validation or execution error:
{error_message}

Correct the SQL while preserving the original question's intent.
Return exactly one read-only SQLite SELECT query (WITH ... SELECT is allowed).
Use only the supplied schema. Do not return multiple statements, modifications,
markdown, or explanations. Return SQL only.
"""
    response = llm.invoke(prompt).content.strip()
    response = re.sub(r"```(?:sql)?|```", "", response).strip()
    return response


# ----------------------------------------------------------------------------
# Tool 5: Query Execution
# ----------------------------------------------------------------------------
def execute_query(validated_sql, db_connection):
    '''
    Executes a gate-passed SQL query and returns the result as a DataFrame.

    Parameters:
    - validated_sql (str): SQL query that has passed all validation checks.
    - db_connection: Read-only SQLite connection object.

    Returns:
    - dict: Contains 'dataframe' (pandas DataFrame), 'reasonable' (bool),
            and 'warnings' (list of warning strings).
    '''

    result = {
        'dataframe': None,
        'reasonable': True,
        'warnings': []
    }

    df = pd.read_sql_query(validated_sql, db_connection)
    result['dataframe'] = df

    # Reasonableness checks
    if df.empty:
        result['warnings'].append('Query returned an empty result')

    for col in df.select_dtypes(include='number').columns:
        if (df[col] < 0).any() and 'deviation' not in col.lower() and 'change' not in col.lower():
            result['warnings'].append(f'Column {col} contains negative values')
        if df[col].isnull().any():
            null_count = df[col].isnull().sum()
            if null_count > len(df) * 0.5:
                result['warnings'].append(f'Column {col} has {null_count} null values')

    if len(result['warnings']) > 2:
        result['reasonable'] = False

    return result


# ----------------------------------------------------------------------------
# Tool 6: Response Generation
# ----------------------------------------------------------------------------
def generate_response(user_question, dataframe, route, query_id=None):
    """Generate a concise business response grounded only in the query results."""
    if dataframe is None or dataframe.empty:
        return "No matching records were found for this question. Please review the filters or rephrase the question."

    results = dataframe.head(50).to_string(index=False)
    response_prompt = f"""
You are a credit-risk analyst supporting Northbridge Bank.

User question: {user_question}
Query route: {route}
Verified template ID: {query_id}
Query results (up to 50 rows):
{results}

Instructions:
- Answer the user's question using only the supplied results.
- Highlight relevant figures, trends, and risk indicators.
- Include units and reporting dates when available.
- Do not invent facts or figures.
- Do not expose unnecessary borrower-identifying information.
- Distinguish IFRS 9 Stage 3 from NPA classification.
- State when the supplied results are insufficient to answer the question.
- Use concise, professional business language.
"""
    return evaluator_llm.invoke(response_prompt).content.strip()


# ----------------------------------------------------------------------------
# Pipeline orchestration
# ----------------------------------------------------------------------------
def run_pipeline(user_question, db_connection, query_library, schema_context, verbose=True):
    """Run classification, query construction, validation, execution, and response generation."""
    log = {
        "user_question": user_question, "route": None, "query_id": None,
        "match_reason": None, "candidate_sql": None, "gate_result": None,
        "retry_used": False, "escalated": False, "executed_sql": None,
        "row_count": None, "confidence": None, "narrative": None
    }

    try:
        # 1. Intent classification
        classification = classify_intent(user_question)
        log["route"] = classification.get("route", "generated")
        log["query_id"] = classification.get("query_id")
        log["match_reason"] = classification.get("reason")
        if verbose:
            print(f"[1] Intent Classification: route={log['route']}, query_id={log['query_id']}")
            print(f"    Reason: {log['match_reason']}")

        # 2. Query construction
        if log["route"] == "verified" and log["query_id"] in query_library:
            candidate_sql = query_library[log["query_id"]]["sql"]
        else:
            log["route"] = "generated"
            log["query_id"] = None
            candidate_sql = generate_query(user_question, schema_context)
        log["candidate_sql"] = candidate_sql
        if verbose:
            print("[2] Query Construction completed.")

        # 3. Validation
        passed, errors = validate_query(candidate_sql, user_question, db_connection)
        gate = {"passed": passed, "details": errors,
                "failed_check": "SQL validation" if errors else None}
        log["gate_result"] = gate
        if verbose:
            print(f"[3] Validation Gate: passed={passed}")
            if errors:
                print(f"    Details: {errors}")

        # 4. One retry is permitted only for generated SQL.
        if not passed and log["route"] == "generated":
            if verbose:
                print("[4] Retrying generated SQL once...")
            candidate_sql = retry_generation(
                user_question, candidate_sql, str(errors), schema_context
            )
            log["candidate_sql"] = candidate_sql
            log["retry_used"] = True
            passed, errors = validate_query(candidate_sql, user_question, db_connection)
            gate = {"passed": passed, "details": errors,
                    "failed_check": "Retry validation" if errors else None}
            log["gate_result"] = gate
            if verbose:
                print(f"    Retry validation: passed={passed}")
                if errors:
                    print(f"    Details: {errors}")

        # 5. Escalate if validation fails.
        if not passed:
            log["escalated"] = True
            log["confidence"] = "ESCALATED"
            log["narrative"] = (
                "The query could not be safely validated and requires human review. "
                f"Validation details: {errors}"
            )
            if verbose:
                print("[!] Query escalated to human review.")
            return {"log": log, "dataframe": None, **log}

        # 6. Execute the validated query.
        log["executed_sql"] = candidate_sql
        exec_result = execute_query(candidate_sql, db_connection)
        df = exec_result["dataframe"]
        log["row_count"] = len(df)
        if verbose:
            print(f"[5] Execution completed: {len(df)} rows returned.")
            if exec_result.get("warnings"):
                print(f"    Warnings: {exec_result['warnings']}")

        # 7. Generate the business response.
        log["narrative"] = generate_response(
            user_question, df, log["route"], log["query_id"]
        )
        # This is a validation status, not a calibrated probability.
        log["confidence"] = "VALIDATED"
        if verbose:
            print("[6] Response Generation completed.")
            print("    Validation status: VALIDATED")
        return {"log": log, "dataframe": df, **log}

    except Exception as e:
        log["escalated"] = True
        log["confidence"] = "ESCALATED"
        log["narrative"] = f"The pipeline encountered an error and requires human review. Error: {str(e)}"
        if verbose:
            print(f"[!] Pipeline error: {str(e)}")
        return {"log": log, "dataframe": None, **log}


# ----------------------------------------------------------------------------
# Streamlit helpers (UI-only; pipeline logic above is unchanged)
# ----------------------------------------------------------------------------
# The five test-case questions exactly as they were run in the notebook.
NOTEBOOK_TEST_QUERIES = [
    ground_truth["User Query"].iloc[0],
    """
Show the average interest rate charged on loans
for each industry sector, along with the number of loans.
""".strip(),
    """
Identify all restructured loans and indicate which ones are impaired.
Show the borrower name, loan account number, asset classification,
latest IFRS 9 stage, and whether the loan is impaired.
Use the latest available provisioning reporting date.
Include all restructured loans, including those that are not Stage 3.
""".strip(),
    """
Compare the average interest rate charged across all industry sectors.
Show the sector name, average interest rate, and number of loans.
Sort the results from the highest average interest rate to the lowest.
""".strip(),
    """
Analyze the trend in IFRS 9 Stage 3 exposures over time.
For each reporting date, show the number of distinct loan accounts,
total Exposure at Default (EAD), and total Expected Credit Loss (ECL).
Include only Stage 3 records and sort the results by reporting date
from earliest to latest.
""".strip(),
]

NOTEBOOK_TEST_LABELS = [
    "TC1 - Sector-specific NPA question",
    "TC2 - Average interest rate by sector (with loan counts)",
    "TC3 - Restructured portfolio analysis",
    "TC4 - Sector interest-rate comparison",
    "TC5 - Stage 3 trend over quarters",
]


def run_with_trace(question):
    """Run the pipeline (verbose) and capture its printed trace for display."""
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        result = run_pipeline(
            question, conn, verified_query_library, database_schema, verbose=True
        )
    return result, buffer.getvalue()


def write_audit_entry(result):
    """Append the pipeline log to the in-session audit trail and a JSONL file."""
    entry = {"timestamp": datetime.now().isoformat(timespec="seconds"), **result["log"]}
    st.session_state.setdefault("audit_log", []).append(entry)
    try:
        with open(AUDIT_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, default=str) + "\n")
    except Exception:
        pass  # file system may be read-only / ephemeral; session log still kept


def render_result(result, trace=None):
    """Show narrative, SQL, raw data, validation status and execution trace."""
    confidence = result.get("confidence")
    if confidence == "VALIDATED":
        st.success("Validation status: VALIDATED")
    else:
        st.error("Validation status: ESCALATED - requires human analyst review")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Route", str(result.get("route")))
    c2.metric("Query ID", str(result.get("query_id") or "-"))
    c3.metric("Retry used", "Yes" if result.get("retry_used") else "No")
    c4.metric("Rows returned", "-" if result.get("row_count") is None else result["row_count"])

    st.subheader("Answer")
    st.write(result.get("narrative"))

    sql_to_show = result.get("executed_sql") or result.get("candidate_sql")
    st.subheader("SQL used" if result.get("executed_sql") else "Candidate SQL (not executed)")
    if sql_to_show:
        st.code(sql_to_show, language="sql")

    df = result.get("dataframe")
    st.subheader("Raw data returned")
    if df is not None:
        st.dataframe(df)
        st.download_button(
            "Download results as CSV",
            df.to_csv(index=False).encode("utf-8"),
            file_name="query_results.csv",
            mime="text/csv",
        )
    else:
        st.info("No data was returned because the query was escalated.")

    with st.expander("Classification reason and validation gate"):
        st.write(f"**Match reason:** {result.get('match_reason')}")
        st.json(result.get("gate_result"))

    if trace:
        with st.expander("Execution trace"):
            st.code(trace)

    with st.expander("Full audit log (JSON)"):
        st.json(result["log"])


def set_question(text):
    st.session_state["question"] = text


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
with st.sidebar:
    st.header("Example questions")
    st.caption("Ground-truth questions (test_queries.csv)")
    for _, row in ground_truth.iterrows():
        st.button(
            f"{row['Test Case']}: {row['User Query'][:48]}...",
            key=f"gt_{row['Test Case']}",
            on_click=set_question,
            args=(row["User Query"],),
        )
    st.caption("Notebook test-case questions")
    for label, q in zip(NOTEBOOK_TEST_LABELS, NOTEBOOK_TEST_QUERIES):
        st.button(label, key=f"nb_{label}", on_click=set_question, args=(q,))

    st.divider()
    st.caption(
        "Reporting dates: provisioning 2024-12-31 to 2025-09-30; "
        "ratings 2024-09-30 to 2025-09-30.  \n"
        "NPA = Substandard, Doubtful, Loss."
    )
    st.caption("Database connection: read-only (mode=ro)")


# ----------------------------------------------------------------------------
# Main tabs
# ----------------------------------------------------------------------------
tab_ask, tab_library, tab_eval, tab_audit = st.tabs(
    ["Ask a question", "Verified query library", "Evaluation", "Audit trail"]
)

# ---- Ask a question --------------------------------------------------------
with tab_ask:
    st.text_area(
        "Your question",
        key="question",
        height=130,
        placeholder="e.g. Show sector-wise total outstanding and NPA amount breakdown across all sectors",
    )
    run_clicked = st.button("Run query", type="primary")

    if run_clicked:
        question = st.session_state.get("question", "").strip()
        if not question:
            st.warning("Please enter a question.")
        else:
            with st.spinner("Classifying, validating and executing..."):
                result, trace = run_with_trace(question)
            st.session_state["last_result"] = (result, trace)
            write_audit_entry(result)

    if "last_result" in st.session_state:
        render_result(*st.session_state["last_result"])

# ---- Verified query library -----------------------------------------------
with tab_library:
    st.markdown(
        "Ten pre-approved, version-controlled SQL templates. Each runs without "
        "modification; the LLM only writes the narrative from the full result."
    )
    for qid, entry in verified_query_library.items():
        with st.expander(f"{qid}: {entry['description']}"):
            st.code(entry["sql"].strip(), language="sql")

    with st.expander("Database schema provided to the LLM"):
        st.code(database_schema.strip())

    if st.button("Validate all 10 verified SQL templates"):
        all_passed = True
        for query_id, query_info in verified_query_library.items():
            try:
                df = pd.read_sql_query(query_info["sql"], conn)
                ok = len(df) == expected_rows[query_id]
                if ok:
                    st.write(f"✅ {query_id}: PASSED ({len(df)} rows)")
                else:
                    all_passed = False
                    st.write(
                        f"❌ {query_id} failed: expected "
                        f"{expected_rows[query_id]} rows, got {len(df)}"
                    )
            except Exception as e:
                all_passed = False
                st.write(f"❌ {query_id} error: {e}")

        # VQ1 spot checks from the notebook (Real Estate figures)
        try:
            vq1_results = pd.read_sql_query(sql_1, conn)
            real_estate = vq1_results[vq1_results["sector"] == "Real Estate"].iloc[0]
            vq1_ok = (
                len(vq1_results) == 10
                and round(real_estate["total_outstanding_millions"], 3) == 1195.116
                and round(real_estate["npa_outstanding_millions"], 3) == 89.930
            )
            if vq1_ok:
                st.write("✅ VQ1 value checks passed (Real Estate 1195.116M / NPA 89.930M)")
            else:
                all_passed = False
                st.write("❌ VQ1 value checks failed")
        except Exception as e:
            all_passed = False
            st.write(f"❌ VQ1 value check error: {e}")

        if all_passed:
            st.success("All 10 verified SQL templates passed!")
        else:
            st.error("One or more verified templates failed validation.")

# ---- Evaluation ------------------------------------------------------------
with tab_eval:
    st.markdown(
        "Runs the five notebook test cases through the full pipeline and compares "
        "route and query ID against the ground truth. This makes several LLM calls."
    )
    st.dataframe(ground_truth)

    if st.button("Run evaluation against ground truth"):
        test_results = []
        progress = st.progress(0.0)
        for i, q in enumerate(NOTEBOOK_TEST_QUERIES):
            with st.spinner(f"Running {ground_truth['Test Case'].iloc[i]}..."):
                res, _ = run_with_trace(q)
                write_audit_entry(res)
                test_results.append(res)
            progress.progress((i + 1) / len(NOTEBOOK_TEST_QUERIES))

        evaluation_rows = []
        for i, (_, gt) in enumerate(ground_truth.iterrows()):
            tr = test_results[i]

            evaluation_rows.append({
                'Test Case': gt['Test Case'],
                'Expected Route': gt['Expected Route'],
                'Actual Route': tr['route'],
                'Route Match': tr['route'] == gt['Expected Route'],
                'Expected Query ID': gt['Expected Query ID'],
                'Actual Query ID': tr['query_id'],
                'Query ID Match': (
                    pd.isna(gt['Expected Query ID']) and pd.isna(tr['query_id'])
                ) or tr['query_id'] == gt['Expected Query ID'],
                'Confidence': tr['confidence'],
                'Rows Returned': tr['row_count']
            })

        evaluation_df = pd.DataFrame(evaluation_rows)

        path_accuracy = evaluation_df['Route Match'].mean() * 100

        verified = evaluation_df['Expected Route'].str.strip().str.lower() == 'verified'
        query_accuracy = evaluation_df.loc[verified, 'Query ID Match'].mean() * 100

        # Filtering out non-numeric confidence strings such as 'ESCALATED' for averaging
        numeric_confidence = pd.to_numeric(evaluation_df['Confidence'], errors='coerce')
        average_confidence = numeric_confidence.mean()

        m1, m2, m3 = st.columns(3)
        m1.metric("Selected Path Accuracy", f"{path_accuracy:.1f}%")
        m2.metric("Selected Query Accuracy", f"{query_accuracy:.1f}%")
        if not pd.isna(average_confidence):
            m3.metric("Average Confidence Score", f"{average_confidence:.2f}")
        else:
            m3.metric("Average Confidence Score", "N/A")
            st.caption(
                "Average confidence is N/A because confidence values are categorical "
                "(VALIDATED / ESCALATED), not numeric."
            )

        st.dataframe(evaluation_df)
        st.session_state["evaluation_results"] = test_results

    if "evaluation_results" in st.session_state:
        st.markdown("#### Per-test-case detail")
        for i, res in enumerate(st.session_state["evaluation_results"]):
            with st.expander(f"{ground_truth['Test Case'].iloc[i]} - {NOTEBOOK_TEST_LABELS[i]}"):
                render_result(res)

# ---- Audit trail -----------------------------------------------------------
with tab_audit:
    st.markdown(
        "Every question run in this session is logged here with its route, SQL, "
        "validation outcome and narrative. Entries are also appended to "
        f"`{os.path.basename(AUDIT_LOG_PATH)}` when the file system is writable."
    )
    audit_entries = st.session_state.get("audit_log", [])
    if audit_entries:
        audit_df = pd.DataFrame(audit_entries)
        audit_df["gate_result"] = audit_df["gate_result"].apply(lambda x: json.dumps(x, default=str))
        st.dataframe(audit_df)
        st.download_button(
            "Download audit trail (JSON)",
            json.dumps(audit_entries, indent=2, default=str).encode("utf-8"),
            file_name="audit_trail.json",
            mime="application/json",
        )
    else:
        st.info("No queries have been run in this session yet.")
