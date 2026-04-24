"""
Claude tool definitions and DuckDB-backed handlers for healthcare analytics.
"""
import json
import pandas as pd
import duckdb
from analytics.db import execute_query


# --- Tool Definitions (Anthropic format) ---

TOOL_DEFINITIONS = [
    {
        "name": "run_sql_query",
        "description": (
            "Execute a SQL query against the synthetic healthcare database using DuckDB SQL syntax. "
            "Use this for any data question. Available tables: patients, conditions, medications, "
            "encounters, observations. Available views: patient_enriched (adds age_group column), "
            "condition_prevalence (conditions grouped by region/demographics), "
            "medication_prevalence (medications grouped by region/demographics). "
            "Always use COUNT(DISTINCT PATIENT) for patient counts to avoid double-counting."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Valid DuckDB SQL query. Use standard SQL syntax.",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "get_regional_health_profile",
        "description": (
            "Get a comprehensive health profile for a geographic region showing top conditions, "
            "medications, demographics, and patient counts."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "state": {"type": "string", "description": "US state abbreviation (e.g., 'MA')"},
                "city": {"type": "string", "description": "City name (optional)"},
            },
        },
    },
    {
        "name": "get_condition_statistics",
        "description": (
            "Get prevalence statistics for a specific medical condition, "
            "optionally filtered by region, age group, or gender."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "condition_name": {
                    "type": "string",
                    "description": "Condition name or partial match (case insensitive)",
                },
                "state": {"type": "string"},
                "age_group": {
                    "type": "string",
                    "enum": ["pediatric", "adult", "elderly"],
                },
                "gender": {"type": "string", "enum": ["M", "F"]},
            },
            "required": ["condition_name"],
        },
    },
    {
        "name": "compare_regions",
        "description": "Compare health profiles between two regions (states or cities).",
        "input_schema": {
            "type": "object",
            "properties": {
                "region1": {"type": "string", "description": "First region (state abbrev or city name)"},
                "region2": {"type": "string", "description": "Second region"},
            },
            "required": ["region1", "region2"],
        },
    },
]


# --- Tool Handlers ---

def handle_run_sql_query(conn: duckdb.DuckDBPyConnection, params: dict) -> dict:
    """Execute arbitrary SQL query."""
    query = params["query"]
    try:
        df = execute_query(conn, query, limit=50)
        return {
            "success": True,
            "data": df.to_dict(orient="records"),
            "columns": list(df.columns),
            "row_count": len(df),
        }
    except Exception as e:
        return {"success": False, "error": str(e)}


def handle_get_regional_health_profile(conn: duckdb.DuckDBPyConnection, params: dict) -> dict:
    """Get comprehensive health profile for a region."""
    state = params.get("state")
    city = params.get("city")

    where = []
    if state:
        where.append(f"p.STATE = '{state}'")
    if city:
        where.append(f"p.CITY = '{city}'")
    where_clause = "WHERE " + " AND ".join(where) if where else ""

    try:
        # Demographics
        demo = execute_query(conn, f"""
            SELECT COUNT(DISTINCT p.ID) as total_patients,
                   ROUND(AVG(p.AGE), 1) as avg_age,
                   ROUND(SUM(CASE WHEN p.GENDER='F' THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 1) as female_pct
            FROM patients p {where_clause}
        """)

        # Top conditions
        cond = execute_query(conn, f"""
            SELECT c.DESCRIPTION as condition, COUNT(DISTINCT c.PATIENT) as patient_count
            FROM conditions c JOIN patients p ON c.PATIENT = p.ID
            {where_clause}
            GROUP BY 1 ORDER BY 2 DESC LIMIT 10
        """)

        # Top medications
        meds = execute_query(conn, f"""
            SELECT m.DESCRIPTION as medication, COUNT(DISTINCT m.PATIENT) as patient_count
            FROM medications m JOIN patients p ON m.PATIENT = p.ID
            {where_clause}
            GROUP BY 1 ORDER BY 2 DESC LIMIT 10
        """)

        return {
            "success": True,
            "region": city or state or "All",
            "demographics": demo.to_dict(orient="records"),
            "top_conditions": cond.to_dict(orient="records"),
            "top_medications": meds.to_dict(orient="records"),
        }
    except Exception as e:
        return {"success": False, "error": str(e)}


def handle_get_condition_statistics(conn: duckdb.DuckDBPyConnection, params: dict) -> dict:
    """Get condition prevalence statistics."""
    condition = params["condition_name"]
    filters = []
    if params.get("state"):
        filters.append(f"p.STATE = '{params['state']}'")
    if params.get("age_group"):
        filters.append(f"""CASE WHEN p.AGE < 18 THEN 'pediatric'
                         WHEN p.AGE < 65 THEN 'adult' ELSE 'elderly' END = '{params['age_group']}'""")
    if params.get("gender"):
        filters.append(f"p.GENDER = '{params['gender']}'")

    where = f"WHERE LOWER(c.DESCRIPTION) LIKE '%{condition.lower()}%'"
    if filters:
        where += " AND " + " AND ".join(filters)

    try:
        result = execute_query(conn, f"""
            SELECT c.DESCRIPTION as condition,
                   p.STATE,
                   COUNT(DISTINCT c.PATIENT) as patient_count,
                   ROUND(COUNT(DISTINCT c.PATIENT) * 100.0 /
                         (SELECT COUNT(DISTINCT ID) FROM patients), 2) as prevalence_pct
            FROM conditions c
            JOIN patients p ON c.PATIENT = p.ID
            {where}
            GROUP BY 1, 2
            ORDER BY 3 DESC
        """)
        return {
            "success": True,
            "data": result.to_dict(orient="records"),
            "row_count": len(result),
        }
    except Exception as e:
        return {"success": False, "error": str(e)}


def handle_compare_regions(conn: duckdb.DuckDBPyConnection, params: dict) -> dict:
    """Compare health profiles between two regions."""
    r1, r2 = params["region1"], params["region2"]

    # Detect if it's a state (2 chars uppercase) or city
    def region_filter(r, alias="p"):
        if len(r) == 2 and r.isupper():
            return f"{alias}.STATE = '{r}'"
        return f"{alias}.CITY = '{r}'"

    try:
        comparisons = []
        for region in [r1, r2]:
            filt = region_filter(region)
            data = execute_query(conn, f"""
                SELECT '{region}' as region,
                       COUNT(DISTINCT p.ID) as total_patients,
                       ROUND(AVG(p.AGE), 1) as avg_age
                FROM patients p WHERE {filt}
            """)
            conds = execute_query(conn, f"""
                SELECT c.DESCRIPTION as condition, COUNT(DISTINCT c.PATIENT) as count
                FROM conditions c JOIN patients p ON c.PATIENT = p.ID
                WHERE {region_filter(region)}
                GROUP BY 1 ORDER BY 2 DESC LIMIT 5
            """)
            comparisons.append({
                "region": region,
                "summary": data.to_dict(orient="records"),
                "top_conditions": conds.to_dict(orient="records"),
            })

        return {"success": True, "comparison": comparisons}
    except Exception as e:
        return {"success": False, "error": str(e)}


# --- Dispatcher ---

HANDLERS = {
    "run_sql_query": handle_run_sql_query,
    "get_regional_health_profile": handle_get_regional_health_profile,
    "get_condition_statistics": handle_get_condition_statistics,
    "compare_regions": handle_compare_regions,
}


def dispatch_tool(conn: duckdb.DuckDBPyConnection, tool_name: str, params: dict) -> dict:
    """Dispatch a tool call to its handler."""
    handler = HANDLERS.get(tool_name)
    if handler is None:
        return {"success": False, "error": f"Unknown tool: {tool_name}"}
    return handler(conn, params)
