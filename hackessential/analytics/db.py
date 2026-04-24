"""
DuckDB analytics layer: registers synthetic DataFrames and creates analytical views.
"""
import duckdb
import pandas as pd


def init_db(tables: dict[str, pd.DataFrame]) -> duckdb.DuckDBPyConnection:
    """Initialize DuckDB with synthetic data tables and analytical views."""
    conn = duckdb.connect()

    for name, df in tables.items():
        conn.register(name, df)

    # Create enriched patient view with computed age group
    conn.execute("""
        CREATE OR REPLACE VIEW patient_enriched AS
        SELECT *,
            CASE
                WHEN AGE < 18 THEN 'pediatric'
                WHEN AGE < 65 THEN 'adult'
                ELSE 'elderly'
            END AS age_group
        FROM patients
    """)

    # Create condition prevalence view
    conn.execute("""
        CREATE OR REPLACE VIEW condition_prevalence AS
        SELECT
            c.DESCRIPTION AS condition,
            p.STATE,
            p.CITY,
            p.GENDER,
            CASE
                WHEN p.AGE < 18 THEN 'pediatric'
                WHEN p.AGE < 65 THEN 'adult'
                ELSE 'elderly'
            END AS age_group,
            COUNT(DISTINCT c.PATIENT) AS patient_count
        FROM conditions c
        JOIN patients p ON c.PATIENT = p.ID
        GROUP BY 1, 2, 3, 4, 5
    """)

    # Create medication prevalence view
    conn.execute("""
        CREATE OR REPLACE VIEW medication_prevalence AS
        SELECT
            m.DESCRIPTION AS medication,
            m.REASONDESCRIPTION AS treats_condition,
            p.STATE,
            p.CITY,
            p.GENDER,
            CASE
                WHEN p.AGE < 18 THEN 'pediatric'
                WHEN p.AGE < 65 THEN 'adult'
                ELSE 'elderly'
            END AS age_group,
            COUNT(DISTINCT m.PATIENT) AS patient_count
        FROM medications m
        JOIN patients p ON m.PATIENT = p.ID
        GROUP BY 1, 2, 3, 4, 5, 6
    """)

    return conn


def execute_query(conn: duckdb.DuckDBPyConnection, sql: str, limit: int = 50) -> pd.DataFrame:
    """Execute a SQL query and return results as DataFrame."""
    # Add LIMIT if not already present
    sql_upper = sql.strip().upper()
    if "LIMIT" not in sql_upper:
        sql = f"{sql.rstrip(';')} LIMIT {limit}"
    return conn.execute(sql).fetchdf()


def get_schema_description(conn: duckdb.DuckDBPyConnection) -> str:
    """Generate a human-readable schema description for the LLM system prompt."""
    tables_info = conn.execute("SHOW TABLES").fetchdf()
    views_info = conn.execute("""
        SELECT table_name FROM information_schema.tables
        WHERE table_type = 'VIEW'
    """).fetchdf()

    desc = "## Database Schema\n\n"

    all_names = list(tables_info["name"]) if "name" in tables_info.columns else []
    all_names += list(views_info["table_name"]) if len(views_info) > 0 else []

    for name in all_names:
        try:
            cols = conn.execute(f"DESCRIBE {name}").fetchdf()
            desc += f"### {name}\n"
            for _, row in cols.iterrows():
                desc += f"  - {row['column_name']} ({row['column_type']})\n"
            # Row count
            count = conn.execute(f"SELECT COUNT(*) as n FROM {name}").fetchone()[0]
            desc += f"  Rows: {count}\n\n"
        except Exception:
            pass

    return desc
