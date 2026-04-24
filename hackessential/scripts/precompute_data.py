"""
Run once locally to extract analytics from synthetic DuckDB data.
Output: data/precomputed.json — embedded into healthintel.html as a JS constant.
"""
import sys
import json
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.synthesizer import load_synthetic
from core.data_loader import load_raw_tables
from analytics.db import init_db
from core.validator import validate_all


def run():
    print("Loading synthetic data...")
    synthetic = load_synthetic()
    print(f"  patients: {len(synthetic['patients'])}")

    print("Loading raw data for quality comparison...")
    try:
        raw = load_raw_tables()
        has_raw = True
    except Exception:
        has_raw = False
        print("  (raw data not available, skipping quality scores)")

    print("Initializing DuckDB...")
    conn = init_db(synthetic)

    print("Running analytics queries...")

    def q(sql):
        return conn.execute(sql).fetchdf()

    # --- Patients ---
    age_dist = q("""
        SELECT age_group, COUNT(*) AS count
        FROM patient_enriched
        GROUP BY age_group
        ORDER BY CASE age_group WHEN 'pediatric' THEN 1 WHEN 'adult' THEN 2 ELSE 3 END
    """)

    age_hist = q("""
        SELECT
            CASE
                WHEN AGE < 10 THEN '0-9'
                WHEN AGE < 20 THEN '10-19'
                WHEN AGE < 30 THEN '20-29'
                WHEN AGE < 40 THEN '30-39'
                WHEN AGE < 50 THEN '40-49'
                WHEN AGE < 60 THEN '50-59'
                WHEN AGE < 70 THEN '60-69'
                WHEN AGE < 80 THEN '70-79'
                ELSE '80+'
            END AS age_range,
            COUNT(*) AS count
        FROM patients
        GROUP BY 1
        ORDER BY MIN(AGE)
    """)

    gender_dist = q("""
        SELECT GENDER, COUNT(*) AS count
        FROM patients GROUP BY GENDER
    """)

    race_dist = q("""
        SELECT RACE, COUNT(*) AS count
        FROM patients
        GROUP BY RACE
        ORDER BY count DESC
        LIMIT 6
    """)

    top_cities = q("""
        SELECT CITY, COUNT(*) AS count
        FROM patients
        GROUP BY CITY
        ORDER BY count DESC
        LIMIT 15
    """)

    # --- Conditions ---
    top_conditions = q("""
        SELECT DESCRIPTION AS condition, COUNT(DISTINCT PATIENT) AS patients
        FROM conditions
        GROUP BY DESCRIPTION
        ORDER BY patients DESC
        LIMIT 15
    """)

    conditions_by_age = q("""
        SELECT
            cp.condition,
            cp.age_group,
            SUM(cp.patient_count) AS patients
        FROM condition_prevalence cp
        WHERE cp.condition IN (
            SELECT DESCRIPTION FROM conditions
            GROUP BY DESCRIPTION ORDER BY COUNT(DISTINCT PATIENT) DESC LIMIT 6
        )
        GROUP BY 1, 2
        ORDER BY 1, 3 DESC
    """)

    conditions_by_city = q("""
        SELECT
            cp.CITY,
            cp.condition,
            SUM(cp.patient_count) AS patients
        FROM condition_prevalence cp
        WHERE cp.CITY IN (
            SELECT CITY FROM patients GROUP BY CITY ORDER BY COUNT(*) DESC LIMIT 10
        )
        AND cp.condition IN (
            SELECT DESCRIPTION FROM conditions
            GROUP BY DESCRIPTION ORDER BY COUNT(DISTINCT PATIENT) DESC LIMIT 8
        )
        GROUP BY 1, 2
        ORDER BY 1, 3 DESC
    """)

    # --- Medications ---
    top_medications = q("""
        SELECT DESCRIPTION AS medication, COUNT(DISTINCT PATIENT) AS patients
        FROM medications
        GROUP BY DESCRIPTION
        ORDER BY patients DESC
        LIMIT 15
    """)

    # --- Observations (vitals summary) ---
    vitals_summary = q("""
        SELECT
            DESCRIPTION,
            ROUND(AVG(TRY_CAST(VALUE AS DOUBLE)), 1) AS mean,
            ROUND(MIN(TRY_CAST(VALUE AS DOUBLE)), 1) AS min_val,
            ROUND(MAX(TRY_CAST(VALUE AS DOUBLE)), 1) AS max_val,
            UNITS,
            COUNT(*) AS n
        FROM observations
        WHERE TRY_CAST(VALUE AS DOUBLE) IS NOT NULL
        GROUP BY DESCRIPTION, UNITS
        ORDER BY n DESC
    """)

    # --- Summary stats ---
    total_patients = conn.execute("SELECT COUNT(*) FROM patients").fetchone()[0]
    total_conditions = conn.execute("SELECT COUNT(DISTINCT DESCRIPTION) FROM conditions").fetchone()[0]
    total_medications = conn.execute("SELECT COUNT(DISTINCT DESCRIPTION) FROM medications").fetchone()[0]
    total_cities = conn.execute("SELECT COUNT(DISTINCT CITY) FROM patients").fetchone()[0]

    # --- Quality scores ---
    quality_scores = []
    if has_raw:
        try:
            report = validate_all(raw, synthetic)
            for table_name, checks in report.items():
                for check in checks:
                    quality_scores.append({
                        "table": table_name,
                        "column": check["column"],
                        "metric": check["metric"],
                        "score": check["score"],
                        "status": check["status"],
                    })
        except Exception as e:
            print(f"  Warning: quality validation failed: {e}")

    def df_to_lists(df):
        """Convert DataFrame to {columns: [...], data: [[...]]} for JS."""
        return {
            "columns": list(df.columns),
            "data": df.values.tolist(),
        }

    result = {
        "summary": {
            "total_patients": int(total_patients),
            "total_conditions": int(total_conditions),
            "total_medications": int(total_medications),
            "total_cities": int(total_cities),
        },
        "age_hist": df_to_lists(age_hist),
        "age_dist": df_to_lists(age_dist),
        "gender_dist": df_to_lists(gender_dist),
        "race_dist": df_to_lists(race_dist),
        "top_cities": df_to_lists(top_cities),
        "top_conditions": df_to_lists(top_conditions),
        "conditions_by_age": df_to_lists(conditions_by_age),
        "conditions_by_city": df_to_lists(conditions_by_city),
        "top_medications": df_to_lists(top_medications),
        "vitals_summary": df_to_lists(vitals_summary),
        "quality_scores": quality_scores,
    }

    output_path = Path(__file__).parent.parent / "data" / "precomputed.json"
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2, default=str)

    print(f"\nSaved to {output_path}")
    print(f"  File size: {output_path.stat().st_size / 1024:.1f} KB")
    print(f"\nSummary:")
    print(f"  Patients: {total_patients:,}")
    print(f"  Unique conditions: {total_conditions}")
    print(f"  Unique medications: {total_medications}")
    print(f"  Cities: {total_cities}")
    print(f"  Quality checks: {len(quality_scores)}")


if __name__ == "__main__":
    run()
