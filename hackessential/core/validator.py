"""
Distribution validator: compares real vs synthetic data distributions
using Jensen-Shannon divergence and Kolmogorov-Smirnov tests.
"""
import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp


def js_divergence(real_series: pd.Series, synthetic_series: pd.Series) -> float:
    """Compute Jensen-Shannon divergence between two categorical distributions."""
    real_counts = real_series.value_counts(normalize=True)
    synth_counts = synthetic_series.value_counts(normalize=True)

    # Align categories
    all_categories = sorted(set(real_counts.index) | set(synth_counts.index))
    p = np.array([real_counts.get(c, 0) for c in all_categories])
    q = np.array([synth_counts.get(c, 0) for c in all_categories])

    # Normalize
    p = p / p.sum() if p.sum() > 0 else p
    q = q / q.sum() if q.sum() > 0 else q

    return float(jensenshannon(p, q))


def ks_statistic(real_series: pd.Series, synthetic_series: pd.Series) -> float:
    """Compute Kolmogorov-Smirnov statistic between two numeric distributions."""
    real_clean = real_series.dropna().astype(float)
    synth_clean = synthetic_series.dropna().astype(float)
    if len(real_clean) == 0 or len(synth_clean) == 0:
        return 1.0
    stat, _ = ks_2samp(real_clean, synth_clean)
    return float(stat)


def score_to_status(score: float, thresholds: tuple = (0.1, 0.2)) -> str:
    """Convert a divergence score to a status label."""
    if score <= thresholds[0]:
        return "good"
    elif score <= thresholds[1]:
        return "fair"
    else:
        return "poor"


def validate_patients(real: pd.DataFrame, synthetic: pd.DataFrame) -> list[dict]:
    """Validate patient distributions."""
    results = []

    # Age (numeric)
    if "AGE" in real.columns and "AGE" in synthetic.columns:
        score = ks_statistic(real["AGE"], synthetic["AGE"])
        results.append({
            "column": "AGE",
            "metric": "KS statistic",
            "score": round(score, 4),
            "status": score_to_status(score),
        })

    # Categorical columns
    for col in ["GENDER", "RACE", "ETHNICITY", "STATE"]:
        if col in real.columns and col in synthetic.columns:
            score = js_divergence(real[col], synthetic[col])
            results.append({
                "column": col,
                "metric": "JS divergence",
                "score": round(score, 4),
                "status": score_to_status(score),
            })

    return results


def validate_conditions(real: pd.DataFrame, synthetic: pd.DataFrame) -> list[dict]:
    """Validate condition distributions."""
    results = []
    if "DESCRIPTION" in real.columns and "DESCRIPTION" in synthetic.columns:
        score = js_divergence(real["DESCRIPTION"], synthetic["DESCRIPTION"])
        results.append({
            "column": "Condition DESCRIPTION",
            "metric": "JS divergence",
            "score": round(score, 4),
            "status": score_to_status(score),
        })
    return results


def validate_medications(real: pd.DataFrame, synthetic: pd.DataFrame) -> list[dict]:
    """Validate medication distributions."""
    results = []
    if "DESCRIPTION" in real.columns and "DESCRIPTION" in synthetic.columns:
        score = js_divergence(real["DESCRIPTION"], synthetic["DESCRIPTION"])
        results.append({
            "column": "Medication DESCRIPTION",
            "metric": "JS divergence",
            "score": round(score, 4),
            "status": score_to_status(score),
        })
    return results


def validate_all(
    real_tables: dict[str, pd.DataFrame],
    synthetic_tables: dict[str, pd.DataFrame],
) -> dict[str, list[dict]]:
    """Run all validators and return a QualityReport."""
    report = {}

    if "patients" in real_tables and "patients" in synthetic_tables:
        report["patients"] = validate_patients(
            real_tables["patients"], synthetic_tables["patients"]
        )

    if "conditions" in real_tables and "conditions" in synthetic_tables:
        report["conditions"] = validate_conditions(
            real_tables["conditions"], synthetic_tables["conditions"]
        )

    if "medications" in real_tables and "medications" in synthetic_tables:
        report["medications"] = validate_medications(
            real_tables["medications"], synthetic_tables["medications"]
        )

    return report


def report_summary(report: dict[str, list[dict]]) -> pd.DataFrame:
    """Flatten the quality report into a summary DataFrame."""
    rows = []
    for table_name, checks in report.items():
        for check in checks:
            rows.append({"table": table_name, **check})
    return pd.DataFrame(rows)
