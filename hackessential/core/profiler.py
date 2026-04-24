"""
Statistical profiler: extracts distribution fingerprints from patient data
for visualization and synthesis validation.
"""
import pandas as pd
import numpy as np


def profile_patients(df: pd.DataFrame) -> dict:
    """Extract demographic distributions from patients table."""
    profile = {}

    # Age distribution (10-year bins)
    bins = list(range(0, 101, 10))
    labels = [f"{b}-{b+9}" for b in bins[:-1]]
    profile["age_histogram"] = (
        pd.cut(df["AGE"], bins=bins, labels=labels, right=False)
        .value_counts()
        .sort_index()
        .to_dict()
    )

    # Gender
    profile["gender"] = df["GENDER"].value_counts(normalize=True).to_dict()

    # Race
    profile["race"] = df["RACE"].value_counts(normalize=True).to_dict()

    # Ethnicity
    profile["ethnicity"] = df["ETHNICITY"].value_counts(normalize=True).to_dict()

    # Top cities
    profile["top_cities"] = df["CITY"].value_counts().head(20).to_dict()

    # Top states
    profile["top_states"] = df["STATE"].value_counts().head(10).to_dict()

    # Marital status
    if "MARITAL" in df.columns:
        profile["marital"] = df["MARITAL"].value_counts(normalize=True).to_dict()

    # Mortality rate
    if "DEATHDATE" in df.columns:
        profile["mortality_rate"] = df["DEATHDATE"].notna().mean()

    # Age stats
    profile["age_stats"] = {
        "mean": float(df["AGE"].mean()),
        "median": float(df["AGE"].median()),
        "std": float(df["AGE"].std()),
        "min": int(df["AGE"].min()),
        "max": int(df["AGE"].max()),
    }

    return profile


def profile_conditions(conditions_df: pd.DataFrame, patients_df: pd.DataFrame) -> dict:
    """Extract condition distributions."""
    profile = {}

    # Top 30 conditions by frequency
    profile["top_conditions"] = (
        conditions_df["DESCRIPTION"]
        .value_counts()
        .head(30)
        .to_dict()
    )

    # Unique condition count
    profile["unique_conditions"] = conditions_df["DESCRIPTION"].nunique()

    # Prevalence by age group (join with patients)
    merged = conditions_df.merge(
        patients_df[["ID", "AGE", "GENDER"]],
        left_on="PATIENT", right_on="ID", how="left"
    )
    merged["AGE_GROUP"] = pd.cut(
        merged["AGE"],
        bins=[0, 18, 35, 50, 65, 100],
        labels=["0-17", "18-34", "35-49", "50-64", "65+"],
        right=False,
    )
    profile["conditions_by_age_group"] = (
        merged.groupby("AGE_GROUP", observed=True)["DESCRIPTION"]
        .value_counts()
        .groupby(level=0)
        .head(5)
        .to_dict()
    )

    # Chronic vs acute (conditions with no STOP date)
    if "STOP" in conditions_df.columns:
        chronic = conditions_df["STOP"].isna().sum()
        total = len(conditions_df)
        profile["chronic_ratio"] = chronic / total if total > 0 else 0

    return profile


def profile_medications(medications_df: pd.DataFrame, patients_df: pd.DataFrame) -> dict:
    """Extract medication distributions."""
    profile = {}

    # Top 30 medications
    profile["top_medications"] = (
        medications_df["DESCRIPTION"]
        .value_counts()
        .head(30)
        .to_dict()
    )

    # Unique medication count
    profile["unique_medications"] = medications_df["DESCRIPTION"].nunique()

    # Medication duration stats
    if "START" in medications_df.columns and "STOP" in medications_df.columns:
        med = medications_df.dropna(subset=["START", "STOP"]).copy()
        med["DURATION_DAYS"] = (med["STOP"] - med["START"]).dt.days
        profile["duration_stats"] = {
            "mean": float(med["DURATION_DAYS"].mean()),
            "median": float(med["DURATION_DAYS"].median()),
        }

    return profile


def profile_encounters(encounters_df: pd.DataFrame) -> dict:
    """Extract encounter distributions."""
    per_patient = encounters_df.groupby("PATIENT").size()
    return {
        "encounters_per_patient": {
            "mean": float(per_patient.mean()),
            "median": float(per_patient.median()),
            "p95": float(per_patient.quantile(0.95)),
            "min": int(per_patient.min()),
            "max": int(per_patient.max()),
        },
        "encounter_types": encounters_df["DESCRIPTION"].value_counts().head(10).to_dict(),
    }


def profile_observations(observations_df: pd.DataFrame) -> dict:
    """Extract observation (vitals/labs) distributions per LOINC code."""
    profile = {}
    observations_df["VALUE"] = pd.to_numeric(observations_df["VALUE"], errors="coerce")

    for code, group in observations_df.groupby("CODE"):
        desc = group["DESCRIPTION"].iloc[0] if len(group) > 0 else str(code)
        values = group["VALUE"].dropna()
        if len(values) > 0:
            profile[str(code)] = {
                "description": desc,
                "count": len(values),
                "mean": float(values.mean()),
                "std": float(values.std()),
                "min": float(values.min()),
                "q25": float(values.quantile(0.25)),
                "median": float(values.median()),
                "q75": float(values.quantile(0.75)),
                "max": float(values.max()),
            }
    return profile


def profile_all(tables: dict[str, pd.DataFrame]) -> dict:
    """Run all profilers and return combined DataProfile."""
    print("Profiling patients...")
    profile = {"patients": profile_patients(tables["patients"])}

    print("Profiling conditions...")
    profile["conditions"] = profile_conditions(tables["conditions"], tables["patients"])

    print("Profiling medications...")
    profile["medications"] = profile_medications(tables["medications"], tables["patients"])

    print("Profiling encounters...")
    profile["encounters"] = profile_encounters(tables["encounters"])

    if "observations" in tables and len(tables["observations"]) > 0:
        print("Profiling observations...")
        profile["observations"] = profile_observations(tables["observations"])

    print("Profiling complete.")
    return profile
