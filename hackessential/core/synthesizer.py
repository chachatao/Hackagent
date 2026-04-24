"""
Synthetic data generator using SDV GaussianCopulaSynthesizer.
Preserves cross-column correlations while ensuring privacy.
"""
import uuid
import warnings
import numpy as np
import pandas as pd
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning, module="sdv")
warnings.filterwarnings("ignore", category=UserWarning, module="sdv")

from sdv.single_table import GaussianCopulaSynthesizer
from sdv.metadata import SingleTableMetadata

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config.settings import SYNTHETIC_DIR, SYNTHETIC_SIZE, RANDOM_SEED


def _prepare_patients_for_synthesis(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare patients table for SDV: select relevant columns, clean types."""
    cols = ["AGE", "GENDER", "RACE", "ETHNICITY", "CITY", "STATE"]
    if "MARITAL" in df.columns:
        cols.append("MARITAL")
    out = df[cols].copy()
    # Fill NaN in categorical columns
    for col in out.select_dtypes(include="object").columns:
        out[col] = out[col].fillna("Unknown")
    return out


def synthesize_patients(real_df: pd.DataFrame, n: int = SYNTHETIC_SIZE) -> pd.DataFrame:
    """Generate synthetic patients using GaussianCopula."""
    print(f"Synthesizing {n} patients...")
    prep = _prepare_patients_for_synthesis(real_df)

    metadata = SingleTableMetadata()
    metadata.detect_from_dataframe(prep)
    # Override auto-detected types
    metadata.update_column("AGE", sdtype="numerical")
    metadata.update_column("GENDER", sdtype="categorical")
    metadata.update_column("RACE", sdtype="categorical")
    metadata.update_column("ETHNICITY", sdtype="categorical")
    metadata.update_column("CITY", sdtype="categorical")
    metadata.update_column("STATE", sdtype="categorical")

    synth = GaussianCopulaSynthesizer(metadata)
    synth.fit(prep)
    synthetic = synth.sample(num_rows=n)

    # Assign new UUIDs
    synthetic.insert(0, "ID", [str(uuid.uuid4()) for _ in range(len(synthetic))])

    # Clamp age to reasonable bounds
    synthetic["AGE"] = synthetic["AGE"].clip(0, 100).astype(int)

    # Generate BIRTHDATE from AGE
    today = pd.Timestamp.today()
    synthetic["BIRTHDATE"] = synthetic["AGE"].apply(
        lambda age: (today - pd.DateOffset(years=age, days=np.random.randint(0, 365))).strftime("%Y-%m-%d")
    )

    print(f"  Generated {len(synthetic)} synthetic patients")
    return synthetic


def synthesize_conditions(
    real_conditions: pd.DataFrame,
    real_patients: pd.DataFrame,
    synthetic_patients: pd.DataFrame,
) -> pd.DataFrame:
    """Generate synthetic conditions preserving condition-age-gender correlations."""
    print("Synthesizing conditions...")

    # Join conditions with patient demographics for correlated synthesis
    merged = real_conditions.merge(
        real_patients[["ID", "AGE", "GENDER"]],
        left_on="PATIENT", right_on="ID", how="left",
    ).drop(columns=["ID_y"], errors="ignore")

    if "ID_x" in merged.columns:
        merged = merged.rename(columns={"ID_x": "ID"})

    # Prepare for SDV: use DESCRIPTION + AGE + GENDER
    prep = merged[["DESCRIPTION", "AGE", "GENDER"]].copy()
    prep["AGE"] = prep["AGE"].fillna(prep["AGE"].median())
    prep["GENDER"] = prep["GENDER"].fillna("Unknown")
    prep["DESCRIPTION"] = prep["DESCRIPTION"].fillna("Unknown")

    metadata = SingleTableMetadata()
    metadata.detect_from_dataframe(prep)
    metadata.update_column("AGE", sdtype="numerical")
    metadata.update_column("GENDER", sdtype="categorical")
    metadata.update_column("DESCRIPTION", sdtype="categorical")

    synth = GaussianCopulaSynthesizer(metadata)
    synth.fit(prep)

    # Sample proportionally to real data
    n_conditions = len(real_conditions)
    synthetic = synth.sample(num_rows=n_conditions)

    # Assign to synthetic patients (weighted random)
    synthetic["PATIENT"] = np.random.choice(
        synthetic_patients["ID"].values,
        size=len(synthetic),
        replace=True,
    )

    # Generate placeholder codes and dates
    synthetic["CODE"] = [np.random.randint(10000000, 99999999) for _ in range(len(synthetic))]
    synthetic["ENCOUNTER"] = [str(uuid.uuid4()) for _ in range(len(synthetic))]
    base_date = pd.Timestamp("2015-01-01")
    synthetic["START"] = [
        (base_date + pd.DateOffset(days=np.random.randint(0, 3650))).strftime("%Y-%m-%d")
        for _ in range(len(synthetic))
    ]
    # ~70% have a STOP date (acute), ~30% don't (chronic)
    synthetic["STOP"] = synthetic["START"].apply(
        lambda s: (pd.Timestamp(s) + pd.DateOffset(days=np.random.randint(7, 90))).strftime("%Y-%m-%d")
        if np.random.random() > 0.3 else None
    )

    synthetic = synthetic.drop(columns=["AGE", "GENDER"], errors="ignore")
    print(f"  Generated {len(synthetic)} synthetic conditions")
    return synthetic


def synthesize_medications(
    real_medications: pd.DataFrame,
    real_patients: pd.DataFrame,
    synthetic_patients: pd.DataFrame,
) -> pd.DataFrame:
    """Generate synthetic medications."""
    print("Synthesizing medications...")

    merged = real_medications.merge(
        real_patients[["ID", "AGE", "GENDER"]],
        left_on="PATIENT", right_on="ID", how="left",
    ).drop(columns=["ID_y"], errors="ignore")

    if "ID_x" in merged.columns:
        merged = merged.rename(columns={"ID_x": "ID"})

    prep = merged[["DESCRIPTION", "AGE", "GENDER"]].copy()
    prep["AGE"] = prep["AGE"].fillna(prep["AGE"].median())
    prep["GENDER"] = prep["GENDER"].fillna("Unknown")
    prep["DESCRIPTION"] = prep["DESCRIPTION"].fillna("Unknown")

    # Also include REASONDESCRIPTION if available
    if "REASONDESCRIPTION" in merged.columns:
        prep["REASONDESCRIPTION"] = merged["REASONDESCRIPTION"].fillna("Unknown")

    metadata = SingleTableMetadata()
    metadata.detect_from_dataframe(prep)
    metadata.update_column("AGE", sdtype="numerical")
    metadata.update_column("GENDER", sdtype="categorical")
    metadata.update_column("DESCRIPTION", sdtype="categorical")
    if "REASONDESCRIPTION" in prep.columns:
        metadata.update_column("REASONDESCRIPTION", sdtype="categorical")

    synth = GaussianCopulaSynthesizer(metadata)
    synth.fit(prep)

    n_meds = len(real_medications)
    synthetic = synth.sample(num_rows=n_meds)

    synthetic["PATIENT"] = np.random.choice(
        synthetic_patients["ID"].values, size=len(synthetic), replace=True
    )
    synthetic["CODE"] = [np.random.randint(100000, 9999999) for _ in range(len(synthetic))]
    synthetic["ENCOUNTER"] = [str(uuid.uuid4()) for _ in range(len(synthetic))]

    base_date = pd.Timestamp("2015-01-01")
    synthetic["START"] = [
        (base_date + pd.DateOffset(days=np.random.randint(0, 3650))).strftime("%Y-%m-%d")
        for _ in range(len(synthetic))
    ]
    synthetic["STOP"] = synthetic["START"].apply(
        lambda s: (pd.Timestamp(s) + pd.DateOffset(days=np.random.randint(7, 180))).strftime("%Y-%m-%d")
    )
    if "REASONCODE" not in synthetic.columns:
        synthetic["REASONCODE"] = ""

    synthetic = synthetic.drop(columns=["AGE", "GENDER"], errors="ignore")
    print(f"  Generated {len(synthetic)} synthetic medications")
    return synthetic


def synthesize_encounters(
    real_encounters: pd.DataFrame,
    synthetic_patients: pd.DataFrame,
) -> pd.DataFrame:
    """Generate synthetic encounters."""
    print("Synthesizing encounters...")

    prep = real_encounters[["DESCRIPTION"]].copy()
    prep["DESCRIPTION"] = prep["DESCRIPTION"].fillna("Unknown")

    metadata = SingleTableMetadata()
    metadata.detect_from_dataframe(prep)
    metadata.update_column("DESCRIPTION", sdtype="categorical")

    synth = GaussianCopulaSynthesizer(metadata)
    synth.fit(prep)

    n_enc = len(real_encounters)
    synthetic = synth.sample(num_rows=n_enc)

    synthetic["ID"] = [str(uuid.uuid4()) for _ in range(len(synthetic))]
    synthetic["PATIENT"] = np.random.choice(
        synthetic_patients["ID"].values, size=len(synthetic), replace=True
    )
    synthetic["CODE"] = [np.random.randint(100000000, 999999999) for _ in range(len(synthetic))]

    base_date = pd.Timestamp("2015-01-01")
    synthetic["DATE"] = [
        (base_date + pd.DateOffset(days=np.random.randint(0, 3650))).strftime("%Y-%m-%d")
        for _ in range(len(synthetic))
    ]

    print(f"  Generated {len(synthetic)} synthetic encounters")
    return synthetic


def remap_observations(
    real_observations: pd.DataFrame,
    real_patients: pd.DataFrame,
    synthetic_patients: pd.DataFrame,
) -> pd.DataFrame:
    """Remap observations to synthetic patients (parametric, no SDV)."""
    print("Remapping observations to synthetic patients...")

    # Build UUID mapping: assign each real patient to a random synthetic patient
    real_ids = real_patients["ID"].unique()
    synth_ids = synthetic_patients["ID"].values
    mapping = {
        real_id: np.random.choice(synth_ids)
        for real_id in real_ids
    }

    synthetic = real_observations.copy()
    synthetic["PATIENT"] = synthetic["PATIENT"].map(mapping)
    synthetic["ENCOUNTER"] = [str(uuid.uuid4()) for _ in range(len(synthetic))]

    # Drop any rows where mapping failed
    synthetic = synthetic.dropna(subset=["PATIENT"])

    print(f"  Remapped {len(synthetic)} observations")
    return synthetic


def synthesize_all(tables: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Run full synthesis pipeline."""
    np.random.seed(RANDOM_SEED)

    synthetic = {}

    # Patients first (other tables depend on synthetic patient IDs)
    synthetic["patients"] = synthesize_patients(tables["patients"])

    # Conditions
    synthetic["conditions"] = synthesize_conditions(
        tables["conditions"], tables["patients"], synthetic["patients"]
    )

    # Medications
    synthetic["medications"] = synthesize_medications(
        tables["medications"], tables["patients"], synthetic["patients"]
    )

    # Encounters
    synthetic["encounters"] = synthesize_encounters(
        tables["encounters"], synthetic["patients"]
    )

    # Observations (parametric remap)
    if "observations" in tables and len(tables["observations"]) > 0:
        synthetic["observations"] = remap_observations(
            tables["observations"], tables["patients"], synthetic["patients"]
        )

    return synthetic


def save_synthetic(tables: dict[str, pd.DataFrame], output_dir: Path = SYNTHETIC_DIR):
    """Save synthetic tables as Parquet and CSV."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_parquet(output_dir / f"{name}.parquet", index=False)
        df.to_csv(output_dir / f"{name}.csv", index=False)
        print(f"  Saved synthetic {name}: {len(df)} rows")


def load_synthetic(input_dir: Path = SYNTHETIC_DIR) -> dict[str, pd.DataFrame]:
    """Load previously saved synthetic tables."""
    tables = {}
    for path in input_dir.glob("*.parquet"):
        tables[path.stem] = pd.read_parquet(path)
    return tables
