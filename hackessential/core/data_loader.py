"""
Data loader: samples a subset of patients from Synthea CSV data
and filters all related tables to that subset.
"""
import re
import pandas as pd
from datetime import date
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config.settings import (
    SYNTHEA_DATA_DIR, RAW_DIR, SUBSET_SIZE, RANDOM_SEED, KEY_LOINC_CODES
)


def parse_address(address: str) -> tuple[str, str]:
    """Extract city and state from Synthea address format.
    Example: '9211 Casper Fields Apt. 699 Eastham MA 02642 US' -> ('Eastham', 'MA')
    """
    if not isinstance(address, str):
        return ("Unknown", "Unknown")
    match = re.search(r'([A-Za-z ]+?)\s+([A-Z]{2})\s+\d{5}\s+US$', address.strip())
    if match:
        return (match.group(1).strip(), match.group(2))
    return ("Unknown", "Unknown")


def _read_patients_csv(filepath: Path) -> pd.DataFrame:
    """Read patients.csv handling multi-line address fields.

    The Synthea CSV sometimes has ADDRESS fields containing newlines or
    rows concatenated without line breaks. We only keep lines with exactly
    16 commas (17 columns) that start with a UUID.
    """
    import io
    header = None
    valid_lines = []
    uuid_pattern = re.compile(r'^[0-9a-f]{8}-[0-9a-f]{4}-')

    with open(filepath, "r") as f:
        header = f.readline().strip()
        for line in f:
            line = line.strip()
            if line.count(",") == 16 and uuid_pattern.match(line):
                valid_lines.append(line)

    csv_text = header + "\n" + "\n".join(valid_lines)
    return pd.read_csv(io.StringIO(csv_text))


def load_and_sample_patients(n: int = SUBSET_SIZE, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Load patients.csv and sample n patients."""
    print(f"Loading patients from {SYNTHEA_DATA_DIR / 'patients.csv'}...")
    df = _read_patients_csv(SYNTHEA_DATA_DIR / "patients.csv")
    print(f"  Total patients: {len(df)}")

    sampled = df.sample(n=min(n, len(df)), random_state=seed)

    # Compute age
    sampled["BIRTHDATE"] = pd.to_datetime(sampled["BIRTHDATE"], format="%Y-%m-%d", errors="coerce")
    sampled = sampled.dropna(subset=["BIRTHDATE"])
    today = date.today()
    sampled["AGE"] = sampled["BIRTHDATE"].apply(
        lambda bd: today.year - bd.year - ((today.month, today.day) < (bd.month, bd.day))
    )

    # Parse city and state from address
    parsed = sampled["ADDRESS"].apply(parse_address)
    sampled["CITY"] = parsed.apply(lambda x: x[0])
    sampled["STATE"] = parsed.apply(lambda x: x[1])

    # Drop PII columns
    pii_columns = ["SSN", "DRIVERS", "PASSPORT", "FIRST", "LAST", "MAIDEN", "PREFIX", "SUFFIX"]
    sampled = sampled.drop(columns=[c for c in pii_columns if c in sampled.columns])

    print(f"  Sampled {len(sampled)} patients, age range: {sampled['AGE'].min()}-{sampled['AGE'].max()}")
    return sampled


def filter_table_to_patients(
    filename: str,
    patient_ids: set,
    patient_col: str = "PATIENT",
    chunksize: int = 50_000,
    filter_codes: list[str] | None = None,
    code_col: str | None = None,
) -> pd.DataFrame:
    """Filter a CSV table to only rows matching the patient subset.
    Uses chunked reading for large files.
    """
    filepath = SYNTHEA_DATA_DIR / filename
    print(f"Filtering {filename}...")

    chunks = []
    total_rows = 0
    for chunk in pd.read_csv(filepath, chunksize=chunksize):
        filtered = chunk[chunk[patient_col].isin(patient_ids)]
        if filter_codes is not None and code_col is not None:
            filtered = filtered[filtered[code_col].astype(str).isin(filter_codes)]
        chunks.append(filtered)
        total_rows += len(chunk)

    result = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
    print(f"  {filename}: {total_rows} total rows -> {len(result)} matching rows")
    return result


def load_all_tables(patients_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Load and filter all related tables to the patient subset."""
    patient_ids = set(patients_df["ID"])

    tables = {"patients": patients_df}

    # Conditions
    tables["conditions"] = filter_table_to_patients("conditions.csv", patient_ids)

    # Medications
    tables["medications"] = filter_table_to_patients("medications.csv", patient_ids)

    # Encounters
    tables["encounters"] = filter_table_to_patients("encounters.csv", patient_ids)

    # Observations - filter to key LOINC codes only (file is 630MB)
    tables["observations"] = filter_table_to_patients(
        "observations.csv", patient_ids,
        filter_codes=KEY_LOINC_CODES, code_col="CODE"
    )

    # Parse date columns
    for name in ["conditions", "medications"]:
        for col in ["START", "STOP"]:
            if col in tables[name].columns:
                tables[name][col] = pd.to_datetime(tables[name][col], errors="coerce")

    if "DATE" in tables["encounters"].columns:
        tables["encounters"]["DATE"] = pd.to_datetime(tables["encounters"]["DATE"], errors="coerce")

    if "DATE" in tables["observations"].columns:
        tables["observations"]["DATE"] = pd.to_datetime(tables["observations"]["DATE"], errors="coerce")

    # Ensure VALUE column in observations is numeric string (for parquet compatibility)
    if "VALUE" in tables["observations"].columns:
        tables["observations"]["VALUE"] = tables["observations"]["VALUE"].astype(str)

    return tables


def save_tables(tables: dict[str, pd.DataFrame], output_dir: Path = RAW_DIR):
    """Save all tables as Parquet files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        path = output_dir / f"{name}.parquet"
        df.to_parquet(path, index=False)
        print(f"  Saved {name}.parquet ({len(df)} rows)")


def load_raw_tables(input_dir: Path = RAW_DIR) -> dict[str, pd.DataFrame]:
    """Load previously saved Parquet tables."""
    tables = {}
    for path in input_dir.glob("*.parquet"):
        tables[path.stem] = pd.read_parquet(path)
    return tables


def run():
    """Main entry point: sample patients, filter tables, save."""
    patients = load_and_sample_patients()
    tables = load_all_tables(patients)

    print("\nSaving to Parquet...")
    save_tables(tables)

    print("\nSummary:")
    for name, df in tables.items():
        print(f"  {name}: {len(df)} rows, {len(df.columns)} columns")


if __name__ == "__main__":
    run()
