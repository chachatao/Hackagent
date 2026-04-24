#!/usr/bin/env python3
"""
scripts/generate_demo_csv.py

Generates ~2000-row demo CSV for HealthIntel pipeline showcase.

Design:
  - PHM-stratified base rows across all 6 segments
  - Extra/irrelevant columns: full_name, phone, notes (PII / unstructured)
  - `address` instead of `city` — model must extract city from address string
  - Small, non-overlapping format defects (date variants, gender abbreviations,
    condition abbreviations, medication brand names, missing values, age outliers,
    duplicate rows)
  - Semantic contradiction rows (gender-condition, age-condition, med-condition mismatch)
  - Conflicting patient_id (same ID, different clinical data)
  - 2 addresses with cities outside the canonical list → should map to "Other"
"""

import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
from backend.canon import CANONICAL_CITIES  # noqa: E402

random.seed(42)
np.random.seed(42)

# ── Address generation ────────────────────────────────────────────────────────
CITY_STREETS = {
    "Newmarket":                 ["Yonge St", "Davis Dr", "Mulock Dr", "Queen St", "Eagle St"],
    "Aurora":                    ["Yonge St", "Wellington St", "Industrial Pkwy", "Leslie St"],
    "East Gwillimbury":          ["Green Lane", "Mount Albert Rd", "Queensville Sideroad"],
    "Bradford West Gwillimbury": ["Holland St", "Line 6", "Dissette St"],
    "Barrie":                    ["Dunlop St", "Bayfield St", "Cundles Rd", "Essa Rd"],
    "Whitchurch-Stouffville":    ["Main St", "Stouffville Rd", "Mostar St"],
    "Georgina":                  ["The Queensway S", "Lake Dr", "Black River Rd"],
}
CITY_POSTCODES = {
    "Newmarket":                 ["L3Y 5T4", "L3X 2P7", "L3Y 8B2"],
    "Aurora":                    ["L4G 3H1", "L4G 7K2", "L4G 1M5"],
    "East Gwillimbury":          ["L9N 1H2", "L0G 1V0", "L9N 0B5"],
    "Bradford West Gwillimbury": ["L3Z 2A1", "L3Z 0P4", "L3Z 1P7"],
    "Barrie":                    ["L4M 3C2", "L4N 8B5", "L4N 3R7"],
    "Whitchurch-Stouffville":    ["L4A 7X3", "L4A 8H1", "L4A 3N9"],
    "Georgina":                  ["L4P 3E1", "L0E 1R0", "L4P 1A2"],
}

def make_address(city: str) -> str:
    num    = random.randint(10, 999)
    street = random.choice(CITY_STREETS[city])
    postal = random.choice(CITY_POSTCODES[city])
    return f"{num} {street}, {city}, ON {postal}"


# ── Name / phone generation ───────────────────────────────────────────────────
MALE_FIRST = [
    "James","Michael","David","Robert","William","John","Richard",
    "Thomas","Daniel","Matthew","Andrew","Kevin","Brian","Jason",
    "Ryan","Mark","Christopher","Steven","Edward","George",
]
FEMALE_FIRST = [
    "Sarah","Emily","Jennifer","Amanda","Jessica","Ashley",
    "Lauren","Michelle","Lisa","Rebecca","Karen","Christine",
    "Diana","Patricia","Susan","Margaret","Helen","Catherine","Grace","Anna",
]
LAST_NAMES = [
    "Thornton","Chen","Patel","Singh","Kim","Wilson","Brown","Taylor",
    "Anderson","Martin","Thompson","Garcia","Rodriguez","Lee","Walker",
    "Robinson","Lewis","Young","Hall","Allen","Wright","Scott",
    "Green","Adams","Baker","Hill","Nelson","Carter","Mitchell","Turner",
]

def make_name(gender: str) -> str:
    pool  = MALE_FIRST if gender == "Male" else FEMALE_FIRST
    first = random.choice(pool)
    last  = random.choice(LAST_NAMES)
    if random.random() < 0.3:
        mid = random.choice("ABCDEFGHJKLMNPRSTW")
        return f"{first} {mid}. {last}"
    return f"{first} {last}"

def make_phone() -> str:
    area = random.choice(["905", "647", "416", "249"])
    return f"{area}-{random.randint(200, 999)}-{random.randint(1000, 9999)}"


NOTES_POOL = [
    "Patient reports fatigue and mild headache",
    "Follow-up appointment scheduled",
    "Patient compliant with medication regimen",
    "Reports occasional shortness of breath",
    "No new complaints at this visit",
    "Patient requests referral to specialist",
    "BP well-controlled on current medication",
    "Patient reports improved sleep quality",
    "Routine check-up, no concerns raised",
    "Patient advised on lifestyle modifications",
    "Lab results pending review",
    "Mild side effects noted, monitoring",
    "Patient educated on diet and exercise",
    "Referral to physiotherapy arranged",
]

CLINICS = [
    "York Region Family Health Team",
    "Barrie Community Clinic",
    "Aurora Medical Centre",
    "Newmarket Walk-In",
]


# ── PHM segment condition/medication pools ────────────────────────────────────
SEG1_PAIRS = [
    ("No chronic conditions", "None"),
    ("Preventive care visit", "None"),
]

SEG2A_PAIRS = [
    ("Essential hypertension",    "Amlodipine 5mg"),
    ("Essential hypertension",    "Lisinopril 10mg"),
    ("Type 2 diabetes mellitus",  "Metformin 500mg"),
    ("Type 2 diabetes mellitus",  "Empagliflozin 10mg"),
    ("Obesity",                   "Orlistat 120mg"),
    ("Hypothyroidism",            "Levothyroxine 50mcg"),
    ("Asthma",                    "Salbutamol inhaler"),
    ("Asthma",                    "Fluticasone inhaler"),
    ("COPD",                      "Tiotropium inhaler"),
    ("Osteoarthritis",            "Ibuprofen 400mg"),
    ("Osteoarthritis",            "Naproxen 250mg"),
    ("Osteoporosis",              "Alendronate 70mg"),
    ("Hyperlipidemia",            "Atorvastatin 20mg"),
    ("Atrial fibrillation",       "Apixaban 5mg"),
    ("Atrial fibrillation",       "Metoprolol 25mg"),
    ("CKD stage 2",               "Lisinopril 10mg"),
    ("Prediabetes",               "None"),
    ("Metabolic syndrome",        "Metformin 500mg"),
]

SEG2B_PAIRS = [
    ("Generalized anxiety disorder", "Sertraline 50mg"),
    ("Depression",                   "Escitalopram 10mg"),
    ("Depression",                   "Fluoxetine 20mg"),
    ("PTSD",                         "Venlafaxine 75mg"),
    ("Panic disorder",               "Clonazepam 0.5mg"),
    ("Social anxiety disorder",      "Sertraline 50mg"),
    ("OCD",                          "Fluoxetine 20mg"),
]

SEG3A_PAIRS = [
    ("Heart failure with reduced ejection fraction", "Carvedilol 6.25mg"),
    ("Heart failure with reduced ejection fraction", "Furosemide 40mg"),
    ("Coronary artery disease",  "Aspirin 81mg"),
    ("Coronary artery disease",  "Clopidogrel 75mg"),
    ("Stroke",                   "Aspirin 81mg"),
    ("Alzheimer's disease",      "Donepezil 10mg"),
    ("Parkinson's disease",      "Levodopa 100mg"),
    ("Multiple sclerosis",       "Interferon beta-1a"),
    ("Epilepsy",                 "Levetiracetam 500mg"),
    ("CKD stage 3",              "Furosemide 40mg"),
    ("Breast cancer stage II",   "Tamoxifen 20mg"),
    ("Breast cancer stage II",   "Letrozole 2.5mg"),
    ("Colon cancer stage II",    "Capecitabine 500mg"),
    ("Prostate cancer",          "Leuprolide 7.5mg"),
]

SEG3B_PAIRS = [
    ("Major depressive disorder", "Mirtazapine 15mg"),
    ("Major depressive disorder", "Quetiapine 50mg"),
    ("Bipolar disorder",          "Lithium 300mg"),
    ("Bipolar disorder",          "Valproate 500mg"),
]

SEG4_PAIRS = [
    ("Lung cancer",                  "Morphine 10mg"),
    ("Lung cancer",                  "Dexamethasone 4mg"),
    ("Metastatic breast cancer",     "Letrozole 2.5mg"),
    ("Metastatic breast cancer",     "Morphine 10mg"),
    ("End-stage renal disease",      "Furosemide 40mg"),
    ("Advanced Alzheimer's disease", "Donepezil 10mg"),
    ("Advanced Alzheimer's disease", "Quetiapine 50mg"),
]

SEGMENT_SPECS = [
    # (label, count, age_lo, age_hi, pairs)
    ("1",  240, 18, 45, SEG1_PAIRS),
    ("2A", 700, 30, 70, SEG2A_PAIRS),
    ("2B", 300, 18, 55, SEG2B_PAIRS),
    ("3A", 500, 50, 85, SEG3A_PAIRS),
    ("3B", 160, 25, 65, SEG3B_PAIRS),
    ("4",  100, 55, 90, SEG4_PAIRS),
]

CITY_WEIGHTS = [1.4, 1.1, 0.7, 0.7, 1.5, 0.8, 0.8]  # rough population weighting

def random_date() -> str:
    year  = random.choice([2023, 2024, 2025])
    month = random.randint(1, 12)
    day   = random.randint(1, 28)
    return f"{year}-{month:02d}-{day:02d}"


# ── Base row generation ───────────────────────────────────────────────────────
def generate_base_rows() -> pd.DataFrame:
    rows = []
    pid  = 1
    for _label, count, age_lo, age_hi, pairs in SEGMENT_SPECS:
        for _ in range(count):
            city   = random.choices(CANONICAL_CITIES, weights=CITY_WEIGHTS)[0]
            gender = random.choice(["Male", "Female"])
            cond, med = random.choice(pairs)
            rows.append({
                "patient_id": f"P{pid:04d}",
                "full_name":  make_name(gender),
                "phone":      make_phone(),
                "age":        random.randint(age_lo, age_hi),
                "gender":     gender,
                "address":    make_address(city),
                "condition":  cond,
                "medication": med,
                "visit_date": random_date(),
                "clinic":     random.choice(CLINICS),
                "notes":      random.choice(NOTES_POOL),
            })
            pid += 1
    return pd.DataFrame(rows)


# ── Defect helpers ────────────────────────────────────────────────────────────
def _pick(df: pd.DataFrame, n: int, used: set, eligible: list | None = None) -> list:
    pool   = eligible if eligible is not None else list(df.index)
    avail  = [i for i in pool if i not in used]
    chosen = random.sample(avail, min(n, len(avail)))
    used.update(chosen)
    return chosen


def inject_date_variants(df: pd.DataFrame, used: set, n: int = 5) -> pd.DataFrame:
    fmts = [
        lambda d: f"{d[8:]}/{d[5:7]}/{d[:4]}",             # DD/MM/YYYY
        lambda d: f"{d[5:7]}-{d[8:]}-{d[:4]}",             # MM-DD-YYYY
        lambda d: pd.Timestamp(d).strftime("%B %d %Y"),      # March 15 2024
        lambda d: d.replace("-", "/"),                       # YYYY/MM/DD
        lambda d: pd.Timestamp(d).strftime("%d %b %Y"),      # 15 Mar 2024
    ]
    for idx, fmt in zip(_pick(df, n, used), fmts):
        df.at[idx, "visit_date"] = fmt(df.at[idx, "visit_date"])
    return df


def inject_gender_variants(df: pd.DataFrame, used: set, n: int = 5) -> pd.DataFrame:
    variants = {
        "Male":   ["M", "male", "MALE", "m"],
        "Female": ["F", "female", "FEMALE", "f"],
    }
    for idx in _pick(df, n, used):
        g = df.at[idx, "gender"]
        df.at[idx, "gender"] = random.choice(variants[g])
    return df


def inject_condition_abbrevs(df: pd.DataFrame, used: set, n: int = 6) -> pd.DataFrame:
    abbrev_map = {
        "Essential hypertension":                       "HTN",
        "Type 2 diabetes mellitus":                     "T2DM",
        "Generalized anxiety disorder":                 "GAD",
        "Major depressive disorder":                    "MDD",
        "Heart failure with reduced ejection fraction": "CHF",
        "Atrial fibrillation":                          "AFib",
    }
    eligible = [i for i in df.index if df.at[i, "condition"] in abbrev_map]
    for idx in _pick(df, n, used, eligible):
        df.at[idx, "condition"] = abbrev_map[df.at[idx, "condition"]]
    return df


def inject_medication_brands(df: pd.DataFrame, used: set, n: int = 6) -> pd.DataFrame:
    brand_map = {
        "Atorvastatin 20mg":  "Lipitor",
        "Sertraline 50mg":    "Zoloft",
        "Metformin 500mg":    "Glucophage",
        "Furosemide 40mg":    "Lasix",
        "Fluoxetine 20mg":    "Prozac",
        "Escitalopram 10mg":  "Lexapro",
    }
    eligible = [i for i in df.index if df.at[i, "medication"] in brand_map]
    for idx in _pick(df, n, used, eligible):
        df.at[idx, "medication"] = brand_map[df.at[idx, "medication"]]
    return df


def inject_missing_medication(df: pd.DataFrame, used: set, n: int = 5) -> pd.DataFrame:
    eligible = [i for i in df.index if df.at[i, "medication"] not in ("None", "") ]
    for idx in _pick(df, n, used, eligible):
        df.at[idx, "medication"] = ""
    return df


def inject_age_outliers(df: pd.DataFrame, used: set, n: int = 5) -> pd.DataFrame:
    outlier_ages = [0, 1, 115, 120, 130]
    for idx, age in zip(_pick(df, n, used), outlier_ages):
        df.at[idx, "age"] = age
    return df


def inject_duplicates(df: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    dupes = df.sample(n, random_state=7).copy()
    return pd.concat([df, dupes], ignore_index=True)


# ── Semantic contradiction rows ───────────────────────────────────────────────
def make_contradiction_rows(start_pid: int) -> pd.DataFrame:
    pid  = start_pid
    rows = []

    def row(gender, age, cond, med):
        nonlocal pid
        city = random.choice(CANONICAL_CITIES)
        r = {
            "patient_id": f"P{pid:04d}",
            "full_name":  make_name(gender),
            "phone":      make_phone(),
            "age":        age,
            "gender":     gender,
            "address":    make_address(city),
            "condition":  cond,
            "medication": med,
            "visit_date": random_date(),
            "clinic":     random.choice(CLINICS),
            "notes":      random.choice(NOTES_POOL),
        }
        pid += 1
        return r

    # Gender-condition contradictions
    rows.append(row("Male",   58, "Breast cancer stage II",          "Tamoxifen 20mg"))
    rows.append(row("Female", 64, "Prostate cancer",                 "Leuprolide 7.5mg"))
    rows.append(row("Male",   51, "Breast cancer stage II",          "Letrozole 2.5mg"))

    # Age-condition implausibility
    rows.append(row("Male",   11, "Alzheimer's disease",             "Donepezil 10mg"))
    rows.append(row("Female", 13, "Coronary artery disease",         "Aspirin 81mg"))
    rows.append(row("Male",   93, "No chronic conditions",           "None"))

    # Condition-medication mismatch
    rows.append(row("Female", 47, "Epilepsy",                        "Metformin 500mg"))
    rows.append(row("Male",   35, "No chronic conditions",           "Morphine 10mg"))
    rows.append(row("Female", 52, "Generalized anxiety disorder",    "Leuprolide 7.5mg"))
    rows.append(row("Male",   61, "Essential hypertension",          "Levetiracetam 500mg"))

    return pd.DataFrame(rows)


# ── Conflicting patient_id ────────────────────────────────────────────────────
def inject_id_conflict(df: pd.DataFrame) -> pd.DataFrame:
    target = df[df["patient_id"] == "P0042"]
    if target.empty:
        return df
    conflict = target.iloc[0].to_dict()
    conflict["age"]       = int(conflict["age"]) + 23
    conflict["condition"] = "Type 2 diabetes mellitus"
    conflict["medication"] = "Metformin 500mg"
    conflict["visit_date"] = random_date()
    return pd.concat([df, pd.DataFrame([conflict])], ignore_index=True)


# ── "Other" city rows ─────────────────────────────────────────────────────────
def inject_other_city_rows(df: pd.DataFrame, start_pid: int) -> pd.DataFrame:
    other = [
        ("45 Yonge St, Markham, ON L3R 2E1",                       "Male",   44),
        ("88 Major Mackenzie Dr, Richmond Hill, ON L4C 1J5",        "Female", 37),
    ]
    rows = []
    pid  = start_pid
    for addr, gender, age in other:
        cond, med = random.choice(SEG2A_PAIRS)
        rows.append({
            "patient_id": f"P{pid:04d}",
            "full_name":  make_name(gender),
            "phone":      make_phone(),
            "age":        age,
            "gender":     gender,
            "address":    addr,
            "condition":  cond,
            "medication": med,
            "visit_date": random_date(),
            "clinic":     random.choice(CLINICS),
            "notes":      random.choice(NOTES_POOL),
        })
        pid += 1
    return pd.concat([df, pd.DataFrame(rows)], ignore_index=True)


# ── Comorbidity injection ─────────────────────────────────────────────────────
COMORBIDITY_PAIRS: dict[str, tuple[str, str]] = {
    "Essential hypertension":                       ("Hyperlipidemia",                              "Atorvastatin 20mg"),
    "Type 2 diabetes mellitus":                     ("Obesity",                                     "Orlistat 120mg"),
    "Obesity":                                      ("Essential hypertension",                      "Lisinopril 10mg"),
    "Hyperlipidemia":                               ("Essential hypertension",                      "Lisinopril 10mg"),
    "COPD":                                         ("Heart failure with reduced ejection fraction", "Carvedilol 6.25mg"),
    "Depression":                                   ("Generalized anxiety disorder",                "Sertraline 50mg"),
    "Major depressive disorder":                    ("Generalized anxiety disorder",                "Sertraline 50mg"),
    "Osteoarthritis":                               ("Osteoporosis",                                "Alendronate 70mg"),
    "Prediabetes":                                  ("Obesity",                                     "Orlistat 120mg"),
    "Epilepsy":                                     ("Depression",                                  "Escitalopram 10mg"),
    "CKD stage 2":                                  ("Essential hypertension",                      "Lisinopril 10mg"),
    "Atrial fibrillation":                          ("Heart failure with reduced ejection fraction", "Carvedilol 6.25mg"),
}


def inject_comorbidity_single_row(df: pd.DataFrame, used: set, frac: float = 0.12) -> pd.DataFrame:
    eligible = [i for i in df.index
                if i not in used
                and df.at[i, "condition"] in COMORBIDITY_PAIRS
                and ";" not in str(df.at[i, "condition"])]
    n = int(len(df) * frac)
    chosen = random.sample(eligible, min(n, len(eligible)))
    used.update(chosen)
    for idx in chosen:
        cond = df.at[idx, "condition"]
        sec_cond, sec_med = COMORBIDITY_PAIRS[cond]
        df.at[idx, "condition"] = f"{cond}; {sec_cond}"
        existing_med = str(df.at[idx, "medication"]).strip()
        if existing_med and existing_med.lower() not in ("none", "nan", ""):
            df.at[idx, "medication"] = f"{existing_med}; {sec_med}"
        else:
            df.at[idx, "medication"] = sec_med
    return df


def inject_comorbidity_multi_visit(df: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    from datetime import datetime, timedelta
    eligible = [i for i in df.index
                if df.at[i, "condition"] in COMORBIDITY_PAIRS
                and ";" not in str(df.at[i, "condition"])]
    chosen = random.sample(eligible, min(n, len(eligible)))
    extra = []
    for idx in chosen:
        sibling = df.loc[idx].to_dict()
        cond = sibling["condition"]
        sec_cond, sec_med = COMORBIDITY_PAIRS[cond]
        sibling["condition"]  = sec_cond
        sibling["medication"] = sec_med
        try:
            d = datetime.strptime(str(sibling["visit_date"]), "%Y-%m-%d")
            sibling["visit_date"] = (d + timedelta(days=random.randint(180, 365))).strftime("%Y-%m-%d")
        except Exception:
            pass
        sibling["notes"] = "Follow-up visit — new diagnosis"
        extra.append(sibling)
    return pd.concat([df, pd.DataFrame(extra)], ignore_index=True)


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print("Generating base rows...")
    df = generate_base_rows()
    print(f"  Base rows: {len(df)}")

    used: set = set()
    df = inject_date_variants(df, used)
    df = inject_gender_variants(df, used)
    df = inject_condition_abbrevs(df, used)
    df = inject_medication_brands(df, used)
    df = inject_missing_medication(df, used)
    df = inject_age_outliers(df, used)
    print(f"  Format defects injected: {len(used)} rows affected")

    contradictions = make_contradiction_rows(start_pid=len(df) + 1)
    df = pd.concat([df, contradictions], ignore_index=True)
    print(f"  Semantic contradiction rows: +{len(contradictions)}")

    df = inject_duplicates(df)
    print(f"  Duplicate rows: +5")

    df = inject_id_conflict(df)
    print(f"  Conflicting patient_id: +1")

    df = inject_other_city_rows(df, start_pid=len(df) + 1)
    print(f"  Other-city rows: +2")

    df = inject_comorbidity_single_row(df, used, frac=0.12)
    n_multi = (df["condition"].str.contains(";")).sum()
    print(f"  Comorbidity single-row: +{n_multi} rows with dual conditions")

    df = inject_comorbidity_multi_visit(df, n=20)
    print(f"  Comorbidity multi-visit: +20 second-visit rows")

    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    out = ROOT / "data" / "demoupload.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    print(f"\n✓ Written {len(df):,} rows to {out}")
    print(f"  Columns: {', '.join(df.columns)}")
    print("\nDefect breakdown:")
    print("  [Format]    date_format_variants     : 5")
    print("  [Format]    gender_abbreviations      : 5")
    print("  [Format]    condition_abbreviations   : 6")
    print("  [Format]    medication_brand_names    : 6")
    print("  [Format]    missing_medication        : 5")
    print("  [Format]    age_outliers              : 5")
    print("  [Format]    full_duplicate_rows       : 5")
    print("  [Semantic]  gender_condition_mismatch : 3")
    print("  [Semantic]  age_condition_implausible : 3")
    print("  [Semantic]  med_condition_mismatch    : 4")
    print("  [Semantic]  conflicting_patient_id    : 1")
    print("  [Column]    pii_columns (name/phone)  : present throughout")
    print("  [Column]    unstructured notes        : present throughout")
    print("  [Column]    address_not_city          : all rows (city embedded in string)")
    print("  [Column]    other_city_address        : 2")
    print("  [Comorbidity] single_row_dual_condition  : ~12%")
    print("  [Comorbidity] multi_visit_same_patient   : 20")


if __name__ == "__main__":
    main()
