"""
backend/psim_bucket.py

Keyword-based PSIM bucket classifier.
Assigns each patient condition to a two-layer bucket: {segment}-{category}

Segments:  1 / 2A / 2B / 3A / 3B / 4
Categories: healthy / cardiovascular / metabolic / respiratory /
            renal / cancer / neurological / mood / anxiety / musculoskeletal
"""
import numpy as np
import pandas as pd

# Rules ordered by priority (most severe / most specific first)
# (keyword_substring, segment, category)
KEYWORD_RULES: list[tuple[str, str, str]] = [
    # ── 4 Palliative ──────────────────────────────────────────────
    ("lung cancer",                "4",  "cancer"),
    ("metastatic",                 "4",  "cancer"),
    ("end-stage heart",            "4",  "cardiovascular"),
    ("end-stage renal",            "4",  "renal"),
    ("advanced alzheimer",         "4",  "neurological"),
    ("palliative",                 "4",  "general"),

    # ── 3A Physical Advanced ──────────────────────────────────────
    ("heart failure",              "3A", "cardiovascular"),
    ("congestive heart",           "3A", "cardiovascular"),
    ("coronary artery disease",    "3A", "cardiovascular"),
    ("stable coronary",            "3A", "cardiovascular"),
    ("coronary artery disease with angina", "3A", "cardiovascular"),
    ("myocardial",                 "3A", "cardiovascular"),
    ("atrial fibrillation - persistent", "3A", "cardiovascular"),
    ("breast cancer",              "3A", "cancer"),
    ("colon cancer",               "3A", "cancer"),
    ("prostate cancer",            "3A", "cancer"),
    ("lung cancer early",          "3A", "cancer"),
    ("lymphoma",                   "3A", "cancer"),
    ("alzheimer",                  "3A", "neurological"),
    ("parkinson",                  "3A", "neurological"),
    ("stroke",                     "3A", "neurological"),
    ("multiple sclerosis",         "3A", "neurological"),
    ("epilepsy",                   "3A", "neurological"),
    ("ckd stage 3",                "3A", "renal"),
    ("ckd stage 4",                "3A", "renal"),
    ("chronic kidney disease stage 3", "3A", "renal"),
    ("chronic kidney disease stage 4", "3A", "renal"),

    # ── 3B Mental Advanced ────────────────────────────────────────
    ("major depressive disorder",  "3B", "mood"),
    ("bipolar",                    "3B", "mood"),

    # ── 2A Physical Early ─────────────────────────────────────────
    ("hypertension",               "2A", "cardiovascular"),
    ("atrial fibrillation",        "2A", "cardiovascular"),
    ("isolated systolic",          "2A", "cardiovascular"),
    ("hyperlipidemia",             "2A", "cardiovascular"),
    ("mixed hyperlipidemia",       "2A", "cardiovascular"),
    ("pure hypercholesterolemia",  "2A", "cardiovascular"),
    ("type 2 diabetes",            "2A", "metabolic"),
    ("obesity",                    "2A", "metabolic"),
    ("hypothyroidism",             "2A", "metabolic"),
    ("prediabetes",                "2A", "metabolic"),
    ("metabolic syndrome",         "2A", "metabolic"),
    ("asthma",                     "2A", "respiratory"),
    ("copd",                       "2A", "respiratory"),
    ("ckd stage 1",                "2A", "renal"),
    ("ckd stage 2",                "2A", "renal"),
    ("chronic kidney disease stage 1", "2A", "renal"),
    ("chronic kidney disease stage 2", "2A", "renal"),
    ("chronic kidney disease",     "2A", "renal"),
    ("osteoarthritis",             "2A", "musculoskeletal"),
    ("osteoporosis",               "2A", "musculoskeletal"),

    # ── 2B Mental Early ───────────────────────────────────────────
    ("major depressive",           "2B", "mood"),
    ("depression",                 "2B", "mood"),
    ("ptsd",                       "2B", "mood"),
    ("social anxiety",             "2B", "anxiety"),
    ("panic disorder",             "2B", "anxiety"),
    ("anxiety",                    "2B", "anxiety"),
    ("ocd",                        "2B", "anxiety"),
    ("obsessive",                  "2B", "anxiety"),

    # ── 1 Prevention / Healthy ────────────────────────────────────
    ("no chronic",                 "1",  "healthy"),
    ("preventive",                 "1",  "healthy"),
    ("obesity risk",               "1",  "healthy"),
    ("prediabetes",                "1",  "healthy"),
]

SEVERITY_ORDER = ["4", "3A", "3B", "2A", "2B", "1"]
MIN_BUCKET_SIZE = 20


def condition_to_bucket(condition: str) -> tuple[str, str]:
    c = condition.lower()
    for kw, seg, cat in KEYWORD_RULES:
        if kw in c:
            return seg, cat
    return "1", "healthy"


def assign_buckets(df: pd.DataFrame, cond_col: str) -> pd.DataFrame:
    """Return df with 'psim_segment' and 'psim_bucket' columns added."""
    pairs = df[cond_col].fillna("").apply(condition_to_bucket)
    segs  = [p[0] for p in pairs]
    df = df.copy()
    df["psim_segment"] = segs
    df["psim_bucket"]  = [f"{s}-{p[1]}" for s, p in zip(segs, pairs)]
    return df


def apply_granularity_strategy(df: pd.DataFrame, strategy: str) -> pd.DataFrame:
    """Remap psim_segment/psim_bucket based on LLM-chosen granularity.
    'fine' = keep 2A/2B/3A/3B separate (default).
    'coarse'/'minimal' = merge 2A+2B→'2', 3A+3B→'3'.
    """
    if strategy in ("coarse", "minimal"):
        df = df.copy()
        df["psim_segment"] = df["psim_segment"].replace(
            {"2A": "2", "2B": "2", "3A": "3", "3B": "3"}
        )
        cat = df["psim_bucket"].str.split("-", n=1).str[1]
        df["psim_bucket"] = df["psim_segment"] + "-" + cat
    return df


def merge_small_buckets(df: pd.DataFrame, min_size: int = MIN_BUCKET_SIZE) -> tuple[pd.DataFrame, list[str]]:
    """Merge buckets below min_size into a segment-level fallback bucket."""
    merges: list[str] = []
    counts = df["psim_bucket"].value_counts()
    for bucket, n in counts.items():
        if n < min_size:
            seg = bucket.split("-")[0]
            fallback = f"{seg}-general"
            df.loc[df["psim_bucket"] == bucket, "psim_bucket"] = fallback
            merges.append(f"{bucket} ({n} patients) → {fallback}")
    return df, merges


def shuffle_within_buckets(df: pd.DataFrame) -> pd.DataFrame:
    """
    Within each PSIM bucket shuffle age and gender independently.
    visit_date, condition, medication, city, clinic stay fixed per row.
    Uses numpy arrays to avoid pandas 2.x Copy-on-Write assignment errors.
    """
    out = df.copy()
    label_to_pos = {lbl: i for i, lbl in enumerate(df.index)}
    for col in ("age", "gender"):
        if col not in df.columns:
            continue
        arr = out[col].to_numpy(copy=True)
        for _, grp in df.groupby("psim_bucket"):
            if len(grp) < 2:
                continue
            positions = [label_to_pos[lbl] for lbl in grp.index]
            perm      = np.random.permutation(len(positions))
            orig_vals = arr[positions].copy()
            for i, p in enumerate(positions):
                arr[p] = orig_vals[perm[i]]
        out[col] = arr
    return out


def add_noise(df: pd.DataFrame) -> pd.DataFrame:
    """Add ±2 year age jitter and ±7 day date jitter."""
    out = df.copy()

    if "age" in out.columns:
        noise = np.random.randint(-2, 3, size=len(out))
        out["age"] = (pd.to_numeric(out["age"], errors="coerce").fillna(40).astype(int) + noise).clip(0, 100)

    if "visit_date" in out.columns:
        dates = pd.to_datetime(out["visit_date"], errors="coerce")
        offsets = pd.to_timedelta(np.random.randint(-7, 8, size=len(out)), unit="D")
        jittered = (dates + offsets).dt.strftime("%Y-%m-%d")
        out["visit_date"] = jittered.where(dates.notna(), out["visit_date"])

    return out
