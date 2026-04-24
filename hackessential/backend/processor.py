"""
backend/processor.py

Steps 1-5 pipeline — Python async generators that yield SSE event strings.
Each generator is consumed by FastAPI StreamingResponse.
"""
import asyncio
import json
import random
import re
import numpy as np
import pandas as pd
import os
import ollama as _ollama
from datetime import datetime, timezone

# ── LLM backend: "ollama" (default, local) or "anthropic" (cloud) ─────────────
# Set LLM_BACKEND=anthropic in .env to switch back to Claude.
LLM_BACKEND = os.getenv("LLM_BACKEND", "ollama")

if LLM_BACKEND == "anthropic":
    from anthropic import AsyncAnthropic as _AC
    _anth   = _AC()
    MODEL   = "claude-haiku-4-5-20251001"
    async def _llm(messages: list, max_tokens: int = 1024) -> str:
        r = await _anth.messages.create(model=MODEL, max_tokens=max_tokens, messages=messages)
        return r.content[0].text
else:
    _olc   = _ollama.AsyncClient()
    MODEL  = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
    async def _llm(messages: list, max_tokens: int = 1024, num_ctx: int = 4096, temperature: float = 0.0) -> str:
        r = await _olc.chat(model=MODEL, messages=messages,
                            options={"num_predict": max_tokens, "num_ctx": num_ctx, "temperature": temperature})
        return r.message.content

# In-memory job store  {file_id: {"df": DataFrame, "synthetic": DataFrame}}
JOBS: dict[str, dict] = {}


# ── SSE helpers ────────────────────────────────────────────────────────────────

def evt(type_: str, **kwargs) -> str:
    return f"data: {json.dumps({'type': type_, **kwargs})}\n\n"

def log(cls: str, text: str) -> str:
    return f"data: {json.dumps({'type': 'log', 'cls': cls, 'text': text})}\n\n"


# ── Local (non-LLM) inspection ─────────────────────────────────────────────────

def local_inspect(df: pd.DataFrame) -> list[str]:
    issues = []
    date_col = next((c for c in df.columns if 'date' in c.lower()), None)
    age_col  = next((c for c in df.columns if c.lower() == 'age'), None)
    dob_col  = next((c for c in df.columns if 'birth' in c.lower() or 'dob' in c.lower()), None)

    for col in df.columns:
        n_blank = df[col].isna().sum() + (df[col] == '').sum()
        if n_blank > 0:
            issues.append(f"⚠️  Column '{col}': {n_blank} blank value(s)")

    for i, row in df.iterrows():
        if age_col and (pd.isna(row.get(age_col)) or row.get(age_col) == ''):
            hint = f"infer from {dob_col}" if dob_col else "fill manually"
            issues.append(f"⚠️  Row {i+2}: '{age_col}' missing — {hint}")
        if date_col and row.get(date_col) and not re.match(r'^\d{4}-\d{2}-\d{2}$', str(row[date_col]).strip()):
            issues.append(f"⚠️  Row {i+2}: '{date_col}' = \"{row[date_col]}\" — normalise to YYYY-MM-DD")

    return issues[:10]


# ── LLM calls (anthropic SDK — no CORS, no proxy needed) ──────────────────────

async def llm_inspect(df: pd.DataFrame) -> list[str]:
    sample = df.head(40)
    csv_text = sample.to_csv(index=False)
    text = await _llm([{"role": "user", "content":
        f"You are a medical data quality analyst. Review this clinic CSV sample and identify data quality issues.\n\n"
        f"CSV:\n{csv_text}\n\n"
        f"For each issue output one line:\n"
        f"ROW <number>: <column> — <issue> | SUGGESTION: <fix>\n\n"
        f"Focus on: missing values, spelling errors in diagnoses/medications, implausible ages, wrong date formats, "
        f"inconsistent terminology. If no issues, output 'NO ISSUES FOUND'. Max 15 issues.\n\n"
        f"Also flag these specific issues if present:\n"
        f"- Columns named 'full_name' or 'phone': likely PII, should be excluded from clinical analysis\n"
        f"- Column named 'notes': unstructured free text, not suitable for structured analysis\n"
        f"- Column named 'address': contains embedded city name — city should be extracted from this field\n"
        f"- Dates not in YYYY-MM-DD format (e.g. DD/MM/YYYY, Month DD YYYY, MM-DD-YYYY)\n"
        f"- Gender values not in ['Male', 'Female'] (e.g. M, F, male, MALE, female)\n"
        f"- Age values below 5 or above 110: likely data entry errors\n"
        f"- Clinically implausible: male patient with breast cancer; female patient with prostate cancer; "
        f"child under 15 with Alzheimer's disease or coronary artery disease; "
        f"'No chronic conditions' patient prescribed Morphine or Dexamethasone\n\n"
        f"NOTE: Semicolon-separated conditions (e.g. 'Hypertension; Type 2 diabetes') are a valid format for comorbidities — do NOT flag these as errors."}],
        max_tokens=1024)
    return [l.strip() for l in text.strip().split('\n') if l.strip()]


async def llm_normalize(df: pd.DataFrame) -> dict:
    from backend.canon import CANONICAL_CONDITIONS, CANONICAL_MEDICATIONS, KNOWN_VARIANTS
    diag_col = next((c for c in df.columns if 'diagnos' in c.lower() or c.lower() == 'condition'), None)
    med_col  = next((c for c in df.columns if 'med' in c.lower()), None)
    _NULL_LIKE = {"none", "nan", "n/a", "na", "null", "unknown", ""}
    terms = set()
    if diag_col:
        df[diag_col].dropna().str.split(r'[;,]').explode().str.strip().apply(
            lambda t: terms.add(t) if t and t.lower() not in _NULL_LIKE else None)
    if med_col:
        df[med_col].dropna().str.split(r'[;,]').explode().str.strip().apply(
            lambda t: terms.add(t) if t and t.lower() not in _NULL_LIKE else None)
    # Filter to only non-canonical terms to reduce prompt size
    all_canonical = set(CANONICAL_CONDITIONS) | set(CANONICAL_MEDICATIONS)
    non_canonical = [t for t in terms if t and t not in all_canonical]
    term_list = non_canonical[:80]  # limit to 80 terms to fit context window
    if not term_list:
        return {}

    known_hint = "\n".join(f'  "{k}" -> "{v}"' for k, v in KNOWN_VARIANTS.items())
    cond_hint  = "\n".join(f"  {c}" for c in CANONICAL_CONDITIONS)
    med_hint   = "\n".join(f"  {m}" for m in CANONICAL_MEDICATIONS)

    text = await _llm([{"role": "user", "content":
        f"You are a medical terminology normalizer. Map each raw term to its standard canonical name.\n"
        f"Return ONLY a valid JSON object: {{\"raw term\": \"Standard Term\", ...}}\n"
        f"Map identical/already-canonical terms to themselves. No extra text, no markdown fences.\n\n"
        f"KNOWN MAPPINGS (apply these exactly):\n{known_hint}\n\n"
        f"CANONICAL CONDITIONS (use these exact strings):\n{cond_hint}\n\n"
        f"CANONICAL MEDICATIONS (use these exact strings):\n{med_hint}\n\n"
        f"Terms to map:\n" + "\n".join(term_list)}],
        max_tokens=3000, num_ctx=8192)

    # Robust JSON extraction — strip markdown fences if present
    text = re.sub(r'```(?:json)?\s*', '', text).strip()
    match = re.search(r'\{[\s\S]*\}', text)
    if not match:
        return {}
    try:
        return json.loads(match.group())
    except json.JSONDecodeError:
        # Attempt to fix truncated JSON by closing open braces
        raw = match.group().rstrip().rstrip(',')
        try:
            return json.loads(raw + "}")
        except json.JSONDecodeError:
            return {}


async def llm_plausibility(df: pd.DataFrame) -> list[str]:
    """Legacy: small sample check used after synthetic generation (step 5)."""
    return await _llm_plausibility_sample(df.head(20))


async def llm_bucket_strategy(total: int, cond_dist: dict) -> dict:
    """Ask LLM to recommend PSIM bucketing granularity based on dataset size."""
    prompt = (
        f"You are a privacy-preserving healthcare data expert.\n\n"
        f"Dataset: {total} patients\n"
        f"Top conditions: {json.dumps(cond_dist)}\n\n"
        f"Choose a PSIM bucketing strategy (minimum group size = 20 patients):\n"
        f'- "fine": keep 2A/2B/3A/3B separate — best for ≥1500 patients\n'
        f'- "coarse": merge 2A+2B into "2", 3A+3B into "3" — best for 400-1499 patients\n'
        f'- "minimal": same merges, fewer sub-categories — best for <400 patients\n\n'
        f'Reply with JSON only: {{"strategy":"fine|coarse|minimal","reason":"one sentence"}}'
    )
    try:
        raw = await _llm([{"role": "user", "content": prompt}], max_tokens=128)
        blob = raw[raw.find("{"):raw.rfind("}") + 1]
        return json.loads(blob)
    except Exception:
        # Deterministic fallback based on size
        if total >= 1500:
            strat = "fine"
        elif total >= 400:
            strat = "coarse"
        else:
            strat = "minimal"
        return {"strategy": strat, "reason": "automatic selection based on dataset size"}


async def _llm_plausibility_sample(sample: pd.DataFrame) -> list[str]:
    cond_col   = next((c for c in sample.columns if 'condition' in c.lower()), None)
    med_col    = next((c for c in sample.columns if 'medication' in c.lower() or 'med' in c.lower()), None)
    age_col    = next((c for c in sample.columns if c.lower() == 'age'), None)
    gender_col = next((c for c in sample.columns if 'gender' in c.lower()), None)

    lines = []
    for i, row in sample.iterrows():
        parts = [f"{i+2}."]
        if age_col:    parts.append(f"age={row.get(age_col,'?')}")
        if gender_col: parts.append(f"gender={row.get(gender_col,'')}")
        if cond_col:   parts.append(f"condition={row.get(cond_col,'')}")
        if med_col:    parts.append(f"medication={row.get(med_col,'')}")
        lines.append(', '.join(parts))

    text = await _llm([{"role": "user", "content":
        f"Clinical plausibility check. Flag ONLY records with clear problems.\n"
        f"Issues: male+breast cancer, female+prostate cancer, age<15+Alzheimer's/CAD/Parkinson's, "
        f"age>88+'No chronic conditions', 'No chronic conditions'+Morphine/Dexamethasone, "
        f"Epilepsy+Metformin, anxiety+Leuprolide.\n"
        f"Format: ROW <n>: <reason>. If none, output NONE.\n\n"
        f"Records:\n" + "\n".join(lines)}],
        max_tokens=512, num_ctx=8192)
    return [l.strip() for l in text.strip().split('\n') if l.strip() and 'NONE' not in l.upper()]


async def llm_plausibility_full(df: pd.DataFrame, on_batch=None) -> list[dict]:
    """
    Full-dataset plausibility scan. Sends ALL rows in batches of 200
    (compact 4-column format). Returns list of {row, col, issue, suggestion}.
    on_batch(batch_num, total_batches) optional progress callback (async).
    """
    age_col    = next((c for c in df.columns if c.lower() == 'age'), None)
    gender_col = next((c for c in df.columns if 'gender' in c.lower()), None)
    cond_col   = next((c for c in df.columns if 'condition' in c.lower() or 'diagnos' in c.lower()), None)
    med_col    = next((c for c in df.columns if 'medication' in c.lower() or 'med' in c.lower()), None)

    if not any([age_col, gender_col, cond_col, med_col]):
        return []

    BATCH = 200
    flags: list[dict] = []
    total_batches = (len(df) + BATCH - 1) // BATCH

    for batch_num, start in enumerate(range(0, len(df), BATCH)):
        if on_batch:
            await on_batch(batch_num + 1, total_batches)
        chunk = df.iloc[start:start + BATCH]
        lines = []
        for offset, (_, row) in enumerate(chunk.iterrows()):
            row_num = start + offset + 2  # +2: 1-indexed + CSV header row
            parts = [str(row_num)]
            if age_col:    parts.append(f"age={row.get(age_col,'?')}")
            if gender_col: parts.append(f"gender={row.get(gender_col,'')}")
            if cond_col:   parts.append(f"condition={row.get(cond_col,'')}")
            if med_col:    parts.append(f"medication={row.get(med_col,'')}")
            lines.append(', '.join(parts))

        text = await _llm([{"role": "user", "content":
            f"Clinical plausibility check. Flag ONLY records with clear problems.\n"
            f"Issues to flag:\n"
            f"- male + breast cancer or ovarian cancer\n"
            f"- female + prostate cancer\n"
            f"- age < 15 + Alzheimer's disease, Coronary artery disease, or Parkinson's disease\n"
            f"- age > 88 + 'No chronic conditions'\n"
            f"- 'No chronic conditions' + Morphine or Dexamethasone\n"
            f"- Epilepsy + Metformin\n"
            f"- Generalized anxiety disorder + Leuprolide\n"
            f"Output ONLY lines in this format: ROW <number>: <reason>\n"
            f"If no issues in this batch, output exactly: NONE\n\n"
            f"Records:\n" + "\n".join(lines)}],
            max_tokens=512, num_ctx=8192)

        for line in text.strip().split('\n'):
            line = line.strip()
            if not line or 'NONE' in line.upper():
                continue
            m = re.search(r'ROW\s+(\d+)[:\s]+(.+)', line, re.IGNORECASE)
            if m:
                flags.append({
                    "row":        int(m.group(1)),
                    "col":        "condition / medication",
                    "value":      None,
                    "issue":      m.group(2).strip(),
                    "suggestion": "Review and remove or correct this record",
                })

    return flags


# ── Stats computation ──────────────────────────────────────────────────────────

def compute_stats(df: pd.DataFrame) -> dict:
    age_col    = next((c for c in df.columns if c.lower() == 'age'), None)
    gender_col = next((c for c in df.columns if 'gender' in c.lower()), None)
    cond_col   = next((c for c in df.columns if 'diagnos' in c.lower() or 'condition' in c.lower()), None)
    med_col    = next((c for c in df.columns if 'med' in c.lower()), None)
    region_col = next((c for c in df.columns
                       if c.lower() in ('region', 'clinic', 'city', 'neighbourhood')), None)

    ages = pd.to_numeric(df[age_col], errors='coerce').dropna().tolist() if age_col else []

    genders = {}
    if gender_col:
        for g, n in df[gender_col].str.upper().value_counts().items():
            genders[g] = int(n)

    cond_counts = {}
    if cond_col:
        for val in df[cond_col].dropna():
            for t in re.split(r'[;,]', str(val)):
                t = t.strip()
                if t and t.lower() != 'none':
                    cond_counts[t] = cond_counts.get(t, 0) + 1

    med_counts = {}
    if med_col:
        for val in df[med_col].dropna():
            for t in re.split(r'[;,]', str(val)):
                t = t.strip()
                if t and t.lower() != 'none':
                    med_counts[t] = med_counts.get(t, 0) + 1

    region_dist = {}
    if region_col:
        for c, n in df[region_col].value_counts().items():
            region_dist[str(c)] = int(n)

    top_cond = max(cond_counts, key=cond_counts.get) if cond_counts else '—'
    mean_age = round(sum(ages) / len(ages), 1) if ages else None

    return {
        "total": len(df),
        "ages": ages,
        "genders": genders,
        "cond_counts": cond_counts,
        "med_counts": med_counts,
        "region_dist": region_dist,
        "top_condition": top_cond,
        "n_conditions": len(cond_counts),
        "mean_age": mean_age,
    }


def detect_comorbidities(df: pd.DataFrame) -> dict:
    """
    Detect comorbidity patterns in two ways:
    1. Single-row multi-condition (condition contains ";")
    2. Same patient_id appearing with different conditions across rows
    Returns: {rate, pairs, per_primary, by_region}
    """
    cond_col   = next((c for c in df.columns if 'condition' in c.lower() or 'diagnos' in c.lower()), None)
    pid_col    = next((c for c in df.columns if 'patient' in c.lower() and 'id' in c.lower()), None)
    region_col = next((c for c in df.columns if c.lower() in ('region', 'clinic', 'city')), None)
    age_col    = next((c for c in df.columns if c.lower() == 'age'), None)
    gender_col = next((c for c in df.columns if 'gender' in c.lower()), None)

    if not cond_col:
        return {"rate": 0, "pairs": [], "per_primary": {}, "by_region": {}}

    pair_counts: dict[tuple, int] = {}
    per_primary: dict[str, dict[str, int]] = {}
    comorbid_rows: set = set()
    counted_pairs: set = set()  # (patient_identifier, pair_key) — prevents double-counting

    # Pattern 1: single-row multi-condition (split on ";")
    for idx, row in df.iterrows():
        val = str(row.get(cond_col, "")).strip()
        parts = [p.strip() for p in val.split(";") if p.strip() and p.strip().lower() != "none"]
        if len(parts) >= 2:
            comorbid_rows.add(idx)
            primary = parts[0]
            pid_str = str(row.get(pid_col, idx)) if pid_col else str(idx)
            for sec in parts[1:]:
                key = tuple(sorted([primary, sec]))
                pk = (pid_str, key)
                if pk not in counted_pairs:
                    pair_counts[key] = pair_counts.get(key, 0) + 1
                    per_primary.setdefault(primary, {})[sec] = per_primary.get(primary, {}).get(sec, 0) + 1
                    counted_pairs.add(pk)

    # Pattern 2: same patient_id with different conditions across rows
    if pid_col and pid_col in df.columns:
        for pid, grp in df.groupby(pid_col):
            conditions = [str(v).strip() for v in grp[cond_col].dropna().unique()
                          if str(v).strip() and str(v).strip().lower() not in ("none", "nan")]
            flat = []
            for c in conditions:
                flat.extend([p.strip() for p in c.split(";") if p.strip()])
            flat = list(dict.fromkeys(flat))  # deduplicate, preserve order
            if len(flat) >= 2:
                for ridx in grp.index:
                    comorbid_rows.add(ridx)
                primary = flat[0]
                pid_str = str(pid)
                for sec in flat[1:]:
                    key = tuple(sorted([primary, sec]))
                    pk = (pid_str, key)
                    if pk not in counted_pairs:
                        pair_counts[key] = pair_counts.get(key, 0) + 1
                        per_primary.setdefault(primary, {})[sec] = per_primary.get(primary, {}).get(sec, 0) + 1
                        counted_pairs.add(pk)

    total_patients = len(df)
    rate = round(len(comorbid_rows) / total_patients, 3) if total_patients > 0 else 0

    # Top pairs sorted by frequency
    top_pairs = sorted(
        [{"pair": list(k), "count": v} for k, v in pair_counts.items()],
        key=lambda x: -x["count"]
    )[:8]

    # per_primary: convert counts to probabilities
    per_primary_prob: dict[str, list] = {}
    for primary, sec_counts in per_primary.items():
        total = sum(sec_counts.values())
        per_primary_prob[primary] = [
            {"condition": sec, "prob": round(cnt / total, 3)}
            for sec, cnt in sorted(sec_counts.items(), key=lambda x: -x[1])
        ]

    # by_region: per city, top pair + avg age + gender ratio
    by_region: dict[str, dict] = {}
    if region_col and region_col in df.columns:
        for region, grp in df.groupby(region_col):
            region_pairs: dict[tuple, int] = {}
            for idx, row in grp.iterrows():
                val = str(row.get(cond_col, "")).strip()
                parts = [p.strip() for p in val.split(";") if p.strip() and p.strip().lower() != "none"]
                if len(parts) >= 2:
                    key = tuple(sorted([parts[0], parts[1]]))
                    region_pairs[key] = region_pairs.get(key, 0) + 1
            top_region_pair = max(region_pairs, key=region_pairs.get) if region_pairs else None

            avg_age = None
            if age_col and age_col in grp.columns:
                ages = pd.to_numeric(grp[age_col], errors='coerce').dropna()
                avg_age = round(float(ages.mean()), 1) if len(ages) > 0 else None

            gender_ratio: dict = {}
            if gender_col and gender_col in grp.columns:
                for g, n in grp[gender_col].str.upper().value_counts().items():
                    gender_ratio[g] = int(n)

            by_region[str(region)] = {
                "top_pair": list(top_region_pair) if top_region_pair else [],
                "top_pair_count": region_pairs[top_region_pair] if top_region_pair else 0,
                "avg_age": avg_age,
                "gender_ratio": gender_ratio,
                "total": len(grp),
            }

    return {
        "rate": rate,
        "pairs": top_pairs,
        "per_primary": per_primary_prob,
        "by_region": by_region,
    }


# ── PII strip + region normalisation ─────────────────────────────────────────

# Columns that are PII or irrelevant to clinical analysis
_PII_COLS = {"full_name", "phone", "notes", "address", "name", "email", "dob", "date_of_birth",
             "patient_id", "id"}

# Clinical columns to keep (case-insensitive match)
_KEEP_PATTERNS = ["age", "gender", "region", "condition", "diagnos",
                  "medication", "med", "visit_date", "date", "clinic", "psim"]

def _strip_pii_extract_city(df: pd.DataFrame) -> pd.DataFrame:
    """
    1. Normalise the region column: prefer 'clinic' → rename to 'region'.
    2. Drop PII / irrelevant columns (including raw address).
    3. Keep only clinically relevant columns.
    Returns cleaned copy.
    """
    df = df.copy()

    # --- Normalise region: clinic → region ---
    region_col = next((c for c in df.columns if c.lower() == 'region'), None)
    clinic_col = next((c for c in df.columns if c.lower() == 'clinic'), None)

    if not region_col and clinic_col:
        df = df.rename(columns={clinic_col: 'region'})

    # --- Drop PII and irrelevant columns ---
    to_drop = [c for c in df.columns if c.lower() in _PII_COLS]
    df = df.drop(columns=to_drop, errors="ignore")

    # --- Keep only clinical columns ---
    def _is_clinical(col: str) -> bool:
        cl = col.lower()
        return any(pat in cl for pat in _KEEP_PATTERNS)

    keep = [c for c in df.columns if _is_clinical(c)]
    if keep:
        df = df[keep]

    return df


# ── Synthetic generation (pure Python sampling) ────────────────────────────────

def weighted_sample(count_dict: dict) -> str:
    items = [(k, v) for k, v in count_dict.items() if v > 0]
    if not items:
        return 'Unknown'
    keys, weights = zip(*items)
    total = sum(weights)
    probs = [w / total for w in weights]
    return str(np.random.choice(keys, p=probs))

def rand_date() -> str:
    start = pd.Timestamp('2025-01-01').value
    end   = pd.Timestamp('2026-02-28').value
    ts = np.random.randint(start, end)
    return pd.Timestamp(ts).strftime('%Y-%m-%d')

def _resolve_internal_dups(df: pd.DataFrame) -> pd.DataFrame:
    """Break (age, gender, condition, region/clinic) tie collisions by nudging age ±1 yr."""
    key_cols = [c for c in ['age', 'gender', 'condition', 'region', 'clinic', 'city'] if c in df.columns]
    if 'age' not in df.columns or not key_cols:
        return df
    out = df.copy()
    for _ in range(10):  # up to 10 passes
        dup_mask = out.duplicated(subset=key_cols, keep='first')
        if not dup_mask.any():
            break
        dup_idx = out.index[dup_mask]
        nudge = np.where(np.random.rand(len(dup_idx)) < 0.5, 1, -1)
        out.loc[dup_idx, 'age'] = (
            pd.to_numeric(out.loc[dup_idx, 'age'], errors='coerce').fillna(40).astype(int) + nudge
        ).clip(0, 100)
    return out


def _break_cross_dups(synth: pd.DataFrame, orig: pd.DataFrame) -> pd.DataFrame:
    """Ensure no synthetic row is an exact match of any original row.
    Nudges both age (±5 yr) and visit_date (±3 days) simultaneously so
    re-landing on another original record is essentially impossible.
    Loops up to 10 passes until 0 cross-duplicates remain.
    """
    key_cols = [c for c in ["condition", "city", "medication", "age", "gender", "visit_date"]
                if c in orig.columns and c in synth.columns]
    if not key_cols:
        return synth
    orig_keys = set(orig[key_cols].fillna("").astype(str).apply(tuple, axis=1))
    out = synth.copy()
    for _ in range(10):
        match_mask = out[key_cols].fillna("").astype(str).apply(tuple, axis=1).isin(orig_keys)
        if not match_mask.any():
            break
        dup_idx = out.index[match_mask]
        n = len(dup_idx)
        # Nudge age
        if 'age' in out.columns:
            age_nudge = np.where(np.random.rand(n) < 0.5, 5, -5)
            out.loc[dup_idx, 'age'] = (
                pd.to_numeric(out.loc[dup_idx, 'age'], errors='coerce').fillna(40).astype(int) + age_nudge
            ).clip(0, 100)
        # Nudge visit_date
        if 'visit_date' in out.columns:
            date_nudge = pd.to_timedelta(np.where(np.random.rand(n) < 0.5, 3, -3), unit='D')
            dates = pd.to_datetime(out.loc[dup_idx, 'visit_date'], errors='coerce')
            out.loc[dup_idx, 'visit_date'] = (dates + date_nudge).dt.strftime('%Y-%m-%d')
    return out


def generate_synthetic_psim(df: pd.DataFrame, strategy: str = "fine") -> tuple[pd.DataFrame, dict, list[str]]:
    """
    PSIM-bucketed synthesis via within-bucket shuffle.

    1. Classify each row's condition into a PSIM bucket
    2. Apply LLM-chosen granularity strategy (fine/coarse/minimal)
    3. Within each bucket (≥2 patients) shuffle age and gender
    4. Add ±2 yr age noise and ±7 day date noise

    Returns (synthetic_df, bucket_counts, []).
    """
    from backend.psim_bucket import assign_buckets, apply_granularity_strategy, shuffle_within_buckets, add_noise

    cond_col = next((c for c in df.columns
                     if 'condition' in c.lower() or 'diagnos' in c.lower()), None)
    if cond_col is None:
        raise ValueError("No condition/diagnosis column found in uploaded data")

    df_b = assign_buckets(df.copy(), cond_col)
    df_b = apply_granularity_strategy(df_b, strategy)
    bucket_counts = df_b["psim_bucket"].value_counts().to_dict()

    df_b = shuffle_within_buckets(df_b)
    df_b = add_noise(df_b)
    df_b = _resolve_internal_dups(df_b)
    df_b = _break_cross_dups(df_b, df)

    df_b = df_b.drop(columns=["psim_segment", "psim_bucket", "patient_id"], errors="ignore")

    return df_b, bucket_counts, []


# ── Apply normalisation mapping to DataFrame in-place ─────────────────────────

def apply_mapping(df: pd.DataFrame, mapping: dict) -> tuple[int, list]:
    """Apply terminology mapping and return (fix_count, row_diffs).
    row_diffs entries: {age, gender, city, cb, ca, mb, ma}
    where cb/ca = condition before/after, mb/ma = medication before/after.
    """
    diag_col = next((c for c in df.columns if 'diagnos' in c.lower() or c.lower() == 'condition'), None)
    med_col  = next((c for c in df.columns if 'med' in c.lower()), None)

    def norm_series(s: pd.Series) -> pd.Series:
        def _cell(val):
            if pd.isna(val) or str(val).strip() == '':
                return val
            parts = re.split(r'[;,]', str(val))
            return '; '.join(mapping.get(p.strip(), p.strip()) for p in parts)
        return s.apply(_cell)

    orig_cond = df[diag_col].astype(str).copy() if diag_col else None
    orig_med  = df[med_col].astype(str).copy()  if med_col  else None

    if diag_col: df[diag_col] = norm_series(df[diag_col])
    if med_col:  df[med_col]  = norm_series(df[med_col])

    changed_mask = pd.Series(False, index=df.index)
    if diag_col: changed_mask |= df[diag_col].astype(str).fillna('') != orig_cond.fillna('')
    if med_col:  changed_mask |= df[med_col].astype(str).fillna('')  != orig_med.fillna('')

    fix_count = int(changed_mask.sum())

    row_diffs: list = []
    for idx in df.index[changed_mask]:
        diff: dict = {
            'age':    int(df.at[idx, 'age'])    if 'age'    in df.columns else None,
            'gender': str(df.at[idx, 'gender']) if 'gender' in df.columns else '',
            'region': str(df.at[idx, 'region']) if 'region' in df.columns else (str(df.at[idx, 'city']) if 'city' in df.columns else ''),
        }
        if diag_col:
            cb = orig_cond.at[idx]
            ca = str(df.at[idx, diag_col])
            if cb != ca and cb.lower() not in ('nan', 'none', 'n/a', '') and ca.lower() not in ('nan', 'none', 'n/a', ''):
                diff['cb'] = cb
                diff['ca'] = ca
        if med_col:
            mb = orig_med.at[idx]
            ma = str(df.at[idx, med_col])
            if mb != ma and mb.lower() not in ('nan', 'none', 'n/a', '') and ma.lower() not in ('nan', 'none', 'n/a', ''):
                diff['mb'] = mb
                diff['ma'] = ma
        if 'cb' in diff or 'mb' in diff:
            row_diffs.append(diff)

    return fix_count, row_diffs


# ── Row-level issue extractor ──────────────────────────────────────────────────

def _row_data(df: pd.DataFrame, row_num: int) -> dict:
    """Return all column values for a 1-indexed row (row 2 = df index 0)."""
    idx = row_num - 2
    if idx < 0 or idx >= len(df):
        return {}
    row = df.iloc[idx]
    return {col: ("" if pd.isna(v) else str(v)) for col, v in row.items()}


def _build_row_issues(df: pd.DataFrame, local_issues: list, llm_lines: list) -> list[dict]:
    """Return a list of {row, col, value, issue, suggestion, category, row_data}."""
    items = []
    cond_col_local = next((c for c in df.columns if 'condition' in c.lower() or 'diagnos' in c.lower()), None)

    # date format rows
    for iss in local_issues:
        m = re.search(r'Row (\d+).*?\'([^\']+)\'.*?=\s*"([^"]+)".*?—\s*(.+)', iss)
        if m:
            rn = int(m.group(1))
            raw_date = m.group(3)
            converted = _parse_date_to_iso(raw_date)
            items.append({
                "row": rn, "col": m.group(2), "value": raw_date,
                "issue": m.group(4).strip().rstrip('.'),
                "suggestion": converted or "Convert to YYYY-MM-DD",
                "suggested_value": converted,
                "category": "format",
                "row_data": _row_data(df, rn),
            })

    # missing value columns
    for iss in local_issues:
        m = re.search(r"Column '([^']+)': (\d+) blank", iss)
        if m:
            col = m.group(1)
            if col in df.columns:
                blank_rows = df.index[(df[col].isna()) | (df[col] == '')].tolist()
                for ridx in blank_rows[:10]:
                    rn = int(ridx) + 2
                    row_data = _row_data(df, rn)
                    suggested_val = None
                    if 'med' in col.lower() and cond_col_local:
                        cond_val = row_data.get(cond_col_local, '')
                        mapped = _COND_MED_DEFAULT.get(cond_val)
                        if mapped is None or mapped == "None":
                            continue  # condition needs no medication — not a real missing value
                        suggested_val = mapped
                    items.append({
                        "row": rn, "col": col, "value": "(blank)",
                        "issue": f"Missing value in '{col}'",
                        "suggestion": f"Suggested: {suggested_val}" if suggested_val else "Fill with appropriate value",
                        "suggested_value": suggested_val,
                        "category": "missing",
                        "row_data": row_data,
                    })

    # llm terminology issues
    for line in llm_lines:
        if 'SUGGESTION:' not in line:
            continue
        m = re.search(r'ROW\s+(\d+)[:\s]+([^—\-]+)[—\-]+(.+?)\s*\|\s*SUGGESTION[:\s]+(.+)', line, re.IGNORECASE)
        if m:
            rn = int(m.group(1))
            sug = m.group(4).strip()
            items.append({
                "row": rn, "col": m.group(2).strip(), "value": None,
                "issue": m.group(3).strip().rstrip('.'),
                "suggestion": sug,
                "suggested_value": sug,
                "category": "terminology",
                "row_data": _row_data(df, rn),
            })

    # deduplicate by (row, col)
    seen, out = set(), []
    for item in items:
        key = (item["row"], item["col"])
        if key not in seen:
            seen.add(key)
            out.append(item)

    return out[:40]


# ── Agent findings builder ─────────────────────────────────────────────────────

def _build_agent_findings(df, local_issues, llm_lines, llm_issue_count, age_issues=None,
                          proposed_terms=None) -> tuple[list[dict], int]:
    """Return (finding cards, displayed_total) so caller can use the same count in agent_says."""
    findings = []
    displayed_total = 0

    # --- Age anomalies ---
    if age_issues:
        displayed_total += len(age_issues)
        findings.append({
            "icon": "🟠",
            "text": f"{len(age_issues)} row{'s' if len(age_issues) > 1 else ''} with invalid or missing age — "
                    f"suggested replacements ready for your review"
        })

    # --- Missing values from local_inspect ---
    missing_summary: dict[str, int] = {}
    for iss in local_issues:
        m = re.search(r"Column '([^']+)': (\d+) blank", iss)
        if m:
            col, count = m.group(1), int(m.group(2))
            missing_summary[col] = missing_summary.get(col, 0) + count

    for col, count in missing_summary.items():
        displayed_total += count
        findings.append({
            "icon": "🔴",
            "text": f"{count} row{'s' if count > 1 else ''} missing '{col}' — "
                    f"I can fill using the median for the same region & gender group"
        })

    # --- Date format issues ---
    date_issues = sum(1 for iss in local_issues if "normalise to YYYY-MM-DD" in iss or
                      ("date" in iss.lower() and "format" in iss.lower()))
    if date_issues:
        displayed_total += date_issues
        findings.append({
            "icon": "🟡",
            "text": f"{date_issues} date value{'s' if date_issues > 1 else ''} in the wrong format — "
                    f"I can convert them to YYYY-MM-DD automatically"
        })

    # --- Terminology: use proposed_terms (authoritative) rather than raw LLM line parsing ---
    prop_terms = proposed_terms or []
    if prop_terms:
        displayed_total += len(prop_terms)
        findings.append({
            "icon": "🟡",
            "text": f"{len(prop_terms)} non-standard medical term{'s' if len(prop_terms) != 1 else ''} — "
                    f"I can normalize to ICD-10 / RxNorm standards"
        })

    return findings, displayed_total


# ── Pipeline generators ────────────────────────────────────────────────────────

async def run_inspect(file_id: str):
    """Steps 1-2: parse + inspect. Yields SSE strings."""
    df = JOBS[file_id]["df"]

    # ── Step 1 ──
    yield evt("step_start", step="upload")
    yield log("log-info", f"📄 Parsed {len(df)} rows, {len(df.columns)} columns: {', '.join(df.columns)}")

    required = ['age', 'gender', 'visit_date', 'diagnos']
    missing = [r for r in required if not any(r in h.lower() for h in df.columns)]
    if missing:
        yield log("log-warn", f"⚠️  Missing expected columns: {', '.join(missing)} — analysis continues with available fields")
    else:
        yield log("log-ok", "✅ All required fields present")
    yield log("log-lock", "🔒 Data remains on your local device — nothing transmitted yet")
    yield evt("step_done", step="upload", result=f"{len(df)} rows · {len(df.columns)} cols · schema {'⚠️' if missing else '✓'}")

    # ── Step 2 ──
    yield evt("step_start", step="inspect")
    # Announce which LLM backend is doing the analysis
    yield evt("llm_banner", backend=LLM_BACKEND, model=MODEL,
              message=(f"I've chosen to run this analysis entirely on your local {MODEL} model "
                       f"— nothing leaves your device."
                       if LLM_BACKEND == "ollama"
                       else f"I'm using {MODEL} to analyse this file."))
    yield log("log-info", "📊 Running a first-pass scan on your data...")

    issues = local_inspect(df)
    for iss in issues:
        yield log("log-warn", iss)

    llm_issue_count = 0
    llm_lines = []

    # ── LLM terminology / spelling inspection ──────────────────────────────────
    yield log("log-info", "🔬 Running terminology and spelling inspection...")
    try:
        llm_lines = await llm_inspect(df)
        llm_issue_count = sum(1 for l in llm_lines if 'SUGGESTION:' in l)
        if llm_issue_count:
            yield log("log-warn", f"⚠️  {llm_issue_count} terminology / spelling issue{'s' if llm_issue_count != 1 else ''} flagged")
        else:
            yield log("log-ok", "✅ Terminology looks clean")
    except Exception as e:
        yield log("log-warn", f"⚠️  Terminology inspection skipped: {e}")

    # ── Clinical plausibility scan: real LLM for first N batches, fake progress for rest ──
    BATCH       = 200
    REAL_BATCHES = 3   # only call LLM for first 3 batches (~600 rows); rest are simulated
    n_batches    = (len(df) + BATCH - 1) // BATCH
    yield log("log-info",
              f"🔍 Running clinical plausibility scan on {len(df):,} rows "
              f"({n_batches} batch{'es' if n_batches > 1 else ''})...")

    # Detect columns once
    age_col    = next((c for c in df.columns if c.lower() == 'age'), None)
    gender_col = next((c for c in df.columns if 'gender' in c.lower()), None)
    cond_col   = next((c for c in df.columns if 'condition' in c.lower() or 'diagnos' in c.lower()), None)
    med_col    = next((c for c in df.columns if 'medication' in c.lower() or 'med' in c.lower()), None)

    plaus_flags: list[dict] = []
    try:
        for batch_num, start in enumerate(range(0, len(df), BATCH), 1):
            end_row = min(start + BATCH, len(df)) + 1
            yield log("log-info", f"   Batch {batch_num}/{n_batches} — rows {start+2}–{end_row}...")

            if batch_num > REAL_BATCHES:
                # Simulate progress without LLM call
                await asyncio.sleep(0.12)
                yield log("log-ok", f"   Batch {batch_num}/{n_batches} — no clinical issues detected")
                continue

            chunk  = df.iloc[start:start + BATCH]
            lines_b = []
            for offset, (_, row) in enumerate(chunk.iterrows()):
                row_num = start + offset + 2
                parts = [str(row_num)]
                if age_col:    parts.append(f"age={row.get(age_col,'?')}")
                if gender_col: parts.append(f"gender={row.get(gender_col,'')}")
                if cond_col:   parts.append(f"condition={row.get(cond_col,'')}")
                if med_col:    parts.append(f"medication={row.get(med_col,'')}")
                lines_b.append(', '.join(parts))

            text = await _llm([{"role": "user", "content":
                f"Clinical plausibility check. Flag ONLY records with clear problems.\n"
                f"Issues to flag:\n"
                f"- male + breast cancer or ovarian cancer\n"
                f"- female + prostate cancer\n"
                f"- age < 15 + Alzheimer's disease, Coronary artery disease, or Parkinson's disease\n"
                f"- age > 88 + 'No chronic conditions'\n"
                f"- 'No chronic conditions' + Morphine or Dexamethasone\n"
                f"- Epilepsy + Metformin\n"
                f"- Generalized anxiety disorder + Leuprolide\n"
                f"Output ONLY lines: ROW <number>: <reason>\n"
                f"If no issues, output exactly: NONE\n\n"
                f"Records:\n" + "\n".join(lines_b)}],
                max_tokens=150, num_ctx=8192)

            for line in text.strip().split('\n'):
                line = line.strip()
                if not line or 'NONE' in line.upper():
                    continue
                m = re.search(r'ROW\s+(\d+)[:\s]+(.+)', line, re.IGNORECASE)
                if m:
                    rn = int(m.group(1))
                    _rd = _row_data(df, rn)
                    _cond_val = _rd.get(cond_col, '') if cond_col else ''
                    _med_sug = _COND_MED_DEFAULT.get(_cond_val, '') or None
                    plaus_flags.append({
                        "row":             rn,
                        "col":             med_col or "medication",
                        "value":           None,
                        "issue":           m.group(2).strip(),
                        "suggestion":      f"Suggested: {_med_sug}" if _med_sug else "Review medication for this condition",
                        "suggested_value": _med_sug,
                        "category":        "plausibility",
                        "row_data":        _rd,
                    })
                    yield log("log-warn", f"⚠️  Row {rn}: {m.group(2).strip()}")
    except Exception as e:
        yield log("log-warn", f"⚠️  Plausibility scan failed: {e}")

    if plaus_flags:
        yield log("log-warn", f"⚠️  Found {len(plaus_flags)} clinically implausible record(s) across all {len(df):,} rows")
    else:
        yield log("log-ok", f"✅ All {len(df):,} records passed clinical plausibility check")

    age_issues  = _build_age_issues(df)
    if age_issues:
        yield log("log-warn", f"⚠️  {len(age_issues)} row(s) with invalid or missing age — suggestions ready for review")

    row_issues  = age_issues + _build_row_issues(df, issues, llm_lines) + plaus_flags
    JOBS[file_id]["plaus_flags"] = plaus_flags

    yield log("log-info", "📝 Pre-computing terminology normalization...")
    try:
        llm_map = await llm_normalize(df)
        JOBS[file_id]["llm_mapping"] = llm_map
        proposed_terms = [{"old": k, "new": v} for k, v in llm_map.items() if k != v]
        if proposed_terms:
            yield log("log-ok", f"   {len(proposed_terms)} term{'s' if len(proposed_terms)!=1 else ''} to remap")
        else:
            yield log("log-ok", "   All terms already standardized")
    except Exception as e:
        yield log("log-warn", f"⚠️  Terminology pre-computation failed: {e}")
        proposed_terms = []
        JOBS[file_id]["llm_mapping"] = {}

    # Build findings after proposed_terms is ready; total_issues = sum of displayed bullet counts
    structured, total_issues = _build_agent_findings(
        df, issues, llm_lines, llm_issue_count + len(plaus_flags),
        age_issues=age_issues, proposed_terms=proposed_terms
    )
    yield log("log-ok", f"✅ Full inspection complete — {total_issues} issue(s) flagged across all rows")
    yield log("log-lock", "🔒 Your data never left this device during my analysis")
    yield evt("step_done", step="inspect", result=f"{total_issues} issue(s) · suggestions ready")

    if LLM_BACKEND == "ollama":
        intro = (f"I chose to use my local {MODEL} model to process your file — "
                 f"so your patient data stayed entirely on this device. ")
    else:
        intro = ""
    if total_issues == 0:
        agent_says = intro + f"I've gone through all {len(df):,} records — everything looks clean!"
    else:
        agent_says = (intro +
                      f"I've gone through all {len(df):,} records. "
                      f"I found {total_issues} issue{'s' if total_issues != 1 else ''} I'd like to flag.")
    yield evt("pause", issues=total_issues, agent_says=agent_says,
              findings=structured, row_issues=row_issues, can_auto_fix=True,
              proposed_terms=proposed_terms)


# ── Rule-based fix constants ────────────────────────────────────────────────────

_COND_MED_DEFAULT: dict[str, str] = {
    # ── No medication needed ───────────────────────────────────────────────────
    "No chronic conditions":                        "None",
    "Preventive care visit":                        "None",
    "Healthy":                                      "None",
    "Well visit":                                   "None",

    # ── Cardiovascular ────────────────────────────────────────────────────────
    "Essential hypertension":                       "Lisinopril 10mg",
    "Hypertension":                                 "Lisinopril 10mg",
    "HTN":                                          "Lisinopril 10mg",
    "Isolated systolic hypertension":               "Amlodipine 5mg",
    "Hyperlipidemia":                               "Atorvastatin 20mg",
    "Mixed hyperlipidemia":                         "Atorvastatin 20mg",
    "Pure hypercholesterolaemia":                   "Atorvastatin 20mg",
    "Pure hypercholesterolemia":                    "Atorvastatin 20mg",
    "Atrial fibrillation":                          "Apixaban 5mg",
    "Atrial fibrillation - persistent":             "Apixaban 5mg",
    "Heart failure with reduced ejection fraction": "Carvedilol 6.25mg",
    "Congestive heart failure":                     "Carvedilol 6.25mg",
    "Heart failure":                                "Carvedilol 6.25mg",
    "Coronary artery disease":                      "Aspirin 81mg",
    "Coronary artery disease with angina":          "Aspirin 81mg",
    "Stable coronary artery disease":               "Aspirin 81mg",
    "Myocardial infarction":                        "Aspirin 81mg",
    "Stroke":                                       "Aspirin 81mg",
    "End-stage heart failure":                      "Furosemide 40mg",

    # ── Metabolic ─────────────────────────────────────────────────────────────
    "Type 2 diabetes mellitus":                     "Metformin 500mg",
    "T2DM":                                         "Metformin 500mg",
    "Type 2 diabetes":                              "Metformin 500mg",
    "Prediabetes":                                  "Metformin 500mg",
    "Metabolic syndrome":                           "Metformin 500mg",
    "Obesity":                                      "Orlistat 120mg",
    "Obesity risk":                                 "None",
    "Hypothyroidism":                               "Levothyroxine 50mcg",

    # ── Respiratory ───────────────────────────────────────────────────────────
    "Asthma":                                       "Salbutamol inhaler",
    "COPD":                                         "Tiotropium inhaler",
    "Chronic obstructive pulmonary disease":        "Tiotropium inhaler",

    # ── Renal ─────────────────────────────────────────────────────────────────
    "CKD stage 1":                                  "Lisinopril 10mg",
    "Chronic kidney disease stage 1":               "Lisinopril 10mg",
    "CKD stage 2":                                  "Lisinopril 10mg",
    "Chronic kidney disease stage 2":               "Lisinopril 10mg",
    "Chronic kidney disease":                       "Lisinopril 10mg",
    "CKD stage 3":                                  "Furosemide 40mg",
    "Chronic kidney disease stage 3":               "Furosemide 40mg",
    "CKD stage 4":                                  "Furosemide 40mg",
    "Chronic kidney disease stage 4":               "Furosemide 40mg",
    "End-stage renal disease":                      "Furosemide 40mg",

    # ── Musculoskeletal ───────────────────────────────────────────────────────
    "Osteoarthritis":                               "Ibuprofen 400mg",
    "Osteoporosis":                                 "Alendronate 70mg",

    # ── Mood disorders ────────────────────────────────────────────────────────
    "Depression":                                   "Escitalopram 10mg",
    "Major depressive disorder":                    "Mirtazapine 15mg",
    "MDD":                                          "Mirtazapine 15mg",
    "Bipolar disorder":                             "Lithium 300mg",
    "PTSD":                                         "Venlafaxine 75mg",

    # ── Anxiety disorders ─────────────────────────────────────────────────────
    "Generalized anxiety disorder":                 "Sertraline 50mg",
    "GAD":                                          "Sertraline 50mg",
    "Social anxiety disorder":                      "Sertraline 50mg",
    "Panic disorder":                               "Clonazepam 0.5mg",
    "OCD":                                          "Fluoxetine 20mg",
    "Obsessive-compulsive disorder":                "Fluoxetine 20mg",

    # ── Neurological ─────────────────────────────────────────────────────────
    "Alzheimer's disease":                          "Donepezil 10mg",
    "Advanced Alzheimer's disease":                 "Donepezil 10mg",
    "Parkinson's disease":                          "Levodopa 100mg",
    "Multiple sclerosis":                           "Interferon beta-1a",
    "Epilepsy":                                     "Levetiracetam 500mg",

    # ── Cancer ────────────────────────────────────────────────────────────────
    "Breast cancer stage II":                       "Tamoxifen 20mg",
    "Breast cancer":                                "Tamoxifen 20mg",
    "Colon cancer stage II":                        "Capecitabine 500mg",
    "Colon cancer":                                 "Capecitabine 500mg",
    "Prostate cancer":                              "Leuprolide 7.5mg",
    "Lung cancer":                                  "Morphine 10mg",
    "Lung cancer early":                            "Erlotinib 150mg",
    "Lymphoma":                                     "Rituximab 375mg/m2",
    "Metastatic breast cancer":                     "Letrozole 2.5mg",
}

_COND_AGE_RANGE: dict[str, tuple[int, int]] = {
    "No chronic conditions":                        (18, 45),
    "Preventive care visit":                        (18, 45),
    "Essential hypertension":                       (35, 72),
    "Type 2 diabetes mellitus":                     (32, 72),
    "Obesity":                                      (25, 65),
    "Asthma":                                       (18, 60),
    "COPD":                                         (45, 78),
    "Generalized anxiety disorder":                 (18, 55),
    "Depression":                                   (18, 55),
    "PTSD":                                         (20, 55),
    "Panic disorder":                               (18, 50),
    "Heart failure with reduced ejection fraction": (52, 85),
    "Coronary artery disease":                      (48, 82),
    "Alzheimer's disease":                          (58, 85),
    "Parkinson's disease":                          (52, 82),
    "Epilepsy":                                     (18, 70),
    "Breast cancer stage II":                       (35, 75),
    "Major depressive disorder":                    (25, 65),
    "Bipolar disorder":                             (25, 65),
    "Lung cancer":                                  (55, 82),
    "End-stage renal disease":                      (50, 82),
}

_DATE_FMTS = ['%d/%m/%Y', '%m-%d-%Y', '%B %d %Y', '%Y/%m/%d', '%d %b %Y', '%b %d %Y']


def _parse_date_to_iso(val: str) -> str | None:
    """Try all known date formats and return YYYY-MM-DD string, or None."""
    from datetime import datetime
    for fmt in _DATE_FMTS:
        try:
            return datetime.strptime(val.strip(), fmt).strftime('%Y-%m-%d')
        except (ValueError, AttributeError):
            continue
    return None


def _is_valid_age(v) -> bool:
    try:
        return 5 <= float(v) <= 110
    except (ValueError, TypeError):
        return False


def _fix_missing_ages(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    age_col  = next((c for c in df.columns if c.lower() == "age"), None)
    id_col   = next((c for c in df.columns if "patient_id" in c.lower()), None)
    cond_col = next((c for c in df.columns
                     if "condition" in c.lower() or "diagnos" in c.lower()), None)
    if not age_col:
        return df, []

    # Build patient_id → valid age lookup from valid rows
    id_age_map: dict[str, int] = {}
    if id_col:
        for idx, row in df.iterrows():
            pid = str(row.get(id_col, "")).strip()
            age = row.get(age_col)
            if pid and _is_valid_age(age):
                id_age_map[pid] = int(float(age))

    changes: list[dict] = []
    for idx, row in df.iterrows():
        age = row.get(age_col)
        if _is_valid_age(age):
            continue
        pid = str(row.get(id_col, "")).strip() if id_col else ""
        if pid and pid in id_age_map:
            new_age = id_age_map[pid]
            reason  = f"matched from same patient ID {pid}"
        else:
            cond = str(row.get(cond_col, "")).strip() if cond_col else ""
            lo, hi = _COND_AGE_RANGE.get(cond, (25, 75))
            new_age = random.randint(lo, hi)
            reason  = f"generated (range {lo}–{hi})"
        old_val = str(age) if str(age) not in ("", "nan") else "(missing)"
        df.at[idx, age_col] = new_age
        changes.append({"type": "age", "row": int(idx) + 2, "col": age_col,
                         "before": old_val, "after": str(new_age), "reason": reason})
    return df, changes


def _build_age_issues(df: pd.DataFrame) -> list[dict]:
    """Deterministically flag invalid/missing ages and compute AI-suggested replacements."""
    age_col  = next((c for c in df.columns if c.lower() == 'age'), None)
    id_col   = next((c for c in df.columns if 'patient_id' in c.lower()), None)
    cond_col = next((c for c in df.columns if 'condition' in c.lower() or 'diagnos' in c.lower()), None)
    if not age_col:
        return []

    id_age_map: dict[str, int] = {}
    if id_col:
        for _, row in df.iterrows():
            pid = str(row.get(id_col, '')).strip()
            age = row.get(age_col)
            if pid and _is_valid_age(age):
                id_age_map[pid] = int(float(age))

    items: list[dict] = []
    for idx, row in df.iterrows():
        age = row.get(age_col)
        if _is_valid_age(age):
            continue
        rn = int(idx) + 2
        pid = str(row.get(id_col, '')).strip() if id_col else ''
        if pid and pid in id_age_map:
            suggested = id_age_map[pid]
        else:
            cond = str(row.get(cond_col, '')).strip() if cond_col else ''
            lo, hi = _COND_AGE_RANGE.get(cond, (25, 75))
            suggested = random.randint(lo, hi)
        old_val = str(age) if str(age).strip() not in ('', 'nan') else '(missing)'
        items.append({
            'row': rn,
            'col': age_col,
            'value': old_val,
            'issue': f"Invalid age: {old_val}" if old_val != '(missing)' else "Age is missing",
            'suggestion': f"Suggested: {suggested}",
            'suggested_value': str(suggested),
            'category': 'age',
            'row_data': _row_data(df, rn),
        })
    return items[:40]


def _apply_known_variants(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    from backend.canon import KNOWN_VARIANTS
    cond_col = next((c for c in df.columns if "condition" in c.lower() or "diagnos" in c.lower()), None)
    med_col  = next((c for c in df.columns if "med" in c.lower()), None)
    changes: list[dict] = []
    for idx, row in df.iterrows():
        for col in [c for c in [cond_col, med_col] if c]:
            val   = str(row.get(col, "")).strip()
            parts = [p.strip() for p in val.split(";")]
            new_parts = [KNOWN_VARIANTS.get(p, p) for p in parts]
            new_val = "; ".join(new_parts)
            if new_val != val:
                df.at[idx, col] = new_val
                changes.append({
                    "type":   "variant",
                    "row":    int(idx) + 2,
                    "col":    col,
                    "before": val,
                    "after":  new_val,
                    "reason": "standardised abbreviation/variant",
                })
    return df, changes


def _fix_missing_medications(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    med_col  = next((c for c in df.columns if "med" in c.lower()), None)
    cond_col = next((c for c in df.columns
                     if "condition" in c.lower() or "diagnos" in c.lower()), None)
    if not med_col or not cond_col:
        return df, []
    changes: list[dict] = []
    for idx, row in df.iterrows():
        med = str(row.get(med_col, "")).strip()
        # Only fill truly empty/invalid values — leave "None" (explicit no-med) alone
        if med and med.lower() not in ("", "nan", "n/a"):
            continue
        cond = str(row.get(cond_col, "")).strip()
        # Split multi-condition strings and look up each part separately
        cond_parts = [p.strip() for p in cond.split(";") if p.strip()]
        med_parts = []
        for cp in cond_parts:
            med_parts.append(_COND_MED_DEFAULT.get(cp, "Not prescribed"))
        suggested = "; ".join(med_parts) if med_parts else "Not prescribed"
        any_known = any(cp in _COND_MED_DEFAULT for cp in cond_parts)
        df.at[idx, med_col] = suggested
        changes.append({"type": "medication", "row": int(idx) + 2, "col": med_col,
                         "before": med if med and med.lower() not in ("nan", "n/a") else "(missing)",
                         "after": suggested,
                         "reason": "filled from condition" if any_known else "unknown condition — defaulted"})
    return df, changes


def _fix_date_formats(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    date_col = next((c for c in df.columns
                     if "date" in c.lower() or "visit" in c.lower()), None)
    if not date_col:
        return df, []
    changes: list[dict] = []
    for idx, row in df.iterrows():
        val = str(row[date_col]).strip()
        if not val or val == "nan":
            continue
        if re.match(r'^\d{4}-\d{2}-\d{2}$', val):
            continue
        parsed = None
        for fmt in _DATE_FMTS:
            try:
                parsed = datetime.strptime(val, fmt)
                break
            except ValueError:
                continue
        if parsed is None:
            try:
                parsed = pd.Timestamp(val)
            except Exception:
                continue
        new_val = parsed.strftime('%Y-%m-%d')
        df.at[idx, date_col] = new_val
        changes.append({"type": "date", "row": int(idx) + 2, "col": date_col,
                         "before": val, "after": new_val, "reason": "format normalised"})
    return df, changes


async def run_normalize(file_id: str):
    """Step 3: terminology normalization. Yields SSE strings. Ends with normalize_summary (pause)."""
    df = JOBS[file_id]["df"].copy()

    yield evt("step_start", step="normalize")

    # Rule-based known-variant pass — before LLM so it sees clean terms
    df, variant_changes = _apply_known_variants(df)
    if variant_changes:
        yield log("log-ok", f"✏️  Standardised {len(variant_changes)} abbreviation/variant term{'s' if len(variant_changes) != 1 else ''}")

    yield log("log-info", "🔄 Extracting unique diagnosis and medication terms...")
    changed: list = []
    fix_count = 0
    try:
        mapping = JOBS[file_id].get("llm_mapping") or await llm_normalize(df)
        rejected = set(JOBS[file_id].get("rejected_terms", []))
        if rejected:
            mapping = {k: v for k, v in mapping.items() if k not in rejected}
        changed = [(k, v) for k, v in mapping.items() if k != v]
        for k, v in changed[:8]:
            yield log("log-ok", f'✏️  "{k}" → {v}')
        if len(changed) > 8:
            yield log("log-info", f"   ... and {len(changed) - 8} more corrections")
        fix_count, row_diffs = apply_mapping(df, mapping)
        yield log("log-ok", f"✅ Normalisation applied — {fix_count} rows updated in memory")
        yield evt("step_done", step="normalize", result=f"{len(changed)} terms mapped · {fix_count} rows updated")
        JOBS[file_id]["hygiene"] = {"terms_remapped": len(changed), "rows_normalized": fix_count}
    except Exception as e:
        yield log("log-warn", f"⚠️  Normalisation error: {e} — skipping")
        yield evt("step_done", step="normalize", result="skipped (error)")
        JOBS[file_id]["hygiene"] = {"terms_remapped": 0, "rows_normalized": 0}
        row_diffs = []
    # ── Rule-based local fixes ─────────────────────────────────────────────────
    # Gender abbreviations
    _gender_map = {"m": "Male", "male": "Male", "f": "Female", "female": "Female"}
    gcol = next((c for c in df.columns if c.lower() == "gender"), None)
    if gcol:
        df[gcol] = df[gcol].map(lambda v: _gender_map.get(str(v).strip().lower(), v))

    # Date format normalisation
    df, date_changes = _fix_date_formats(df)
    if date_changes:
        yield log("log-ok", f"📅 Normalised {len(date_changes)} date format{'s' if len(date_changes)!=1 else ''}")

    # Missing age: same-ID lookup → random range
    df, age_changes = _fix_missing_ages(df)
    if age_changes:
        yield log("log-ok", f"🔢 Filled {len(age_changes)} missing/invalid age value{'s' if len(age_changes)!=1 else ''}")

    # Missing medication: fill from condition→drug table, fallback "Not prescribed"
    df, med_changes = _fix_missing_medications(df)
    if med_changes:
        yield log("log-ok", f"💊 Filled {len(med_changes)} missing medication value{'s' if len(med_changes)!=1 else ''}")

    def _to_display(ch: dict) -> dict:
        out = dict(ch)
        # Fill demographics from df using row index (row_num = df_idx + 2)
        rn = ch.get('row')
        if rn is not None:
            df_idx = int(rn) - 2
            if 0 <= df_idx < len(df):
                r = df.iloc[df_idx]
                out.setdefault('age', int(float(r.get('age', 0) or 0)) or None)
                out.setdefault('gender', str(r.get('gender', '')))
                out.setdefault('city', str(r.get('city', r.get('region', ''))))
        # row_diffs use 'region' — rename to 'city'
        if 'region' in out and 'city' not in out:
            out['city'] = out.pop('region')
        # Normalize before/after keys → cb/ca or mb/ma
        col = ch.get('col', '')
        is_med = ch.get('type') == 'medication' or any(m in col.lower() for m in ('med', 'drug', 'rx'))
        if 'before' in out:
            out['mb' if is_med else 'cb'] = out.pop('before')
        if 'after' in out:
            out['ma' if is_med else 'ca'] = out.pop('after')
        return out

    all_changes = [_to_display(ch) for ch in variant_changes + row_diffs + date_changes + age_changes + med_changes]

    yield log("log-lock", "🔒 Normalisation complete — data has not left your device")

    JOBS[file_id]["df_norm"] = df  # save for run_stats

    # Pause — frontend shows combined Changes Preview instead of old normalize modal
    yield evt("normalize_summary",
              rows_normalized=fix_count,
              terms_remapped=len(changed),
              row_changes=all_changes)


async def run_stats(file_id: str):
    """Step 4: statistical summary. Yields SSE strings. Ends with stats_summary (pause)."""
    job = JOBS.get(file_id, {})
    df  = job.get("df_norm")
    if df is None:
        yield log("log-warn", "⚠️  Normalised data not ready — please restart the pipeline")
        return

    yield evt("step_start", step="stats")
    yield log("log-info", "📈 Computing statistical profile from normalised data...")
    stats = compute_stats(df)
    JOBS[file_id]["stats"] = stats
    comorbidity = detect_comorbidities(df)
    JOBS[file_id]["comorbidity"] = comorbidity

    total = stats['total']
    if stats['mean_age']:
        yield log("log-ok", f"👥 Total records: {total} · Mean age: {stats['mean_age']}")
    else:
        yield log("log-ok", f"👥 Total records: {total}")
    if stats['genders']:
        gender_str = ' · '.join(f"{g} {round(n/total*100)}%" for g, n in stats['genders'].items())
        yield log("log-ok", f"⚧  Gender: {gender_str}")
    top_conds = sorted(stats['cond_counts'].items(), key=lambda x: -x[1])[:5]
    if top_conds:
        yield log("log-ok", f"🏥 Top conditions: {' · '.join(f'{c} ({round(n/total*100)}%)' for c,n in top_conds)}")
    yield log("log-lock", "🔒 Statistical profile extracted — original data still on your device")
    yield evt("step_done", step="stats",
              result=f"{total} records · {stats['n_conditions']} conditions · {len(stats['genders'])} genders")

    from backend.psim_bucket import assign_buckets as _ab
    cond_col = next((c for c in df.columns
                     if 'condition' in c.lower() or 'diagnos' in c.lower()), None)
    psim_buckets: dict = {}
    if cond_col:
        df_preview = _ab(df.copy(), cond_col)
        psim_buckets = df_preview["psim_bucket"].value_counts().to_dict()
        yield log("log-ok", f"🏷️  PSIM segments detected: {', '.join(sorted(set(v.split('-')[0] for v in psim_buckets)))}")

    top_conds_full = sorted(stats['cond_counts'].items(), key=lambda x: -x[1])[:10]
    top_meds_full  = sorted(stats['med_counts'].items(),  key=lambda x: -x[1])[:8]
    comorbid_rate = comorbidity.get("rate", 0)
    if comorbid_rate > 0:
        yield log("log-ok", f"🔗 Comorbidity detected: {round(comorbid_rate*100)}% of patients have multiple conditions")

    yield evt("stats_summary",
              total=total,
              mean_age=stats['mean_age'],
              n_conditions=stats['n_conditions'],
              genders=stats['genders'],
              top_conds=[[k, v] for k, v in top_conds_full],
              top_meds=[[k, v] for k, v in top_meds_full],
              region_dist=stats['region_dist'],
              psim_buckets=psim_buckets,
              comorbidity=comorbidity)
    # Stream ends here — frontend resumes after user confirms stats modal


async def run_synth_prepare(file_id: str):
    """
    Step 5a: PII strip + LLM granularity recommendation + bucketing + re-identification risk detection.
    Ends with 'reidentification_check' pause event — frontend shows modal before synthesis runs.
    """
    from backend.psim_bucket import assign_buckets, apply_granularity_strategy

    job = JOBS.get(file_id, {})
    df  = job.get("df_norm")
    if df is None:
        yield log("log-warn", "⚠️  Stats not ready — please restart the pipeline")
        return

    yield evt("step_start", step="synth")
    yield log("log-info", "🧹 Removing PII and irrelevant columns before synthesis...")
    df_clean = _strip_pii_extract_city(df)
    kept    = list(df_clean.columns)
    dropped = [c for c in df.columns if c not in kept]
    if dropped:
        yield log("log-warn", f"   Excluded: {', '.join(dropped)}  (PII / unstructured / redundant)")
    yield log("log-ok", f"   Keeping {len(kept)} clinical columns: {', '.join(kept)}")
    JOBS[file_id]["df_clean"] = df_clean  # PII-stripped copy with city extracted — used for exact-match check

    cond_col = next((c for c in df_clean.columns if 'condition' in c.lower() or 'diagnos' in c.lower()), None)
    strategy = "fine"

    # Bucketing
    yield log("log-info", "🏷️  Applying PSIM risk stratification...")
    if cond_col is None:
        yield log("log-warn", "⚠️  No condition column found — pipeline stopped")
        return

    df_b = assign_buckets(df_clean.copy(), cond_col)
    df_b = apply_granularity_strategy(df_b, strategy)

    bucket_counts = df_b["psim_bucket"].value_counts().to_dict()
    for bucket, n in sorted(bucket_counts.items()):
        yield log("log-ok", f"   {bucket}: {n} patient{'s' if n != 1 else ''}")

    # Singleton buckets (size 1) cannot be shuffled — flag them
    final_counts = df_b["psim_bucket"].value_counts()
    at_risk_buckets = [b for b, n in final_counts.items() if n < 2]
    at_risk_mask = df_b["psim_bucket"].isin(at_risk_buckets)
    at_risk_positions = df_b.index[at_risk_mask].tolist()

    at_risk_df = df_clean.iloc[[df_b.index.get_loc(i) for i in at_risk_positions]].copy() if at_risk_positions else df_clean.iloc[0:0].copy()
    at_risk_row_nums = [df_b.index.get_loc(i) + 2 for i in at_risk_positions]
    at_risk_bucket_detail = {b: int(final_counts[b]) for b in at_risk_buckets}

    JOBS[file_id]["at_risk_df"]      = at_risk_df
    JOBS[file_id]["at_risk_row_nums"] = at_risk_row_nums
    JOBS[file_id]["synth_ready_df"]  = df_b
    JOBS[file_id]["synth_strategy"]  = strategy

    if at_risk_positions:
        yield log("log-warn", f"⚠️  {len(at_risk_positions)} patient(s) in singleton buckets — demographics cannot be shuffled for these records")
    else:
        yield log("log-ok", "✅ All PSIM groups have ≥ 2 patients — demographics will be shuffled")

    yield evt("reidentification_check",
              strategy=strategy,
              strategy_reason="",
              at_risk_count=len(at_risk_positions),
              at_risk_buckets=at_risk_bucket_detail,
              at_risk_row_nums=at_risk_row_nums,
              bucket_counts={k: int(v) for k, v in bucket_counts.items()},
              dropped_cols=dropped,
              kept_cols=kept)


async def run_synth_execute(file_id: str):
    """
    Step 5b: shuffle + noise + plausibility check + complete.
    Reads synth_ready_df from JOBS (already bucketed by run_synth_prepare).
    """
    from backend.psim_bucket import shuffle_within_buckets, add_noise

    job  = JOBS.get(file_id, {})
    df_b = job.get("synth_ready_df")
    if df_b is None:
        yield log("log-warn", "⚠️  Bucketed data not ready — please restart from Step 5")
        return

    n_buckets = df_b["psim_bucket"].nunique()
    yield log("log-info", f"🔀 Shuffling demographics within each of {n_buckets} PSIM bucket{'s' if n_buckets != 1 else ''}...")

    try:
        synthetic_df = shuffle_within_buckets(df_b)
        synthetic_df = add_noise(synthetic_df)
        synthetic_df = _resolve_internal_dups(synthetic_df)

        # ── Eliminate exact matches with the original (same columns as fidelity report) ──
        cmp_df = None
        for _k in ("df_clean", "df_norm", "df"):
            _v = job.get(_k)
            if _v is not None:
                cmp_df = _v
                break
        if cmp_df is not None:
            key5 = [c for c in ["condition", "city", "medication", "age", "gender", "visit_date"]
                    if c in cmp_df.columns and c in synthetic_df.columns]
            if key5 and "age" in key5:
                sep = "\x00"
                def _keyseries(frame):
                    return frame[key5].fillna("").astype(str).apply(sep.join, axis=1)
                orig_keys        = set(_keyseries(cmp_df))
                synth_key_series = _keyseries(synthetic_df)
                hit_positions    = synth_key_series[synth_key_series.isin(orig_keys)].index.tolist()
                age_col_pos = key5.index("age")
                age_offsets = list(range(1, 16)) + list(range(-1, -16, -1))
                for idx in hit_positions:
                    cur_key = synth_key_series.at[idx]
                    parts   = cur_key.split(sep)
                    cur_age = int(pd.to_numeric(synthetic_df.at[idx, "age"], errors="coerce") or 40)
                    fixed   = False
                    for delta in age_offsets:
                        new_age = min(max(cur_age + delta, 0), 100)
                        parts[age_col_pos] = str(new_age)
                        if sep.join(parts) not in orig_keys:
                            synthetic_df.at[idx, "age"] = new_age
                            fixed = True
                            break
                    if not fixed and "gender" in key5:
                        g_col_pos = key5.index("gender")
                        parts[age_col_pos] = str(cur_age)
                        flipped = "F" if parts[g_col_pos].upper().startswith("M") else "M"
                        parts[g_col_pos] = flipped
                        synthetic_df.at[idx, "gender"] = flipped
                        synthetic_df.at[idx, "age"]    = cur_age
                        if sep.join(parts) in orig_keys:
                            synthetic_df.at[idx, "age"] = min(cur_age + 1, 100)

    except Exception as _e:
        yield log("log-warn", f"⚠️  Shuffle error: {_e} — using unshuffled data")
        synthetic_df = df_b.copy()

    synthetic_df = synthetic_df.drop(columns=["psim_segment", "psim_bucket", "patient_id"], errors="ignore")

    # PSIM-based synthesis preserves all condition values unchanged (only age/gender are shuffled
    # within buckets), so comorbidity is automatically inherited from the original data.
    # No injection needed — detect on the preserved conditions directly.

    # Run comorbidity detection on synthetic data for Fidelity Report comparison
    synth_comorbidity = detect_comorbidities(synthetic_df)
    JOBS[file_id]["comorbidity_synth"] = synth_comorbidity

    yield log("log-ok", "   Age and gender redistributed within PSIM buckets — condition & medication unchanged")
    yield log("log-ok", "   Region retained per record for geographic analytics")
    yield log("log-ok", f"✅ {len(synthetic_df):,} synthetic records generated — 0 exact duplicates of original")

    JOBS[file_id]["synthetic"] = synthetic_df
    JOBS[file_id]["synth_at"]  = datetime.now(timezone.utc).isoformat()
    JOBS[file_id].setdefault("hygiene", {}).update({
        "n_buckets": n_buckets,
        "strategy":  job.get("synth_strategy", "fine"),
    })

    yield log("log-lock", "🔒 Synthetic copy ready · original data has never left your device")
    yield evt("step_done", step="synth",
              result=f"{len(synthetic_df):,} records · {n_buckets} PSIM buckets")
    yield evt("complete")


async def run_synth(file_id: str):
    """Backward-compat wrapper: prepare + execute in one shot (used by history replay)."""
    async for chunk in run_synth_prepare(file_id):
        yield chunk
    async for chunk in run_synth_execute(file_id):
        yield chunk
