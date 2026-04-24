"""
backend/main.py

FastAPI backend for HealthIntel.
Run with:  uvicorn backend.main:app --reload --port 8000
"""
import io
import json
import os
import sqlite3
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

load_dotenv()   # loads ANTHROPIC_API_KEY from .env

from anthropic import AsyncAnthropic as _AC
from backend.processor import JOBS, run_inspect, run_normalize, run_stats, run_synth, run_synth_prepare, run_synth_execute, compute_stats

_ai_client = _AC()   # always Claude — used for chat tab, clinic assessment, fidelity review

ROOT        = Path(__file__).parent.parent
PENDING     = ROOT / "data" / "pending"
DL_REQUESTS = ROOT / "data" / "download_requests"
COMPLETED   = ROOT / "data" / "completed"
HISTORY     = ROOT / "data" / "history"
PENDING.mkdir(parents=True, exist_ok=True)
DL_REQUESTS.mkdir(parents=True, exist_ok=True)
COMPLETED.mkdir(parents=True, exist_ok=True)
HISTORY.mkdir(parents=True, exist_ok=True)
SYNTH_CACHE = ROOT / "data" / "synth_cache"
SYNTH_CACHE.mkdir(parents=True, exist_ok=True)

_clinic_timeline_cache: dict | None = None   # populated on first /api/clinic-timeline call
_patients_db: sqlite3.Connection | None = None  # in-memory SQLite, built on first /api/query call


def _save_synth_cache(file_id: str, synth_df: pd.DataFrame, cmp_df: pd.DataFrame | None, meta: dict):
    """Persist synthetic + comparison DataFrames to disk so fidelity survives server restarts."""
    try:
        base = SYNTH_CACHE / file_id
        synth_df.to_pickle(str(base) + "_synth.pkl")
        if cmp_df is not None:
            cmp_df.to_pickle(str(base) + "_cmp.pkl")
        (base.parent / (file_id + "_meta.json")).write_text(json.dumps(meta))
    except Exception:
        pass


def _load_synth_cache(file_id: str) -> tuple[pd.DataFrame | None, pd.DataFrame | None, dict]:
    """Reload cached synth data from disk. Returns (synth_df, cmp_df, meta)."""
    try:
        base = SYNTH_CACHE / file_id
        synth_df = pd.read_pickle(str(base) + "_synth.pkl")
        cmp_path = base.parent / (file_id + "_cmp.pkl")
        cmp_df   = pd.read_pickle(str(cmp_path)) if cmp_path.exists() else None
        meta_path = base.parent / (file_id + "_meta.json")
        meta      = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        return synth_df, cmp_df, meta
    except Exception:
        return None, None, {}


def _get_patients_db() -> sqlite3.Connection:
    global _patients_db
    if _patients_db is not None:
        return _patients_db
    full_path = ROOT / "data" / "patients_full.csv"
    if not full_path.exists():
        raise FileNotFoundError("patients_full.csv not found")
    df = pd.read_csv(full_path, keep_default_na=False)
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    df.to_sql("patients", conn, if_exists="replace", index=False)
    _patients_db = conn
    return conn

app = FastAPI(title="HealthIntel Backend", version="1.0.0")

# Allow all origins so the HTML can be opened as a local file (file://)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── LLM info / health ─────────────────────────────────────────────────────────

@app.get("/api/llm-info")
async def llm_info():
    """Return which LLM backend is active and whether Ollama is reachable."""
    import httpx
    from backend.processor import LLM_BACKEND, MODEL
    alive = False
    if LLM_BACKEND == "ollama":
        try:
            async with httpx.AsyncClient(timeout=2.0) as c:
                r = await c.get("http://localhost:11434/api/tags")
                alive = r.status_code == 200
        except Exception:
            alive = False
    return {
        "backend": LLM_BACKEND,
        "model":   MODEL,
        "ollama_alive": alive,
        "ollama_url": "http://localhost:11434" if LLM_BACKEND == "ollama" else None,
    }


# ── Upload ─────────────────────────────────────────────────────────────────────

@app.post("/api/upload")
async def upload_file(file: UploadFile):
    """Receive clinic CSV, parse it, store in memory, return file_id."""
    if not file.filename.endswith(".csv"):
        raise HTTPException(400, "Only CSV files are supported")
    contents = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(contents), keep_default_na=False)
    except Exception as e:
        raise HTTPException(400, f"Could not parse CSV: {e}")

    file_id = str(uuid.uuid4())
    JOBS[file_id] = {"df": df, "filename": file.filename}
    return {"file_id": file_id, "rows": len(df), "cols": len(df.columns)}


# ── History helpers ────────────────────────────────────────────────────────────

async def _inspect_with_history(file_id: str):
    """Wraps run_inspect; intercepts the 'pause' event and saves a history entry."""
    filename = JOBS.get(file_id, {}).get("filename", "upload.csv")
    async for chunk in run_inspect(file_id):
        yield chunk
        # chunk looks like: "data: {json}\n\n"
        if chunk.startswith("data:"):
            try:
                payload = json.loads(chunk[5:].strip())
                if payload.get("type") == "pause":
                    hist_id = str(uuid.uuid4())
                    entry = {
                        "id":           hist_id,
                        "filename":     filename,
                        "timestamp":    datetime.now(timezone.utc).isoformat(),
                        "total_issues": payload.get("issues", 0),
                        "agent_says":   payload.get("agent_says", ""),
                        "findings":     payload.get("findings", []),
                        "row_issues":   payload.get("row_issues", []),
                    }
                    (HISTORY / f"{hist_id}.json").write_text(json.dumps(entry, ensure_ascii=False))
                    JOBS[file_id]["hist_id"] = hist_id
            except Exception:
                pass


# ── Stream Steps 1-2 ──────────────────────────────────────────────────────────

@app.get("/api/stream/{file_id}")
async def stream_inspect(file_id: str):
    """SSE stream for Steps 1 (parse) and 2 (inspect). Ends with 'pause' event."""
    if file_id not in JOBS:
        raise HTTPException(404, "file_id not found — please upload first")
    return StreamingResponse(
        _inspect_with_history(file_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ── History endpoints ──────────────────────────────────────────────────────────

@app.get("/api/history")
async def list_history():
    """Return list of saved analysis runs, newest first."""
    entries = []
    for p in sorted(HISTORY.glob("*.json"), key=lambda f: f.stat().st_mtime, reverse=True):
        try:
            d = json.loads(p.read_text())
            entries.append({
                "id":           d["id"],
                "filename":     d["filename"],
                "timestamp":    d["timestamp"],
                "total_issues": d["total_issues"],
            })
        except Exception:
            pass
    return entries


@app.get("/api/history/{hist_id}")
async def get_history(hist_id: str):
    """Return full saved pause-event data for one history entry."""
    p = HISTORY / f"{hist_id}.json"
    if not p.exists():
        raise HTTPException(404, "History entry not found")
    return json.loads(p.read_text())


@app.delete("/api/history/{hist_id}")
async def delete_history(hist_id: str):
    """Delete a history entry by id."""
    p = HISTORY / f"{hist_id}.json"
    if not p.exists():
        raise HTTPException(404, "History entry not found")
    p.unlink()
    return {"deleted": hist_id}


# ── History wrappers for Steps 3-5 ────────────────────────────────────────────

def _update_history(hist_id: str, key: str, value):
    """Read-merge-write a single key into the history JSON file."""
    try:
        p = HISTORY / f"{hist_id}.json"
        if p.exists():
            entry = json.loads(p.read_text())
            entry[key] = value
            p.write_text(json.dumps(entry, ensure_ascii=False))
    except Exception:
        pass


async def _normalize_with_history(file_id: str):
    hist_id = JOBS.get(file_id, {}).get("hist_id")
    async for chunk in run_normalize(file_id):
        yield chunk
        if hist_id and chunk.startswith("data:"):
            try:
                payload = json.loads(chunk[5:].strip())
                if payload.get("type") == "normalize_summary":
                    _update_history(hist_id, "normalize", {
                        "rows_normalized": payload.get("rows_normalized", 0),
                        "terms_remapped":  payload.get("terms_remapped", 0),
                        "row_changes":     payload.get("row_changes", []),
                    })
            except Exception:
                pass


async def _stats_with_history(file_id: str):
    hist_id = JOBS.get(file_id, {}).get("hist_id")
    async for chunk in run_stats(file_id):
        yield chunk
        if hist_id and chunk.startswith("data:"):
            try:
                payload = json.loads(chunk[5:].strip())
                if payload.get("type") == "stats_summary":
                    _update_history(hist_id, "stats", {
                        k: payload.get(k) for k in
                        ["total", "mean_age", "genders", "top_conds",
                         "top_meds", "region_dist", "psim_buckets", "comorbidity"]
                    })
            except Exception:
                pass


async def _synth_with_history(file_id: str):
    hist_id = JOBS.get(file_id, {}).get("hist_id")
    async for chunk in run_synth(file_id):
        yield chunk
        if hist_id and chunk.startswith("data:"):
            try:
                payload = json.loads(chunk[5:].strip())
                if payload.get("type") == "complete":
                    synth_df = JOBS.get(file_id, {}).get("synthetic")
                    _update_history(hist_id, "synth", {
                        "rows": len(synth_df) if synth_df is not None else 0
                    })
            except Exception:
                pass


async def _synth_prepare_with_history(file_id: str):
    async for chunk in run_synth_prepare(file_id):
        yield chunk


async def _synth_execute_with_history(file_id: str):
    hist_id = JOBS.get(file_id, {}).get("hist_id")
    async for chunk in run_synth_execute(file_id):
        yield chunk
        if chunk.startswith("data:"):
            try:
                payload = json.loads(chunk[5:].strip())
                if payload.get("type") == "complete":
                    job      = JOBS.get(file_id, {})
                    synth_df = job.get("synthetic")
                    if hist_id and synth_df is not None:
                        _update_history(hist_id, "synth", {"rows": len(synth_df)})
                    # Save to disk so fidelity report survives server restarts
                    if synth_df is not None:
                        _c = job.get("df_clean")
                        cmp_df = _c if _c is not None else (job.get("df_norm") or job.get("df"))
                        meta = {
                            "stats":             job.get("stats", {}),
                            "hygiene":           job.get("hygiene", {}),
                            "synth_strategy":    job.get("synth_strategy", "fine"),
                            "comorbidity":       job.get("comorbidity", {}),
                            "comorbidity_synth": job.get("comorbidity_synth", {}),
                        }
                        _save_synth_cache(file_id, synth_df, cmp_df, meta)
            except Exception:
                pass


# ── Stream Steps 3-5 ──────────────────────────────────────────────────────────

@app.post("/api/continue/{file_id}")
async def stream_continue(file_id: str):
    """SSE stream for Step 3 (normalize). Ends with 'normalize_summary' pause event."""
    if file_id not in JOBS:
        raise HTTPException(404, "file_id not found")
    return StreamingResponse(
        _normalize_with_history(file_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/stats/{file_id}")
async def stream_stats(file_id: str):
    """SSE stream for Step 4 (stats). Ends with 'stats_summary' pause event."""
    if file_id not in JOBS:
        raise HTTPException(404, "file_id not found")
    return StreamingResponse(
        _stats_with_history(file_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ── Stream Step 5 (after user confirms stats modal) ───────────────────────────

@app.post("/api/synth-prepare/{file_id}")
async def stream_synth_prepare(file_id: str):
    """SSE stream for Step 5a: PII strip + LLM strategy + bucketing + risk detection.
    Ends with 'reidentification_check' pause event."""
    if file_id not in JOBS:
        raise HTTPException(404, "file_id not found")
    return StreamingResponse(
        _synth_prepare_with_history(file_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/synth/{file_id}")
async def stream_synth(file_id: str):
    """SSE stream for Step 5b (synth execute). Called after user confirms reidentification modal."""
    if file_id not in JOBS:
        raise HTTPException(404, "file_id not found")
    return StreamingResponse(
        _synth_execute_with_history(file_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/download-excluded/{file_id}")
async def download_excluded(file_id: str):
    """Download at-risk (re-identification risk) rows as CSV."""
    at_risk_df = JOBS.get(file_id, {}).get("at_risk_df")
    if at_risk_df is None or len(at_risk_df) == 0:
        raise HTTPException(400, "No excluded rows available")
    csv_bytes = at_risk_df.to_csv(index=False).encode("utf-8")
    return StreamingResponse(
        io.BytesIO(csv_bytes),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=excluded_patients_{file_id[:8]}.csv"},
    )


# ── Manual row edits / deletes from Step 2 detail page ────────────────────────

def _apply_patch(df, edits, deletes):
    """Apply edits and deletes to a DataFrame; returns new df. row_num is 1-indexed."""
    edit_count = 0
    for row_num, col, new_val in edits:
        idx = int(row_num) - 2
        if 0 <= idx < len(df) and col in df.columns:
            df.at[df.index[idx], col] = new_val
            edit_count += 1
    drop_indices = [df.index[int(r) - 2] for r in deletes if 0 <= int(r) - 2 < len(df)]
    if drop_indices:
        df = df.drop(index=drop_indices).reset_index(drop=True)
    return df, edit_count, len(drop_indices)


@app.post("/api/patch/{file_id}")
async def patch_rows(file_id: str, body: dict):
    """
    Apply manual edits and row deletes to the in-memory DataFrame.
    body = {
      "edits":   [[row_num, col, new_value], ...],   # row_num is 1-indexed (2 = first data row)
      "deletes": [row_num, ...]
    }
    """
    job = JOBS.get(file_id)
    if not job or "df" not in job:
        raise HTTPException(404, "file_id not found")

    edits   = body.get("edits", [])
    deletes = list(body.get("deletes", []))

    job["df"], edit_count, del_count = _apply_patch(job["df"], edits, deletes)

    # Patch df_norm in-place too (if normalize has already run), so stats can still use it
    if "df_norm" in job:
        job["df_norm"], _, _ = _apply_patch(job["df_norm"], edits, deletes)

    # Store rejected terminology mappings for run_normalize to respect
    rejected_terms = body.get("rejected_terms", [])
    if rejected_terms:
        job["rejected_terms"] = rejected_terms

    return {"edited": edit_count, "deleted": del_count, "rows_remaining": len(job["df"])}


# ── Submit synthetic to pending ────────────────────────────────────────────────

@app.post("/api/submit/{file_id}")
async def submit(file_id: str):
    """Save synthetic DataFrame to data/pending/ as CSV plus a JSON metadata sidecar."""
    job = JOBS.get(file_id)
    if not job or "synthetic" not in job:
        raise HTTPException(400, "Synthetic data not ready — run the pipeline first")
    synthetic_df = job["synthetic"]
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    orig = Path(job.get("filename", "upload")).stem
    filename = f"{orig}_synthetic_{ts}.csv"
    out_path = PENDING / filename
    synthetic_df.to_csv(out_path, index=False)

    # Write lifecycle metadata sidecar for Tab 4 review cards
    meta = {
        "orig_filename":  job.get("filename"),
        "submitted_at":   datetime.now(timezone.utc).isoformat(),
        "synth_at":       job.get("synth_at"),
        "raw_cleared_at": job.get("raw_cleared_at"),
        "rows":           len(synthetic_df),
    }
    out_path.with_suffix(".json").write_text(json.dumps(meta, indent=2))

    return {"filename": filename, "rows": len(synthetic_df)}


# ── Download synthetic (direct from memory) ───────────────────────────────────

@app.get("/api/download/{file_id}")
async def download(file_id: str):
    """Return synthetic CSV as a downloadable file."""
    job = JOBS.get(file_id)
    if not job or "synthetic" not in job:
        raise HTTPException(400, "Synthetic data not ready")
    synthetic_df = job["synthetic"]
    csv_bytes = synthetic_df.to_csv(index=False).encode("utf-8")
    filename = f"synthetic_{file_id[:8]}.csv"
    return StreamingResponse(
        io.BytesIO(csv_bytes),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


# ── Filtered export from patients_full.csv ────────────────────────────────────

@app.get("/api/export")
async def export_filtered(
    city: str = "", cond: str = "", age: str = "",
    date_from: str = "", date_to: str = "",
):
    """Return individual patient records from patients_full.csv, filtered by params."""
    full_path = ROOT / "data" / "patients_full.csv"
    if not full_path.exists():
        raise HTTPException(404, "Patient dataset not found on server")
    df = pd.read_csv(full_path, keep_default_na=False)

    # Locate columns case-insensitively
    city_col = next((c for c in df.columns if c.lower() == 'city'), None)
    cond_col = next((c for c in df.columns
                     if 'diagnos' in c.lower() or c.lower() == 'condition'), None)
    age_col  = next((c for c in df.columns if c.lower() == 'age'), None)
    date_col = next((c for c in df.columns if 'date' in c.lower()), None)

    if city and city_col:
        df = df[df[city_col] == city]

    if cond and cond_col:
        df = df[df[cond_col].astype(str).str.contains(cond, case=False, na=False)]

    if age and age_col:
        df[age_col] = pd.to_numeric(df[age_col], errors='coerce')
        if age == 'pediatric':
            df = df[df[age_col] <= 17]
        elif age == 'adult':
            df = df[(df[age_col] >= 18) & (df[age_col] <= 64)]
        elif age == 'elderly':
            df = df[df[age_col] >= 65]

    if date_col:
        df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
        if date_from:
            df = df[df[date_col] >= pd.Timestamp(date_from)]
        if date_to:
            df = df[df[date_col] <= pd.Timestamp(date_to)]

    csv_bytes = df.to_csv(index=False).encode('utf-8')
    fname_parts = [p.replace(' ', '_') for p in [city, cond, age] if p]
    if date_from or date_to:
        fname_parts.append(f"{date_from or 'start'}_to_{date_to or 'end'}")
    suffix = ('_' + '_'.join(fname_parts)) if fname_parts else ''
    filename = f"synthetic_export{suffix}.csv"
    return StreamingResponse(
        io.BytesIO(csv_bytes),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


# ── Pending queue ──────────────────────────────────────────────────────────────

@app.get("/api/pending")
async def list_pending():
    """List all CSV files in data/pending/ with lifecycle metadata."""
    files = []
    for p in sorted(PENDING.glob("*.csv"), key=lambda f: f.stat().st_mtime, reverse=True):
        meta_file = p.with_suffix(".json")
        meta = json.loads(meta_file.read_text()) if meta_file.exists() else {}
        try:
            row_count = sum(1 for _ in open(p)) - 1
        except Exception:
            row_count = -1
        files.append({
            "filename":       p.name,
            "rows":           row_count,
            "created":        datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M"),
            "orig_filename":  meta.get("orig_filename", p.name),
            "submitted_at":   meta.get("submitted_at"),
            "synth_at":       meta.get("synth_at"),
            "raw_cleared_at": meta.get("raw_cleared_at"),
        })
    return files


@app.get("/api/preview/{filename}")
async def preview(filename: str, page: int = 1, page_size: int = 50):
    """Return paginated rows of a pending file as JSON records."""
    path = PENDING / filename
    if not path.exists():
        raise HTTPException(404, f"{filename} not found in pending")
    df = pd.read_csv(path, keep_default_na=False)
    total = len(df)
    start = (page - 1) * page_size
    chunk = df.iloc[start : start + page_size]
    total_pages = max(1, (total + page_size - 1) // page_size)
    return {
        "columns":     df.columns.tolist(),
        "rows":        chunk.to_dict(orient="records"),
        "total":       total,
        "page":        page,
        "page_size":   page_size,
        "total_pages": total_pages,
    }


@app.get("/api/preview-synth/{file_id}")
async def preview_synth(file_id: str, page: int = 1, page_size: int = 50):
    """Return paginated rows from in-memory synthetic DataFrame."""
    job = JOBS.get(file_id)
    if not job or "synthetic" not in job:
        raise HTTPException(400, "Synthetic data not ready")
    df = job["synthetic"]
    total = len(df)
    start = (page - 1) * page_size
    chunk = df.iloc[start : start + page_size]
    total_pages = max(1, (total + page_size - 1) // page_size)
    return {
        "columns":     df.columns.tolist(),
        "rows":        chunk.to_dict(orient="records"),
        "total":       total,
        "page":        page,
        "page_size":   page_size,
        "total_pages": total_pages,
    }


@app.get("/api/fidelity-report/{file_id}")
async def fidelity_report(file_id: str):
    """Fidelity report: statistical pattern comparison + exact duplicate check."""
    from backend.psim_bucket import assign_buckets, apply_granularity_strategy

    job = JOBS.get(file_id)
    _loaded_from_cache = False
    if not job or "synthetic" not in job:
        # Try disk cache (survives server restarts)
        synth_df, cmp_df, meta = _load_synth_cache(file_id)
        if synth_df is None:
            raise HTTPException(400, "Synthetic data not ready — please re-run synthesis")
        orig_df  = cmp_df  # best available original-side data from cache
        orig     = meta.get("stats", {})
        hygiene  = meta.get("hygiene", {})
        strategy = meta.get("synth_strategy", "fine")
        _cached_comorbidity       = meta.get("comorbidity", {})
        _cached_comorbidity_synth = meta.get("comorbidity_synth", {})
        _loaded_from_cache = True
    else:
        orig_df  = job["df_norm"] if "df_norm" in job else job.get("df")
        _c = job.get("df_clean")
        cmp_df   = _c if _c is not None else orig_df
        synth_df = job["synthetic"]
        orig     = job.get("stats", {})
        hygiene  = job.get("hygiene", {})
        strategy = job.get("synth_strategy", "fine")
        _cached_comorbidity       = {}
        _cached_comorbidity_synth = {}

    synth    = compute_stats(synth_df)

    orig_total  = orig.get("total", 1)
    synth_total = synth.get("total", 1)

    # ── Age bin distributions (10-year groups) ─────────────────────────────────
    def _age_bins(ages):
        bins: dict[str, int] = {}
        for a in ages:
            try:
                b = (int(float(a)) // 10) * 10
                bins[f"{b}s"] = bins.get(f"{b}s", 0) + 1
            except (ValueError, TypeError):
                pass
        return dict(sorted(bins.items(), key=lambda x: int(x[0].rstrip('s'))))

    # ── PSIM segment distribution ───────────────────────────────────────────────
    psim_orig: dict  = {}
    psim_synth: dict = {}

    def _get_psim_dist(df: pd.DataFrame) -> dict:
        cond_col = next((c for c in df.columns if "condition" in c.lower()), None)
        if cond_col is None:
            return {}
        df_b = assign_buckets(df.copy(), cond_col)
        df_b = apply_granularity_strategy(df_b, strategy)
        return {str(k): int(v) for k, v in df_b.groupby("psim_segment").size().items()}

    try:
        if orig_df is not None:
            psim_orig  = _get_psim_dist(orig_df)
        psim_synth = _get_psim_dist(synth_df)
    except Exception:
        pass

    # ── Top-5 conditions ──────────────────────────────────────────────────────
    orig_top5  = [[k, v] for k, v in sorted(orig.get("cond_counts", {}).items(),  key=lambda x: -x[1])[:5]]
    synth_top5 = [[k, v] for k, v in sorted(synth.get("cond_counts", {}).items(), key=lambda x: -x[1])[:5]]

    # ── Exact copy check: 6-column match including visit_date ────────────────
    # condition+medication stay fixed in PSIM shuffle, so 5-col match produces
    # many false positives. Adding visit_date (±7-day jitter) makes true
    # duplicates extremely rare while still catching real verbatim copies.
    exact_matches = 0
    try:
        key_cols = [c for c in ["condition", "city", "medication", "age", "gender", "visit_date"]
                    if cmp_df is not None and c in cmp_df.columns and c in synth_df.columns]
        if key_cols and cmp_df is not None:
            orig_keys = set(cmp_df[key_cols].fillna("").astype(str).apply(tuple, axis=1))
            exact_matches = int(
                synth_df[key_cols].fillna("").astype(str).apply(tuple, axis=1).isin(orig_keys).sum()
            )
    except Exception:
        pass

    # ── Clinical pattern analysis (condition-med pairing, age×cond, gender×cond) ──
    cp_orig: dict  = {}
    cp_synth: dict = {}

    def _cond_med_top(df: pd.DataFrame) -> dict:
        if "condition" not in df.columns or "medication" not in df.columns:
            return {}
        result = {}
        for c in df["condition"].value_counts().index[:8]:
            sub = df[df["condition"] == c]["medication"].value_counts()
            if len(sub):
                result[str(c)] = str(sub.index[0])
        return result

    def _age_by_cond(df: pd.DataFrame, conds: list) -> dict:
        if "condition" not in df.columns or "age" not in df.columns:
            return {}
        result = {}
        for c in conds:
            ages = pd.to_numeric(df[df["condition"] == c]["age"], errors="coerce").dropna()
            if len(ages):
                result[c] = round(float(ages.mean()), 1)
        return result

    def _pct_female(df: pd.DataFrame, conds: list) -> dict:
        if "condition" not in df.columns or "gender" not in df.columns:
            return {}
        result = {}
        for c in conds:
            sub = df[df["condition"] == c]
            if len(sub):
                result[c] = round(float(sub["gender"].str.upper().str.startswith("F").sum() / len(sub) * 100), 1)
        return result

    top_conds_for_analysis: list = []
    try:
        ref_df = orig_df if orig_df is not None else synth_df
        top_conds_for_analysis = [str(c) for c in ref_df["condition"].value_counts().index[:8]] \
            if "condition" in ref_df.columns else []
        cp_orig = {
            "cond_med":  _cond_med_top(orig_df) if orig_df is not None else {},
            "age_cond":  _age_by_cond(orig_df, top_conds_for_analysis) if orig_df is not None else {},
            "pct_f":     _pct_female(orig_df, top_conds_for_analysis) if orig_df is not None else {},
        }
        cp_synth = {
            "cond_med":  _cond_med_top(synth_df),
            "age_cond":  _age_by_cond(synth_df, top_conds_for_analysis),
            "pct_f":     _pct_female(synth_df, top_conds_for_analysis),
        }
    except Exception:
        pass

    # ── Composite fidelity score (0–100) ──────────────────────────────────────
    score_breakdown: dict = {"duplicates": 0, "age_mean": 0, "gender": 0, "psim": 0, "cond_med": 0}
    try:
        # 25 pts: no exact duplicates
        score_breakdown["duplicates"] = max(0, 25 - exact_matches) if exact_matches > 0 else 25

        # 20 pts: age mean accuracy
        age_diff = abs((orig.get("mean_age") or 0) - (synth.get("mean_age") or 0))
        score_breakdown["age_mean"] = 20 if age_diff < 2 else (12 if age_diff < 5 else (5 if age_diff < 10 else 0))

        # 15 pts: gender ratio
        def _female_pct(g: dict) -> float:
            tot = sum(g.values()) or 1
            f = sum(v for k, v in g.items() if k.upper().startswith("F"))
            return f / tot * 100
        g_orig_pct  = _female_pct(orig.get("genders", {}))
        g_synth_pct = _female_pct(synth.get("genders", {}))
        g_diff = abs(g_orig_pct - g_synth_pct)
        score_breakdown["gender"] = 15 if g_diff < 2 else (10 if g_diff < 5 else (5 if g_diff < 10 else 0))

        # 20 pts: PSIM distribution overlap
        if psim_orig and psim_synth:
            o_tot = sum(psim_orig.values()) or 1
            s_tot = sum(psim_synth.values()) or 1
            segs  = set(psim_orig) | set(psim_synth)
            overlap = sum(min(psim_orig.get(s, 0) / o_tot, psim_synth.get(s, 0) / s_tot) for s in segs)
            score_breakdown["psim"] = round(overlap * 20)

        # 20 pts: condition-medication pairing match rate
        cm_o = cp_orig.get("cond_med", {})
        cm_s = cp_synth.get("cond_med", {})
        shared = [c for c in cm_o if c in cm_s]
        if shared:
            matched = sum(1 for c in shared if cm_o[c] == cm_s[c])
            score_breakdown["cond_med"] = round(matched / len(shared) * 20)
    except Exception:
        pass

    fidelity_total = sum(score_breakdown.values())

    # ── Comorbidity comparison ─────────────────────────────────────────────────
    from backend.processor import detect_comorbidities
    # Prefer cached values (from disk meta or live JOBS), fall back to recomputing
    comorbidity_orig  = (job.get("comorbidity") if not _loaded_from_cache else None) or _cached_comorbidity or {}
    comorbidity_synth = (job.get("comorbidity_synth") if not _loaded_from_cache else None) or _cached_comorbidity_synth or {}
    if not comorbidity_orig and orig_df is not None:
        try:
            comorbidity_orig = detect_comorbidities(orig_df)
        except Exception:
            comorbidity_orig = {}
    if not comorbidity_synth:
        try:
            comorbidity_synth = detect_comorbidities(synth_df)
        except Exception:
            comorbidity_synth = {}

    # Build side-by-side pairs comparison: orig top-6 + corresponding synth count
    synth_pair_counts: dict[tuple, int] = {
        tuple(sorted(p["pair"])): p["count"]
        for p in (comorbidity_synth.get("pairs") or [])
        if len(p.get("pair", [])) == 2
    }
    orig_top6 = (comorbidity_orig.get("pairs") or [])[:6]
    pairs_comparison = []
    for p in orig_top6:
        if len(p.get("pair", [])) != 2:
            continue
        key = tuple(sorted(p["pair"]))
        pairs_comparison.append({
            "pair": list(p["pair"]),
            "original_count": p["count"],
            "synthetic_count": synth_pair_counts.get(key, 0),
        })

    return {
        "metrics": {
            "row_count": {
                "original":  orig_total,
                "synthetic": synth_total,
            },
            "age": {
                "original_mean":  round(orig.get("mean_age") or 0, 1),
                "synthetic_mean": round(synth.get("mean_age") or 0, 1),
                "original_bins":  _age_bins(orig.get("ages", [])),
                "synthetic_bins": _age_bins(synth.get("ages", [])),
            },
            "gender": {
                "original":  orig.get("genders", {}),
                "synthetic": synth.get("genders", {}),
            },
            "conditions": {
                "original_top5":  orig_top5,
                "synthetic_top5": synth_top5,
            },
            "psim_segments": {
                "original":  psim_orig,
                "synthetic": psim_synth,
            },
            "clinical_patterns": {
                "top_conds":          top_conds_for_analysis,
                "cond_med_original":  cp_orig.get("cond_med", {}),
                "cond_med_synthetic": cp_synth.get("cond_med", {}),
                "age_by_cond_original":  cp_orig.get("age_cond", {}),
                "age_by_cond_synthetic": cp_synth.get("age_cond", {}),
                "pct_female_original":   cp_orig.get("pct_f", {}),
                "pct_female_synthetic":  cp_synth.get("pct_f", {}),
            },
        },
        "fidelity_score": {
            "total":     fidelity_total,
            "breakdown": score_breakdown,
        },
        "exact_match_count": exact_matches,
        "hygiene": hygiene,
        "comorbidity_comparison": {
            "original_rate":    comorbidity_orig.get("rate", 0),
            "synthetic_rate":   comorbidity_synth.get("rate", 0),
            "pairs_comparison": pairs_comparison,
        },
    }


@app.post("/api/destroy/{file_id}")
async def destroy_raw(file_id: str):
    """Explicitly destroy raw patient data from server memory (user-confirmed)."""
    job = JOBS.get(file_id)
    if not job:
        raise HTTPException(404, "Job not found")
    destroyed = []
    for key in ["df", "df_norm"]:
        if key in job:
            del job[key]
            destroyed.append(key)
    job["raw_cleared_at"] = datetime.now(timezone.utc).isoformat()
    return {"destroyed": destroyed, "cleared_at": job["raw_cleared_at"]}


@app.get("/api/service-gap")
async def service_gap():
    """Compute PSIM distribution + clinic coverage gap per city for Dashboard Service Gap view."""
    from backend.psim_bucket import condition_to_bucket

    full_path = ROOT / "data" / "patients_full.csv"
    if not full_path.exists():
        raise HTTPException(404, "Patient dataset not found")

    df = pd.read_csv(full_path, keep_default_na=False)
    cond_col   = next((c for c in df.columns if 'condition' in c.lower() or 'diagnos' in c.lower()), None)
    city_col   = next((c for c in df.columns if c.lower() in ('region', 'city')), None)
    clinic_col = next((c for c in df.columns if c.lower() == 'clinic'), None)

    if not cond_col or not city_col:
        raise HTTPException(400, "Missing condition or region column")

    HIGH_RISK = {"3A", "3B", "4"}
    SEGS = ["1", "2A", "2B", "3A", "3B", "4"]

    df["_seg"] = df[cond_col].fillna("").apply(lambda c: condition_to_bucket(str(c))[0])

    cities_data: dict = {}
    for city, grp in df.groupby(city_col):
        total = len(grp)
        seg_counts = grp["_seg"].value_counts().to_dict()
        seg_pct = {s: round(seg_counts.get(s, 0) / total * 100, 1) for s in SEGS}
        high_risk_n = sum(seg_counts.get(s, 0) for s in HIGH_RISK)
        clinic_n = int(grp[clinic_col].nunique()) if clinic_col else 1
        cities_data[str(city)] = {
            "total":                int(total),
            "seg_pct":              seg_pct,
            "high_risk_n":          int(high_risk_n),
            "clinic_count":         clinic_n,
            "high_risk_per_clinic": round(high_risk_n / max(clinic_n, 1), 1),
        }

    best_city = min(cities_data, key=lambda c:
        sum(cities_data[c]["seg_pct"].get(s, 0) for s in HIGH_RISK))

    ontario_benchmark = {"1": 38, "2A": 32, "2B": 12, "3A": 10, "3B": 4, "4": 4}

    return {
        "cities":            cities_data,
        "best_city":         best_city,
        "ontario_benchmark": ontario_benchmark,
        "high_risk_segs":    list(HIGH_RISK),
    }


@app.get("/api/clinic-list")
async def clinic_list():
    """Return sorted list of unique clinic names from patients_full.csv."""
    full_path = ROOT / "data" / "patients_full.csv"
    if not full_path.exists():
        return []
    df = pd.read_csv(full_path, usecols=["clinic"])
    return sorted(df["clinic"].dropna().unique().tolist())


@app.post("/api/clinic-capacity")
async def clinic_capacity(body: dict):
    """Assess clinic capacity vs actual visit volume, with LLM overload verdict.
    Swap model to Ollama/Qwen by replacing _ai_client call with httpx to localhost:11434.
    """
    clinic    = body.get("clinic", "")
    hours_day = float(body.get("hours_per_day", 8))
    days_week = int(body.get("days_per_week", 5))
    staff     = body.get("staff", {})   # {gp, specialist, np, nurse}

    full_path = ROOT / "data" / "patients_full.csv"
    if not full_path.exists():
        raise HTTPException(404, "Patient dataset not found")
    df = pd.read_csv(full_path)

    clinic_col = next((c for c in df.columns if c.lower() == "clinic"), None)
    if not clinic_col:
        raise HTTPException(400, "No clinic column in dataset")

    clinic_df    = df[df[clinic_col] == clinic]
    total_visits = len(clinic_df)

    # Daily average from actual date range in dataset
    date_range_days = 365
    date_col = next((c for c in clinic_df.columns if "date" in c.lower()), None)
    if date_col:
        dates = pd.to_datetime(clinic_df[date_col], errors="coerce").dropna()
        if len(dates) > 1:
            date_range_days = max(1, (dates.max() - dates.min()).days)

    daily_avg   = round(total_visits / date_range_days, 1)
    monthly_avg = round(total_visits / (date_range_days / 30.44))

    # Ontario primary-care benchmarks, scaled to actual hours (baseline = 8 h)
    scale     = hours_day / 8
    daily_cap = (
        staff.get("gp", 0) * 22 +
        staff.get("specialist", 0) * 14 +
        staff.get("np", 0) * 16
    ) * scale
    monthly_cap = round(daily_cap * days_week * 4.33)
    utilization = round(daily_avg / daily_cap * 100, 1) if daily_cap > 0 else None

    # LLM verdict (swap model string to "qwen2.5:7b" when Ollama is ready)
    prompt = (
        f"Ontario primary-care capacity advisor.\n\n"
        f"Clinic: {clinic}\n"
        f"Schedule: {hours_day}h/day, {days_week} days/week\n"
        f"Staff: {staff.get('gp',0)} GP, {staff.get('specialist',0)} specialist, "
        f"{staff.get('np',0)} NP, {staff.get('nurse',0)} RN\n"
        f"Estimated daily capacity: {daily_cap:.0f} patients\n"
        f"Actual daily average: {daily_avg} patients (from {total_visits} visit records)\n"
        f"Utilization: {utilization}%\n\n"
        f"Give: 1) one-word verdict (Overloaded/At Risk/Healthy), "
        f"2) main bottleneck if any, 3) one practical recommendation. Max 4 sentences."
    )
    try:
        msg = await _ai_client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=350,
            messages=[{"role": "user", "content": prompt}],
        )
        llm_text = msg.content[0].text.strip()
    except Exception as e:
        llm_text = f"Assessment unavailable: {e}"

    return {
        "clinic":          clinic,
        "total_visits":    total_visits,
        "daily_avg":       daily_avg,
        "monthly_avg":     int(monthly_avg),
        "daily_cap":       round(daily_cap),
        "monthly_cap":     int(monthly_cap),
        "utilization":     utilization,
        "date_range_days": date_range_days,
        "llm":             llm_text,
    }


@app.get("/api/clinic-timeline")
async def clinic_timeline():
    """Return monthly visit counts per clinic for timeline charts. Cached after first call."""
    global _clinic_timeline_cache
    if _clinic_timeline_cache is not None:
        return _clinic_timeline_cache
    full_path = ROOT / "data" / "patients_full.csv"
    if not full_path.exists():
        raise HTTPException(404, "Patient dataset not found")
    df = pd.read_csv(full_path, usecols=["clinic", "visit_date"])
    df["visit_date"] = pd.to_datetime(df["visit_date"], errors="coerce")
    df = df.dropna(subset=["visit_date"])
    df["month"] = df["visit_date"].dt.to_period("M").astype(str)
    result = {}
    for clinic, grp in df.groupby("clinic"):
        monthly = grp.groupby("month").size().sort_index()
        result[clinic] = {
            "months": monthly.index.tolist(),
            "visits": [int(v) for v in monthly.values],
        }
    _clinic_timeline_cache = result
    return result


@app.get("/api/analyze/{filename}")
async def analyze_pending(filename: str):
    """Run quality checks, duplicate detection, and AI assessment on a pending synthetic file."""
    import re as _re
    path = PENDING / filename
    if not path.exists():
        raise HTTPException(404, f"{filename} not found in pending")
    syn_df = pd.read_csv(path, keep_default_na=False)

    # ── Quality checks ──
    missing = {}
    for col in syn_df.columns:
        n = int(syn_df[col].isna().sum() + (syn_df[col].astype(str) == '').sum())
        if n > 0:
            missing[col] = n

    date_col = next((c for c in syn_df.columns if 'date' in c.lower()), None)
    bad_dates = 0
    if date_col:
        bad_dates = int(syn_df[date_col].dropna().apply(
            lambda x: not bool(_re.match(r'^\d{4}-\d{2}-\d{2}$', str(x).strip()))
        ).sum())

    key_cols = [c for c in ['age', 'gender', 'condition', 'region', 'clinic'] if c in syn_df.columns]
    if not key_cols:  # fallback for legacy data
        key_cols = [c for c in ['age', 'gender', 'condition', 'city'] if c in syn_df.columns]

    # ── Overlap with existing DB ──
    overlap: dict = {}
    full_path = ROOT / "data" / "patients_full.csv"
    if full_path.exists():
        full_df = pd.read_csv(full_path)
        overlap["db_size"] = len(full_df)
        common = [c for c in key_cols if c in full_df.columns]
        if common:
            syn_t  = set(map(tuple, syn_df[common].dropna().values.tolist()))
            full_t = set(map(tuple, full_df[common].dropna().values.tolist()))
            n_match = len(syn_t & full_t)
            overlap["tuple_matches"] = n_match
            overlap["match_pct"] = round(n_match / len(syn_df) * 100, 1) if len(syn_df) else 0

    # ── LLM assessment ──
    sample = syn_df.head(20).to_csv(index=False)
    llm_text = ""
    try:
        msg = await _ai_client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=400,
            messages=[{"role": "user", "content":
                f"Medical data reviewer. Assess this synthetic patient CSV sample.\n\nCSV:\n{sample}\n\n"
                f"Context: missing={missing}, db_overlap={overlap.get('match_pct', 'N/A')}%\n\n"
                f"Give: verdict (Good/Fair/Poor), 2-3 key findings, recommendation (Approve/Review/Reject). "
                f"Max 4 sentences."}],
        )
        llm_text = msg.content[0].text.strip()
    except Exception as e:
        llm_text = f"AI unavailable: {e}"

    return {
        "quality": {
            "total":         len(syn_df),
            "missing":       missing,
            "bad_dates":     bad_dates,
        },
        "overlap": overlap,
        "llm":     llm_text,
    }


# ── Approve / Reject ──────────────────────────────────────────────────────────

@app.post("/api/approve/{filename}")
async def approve(filename: str):
    """Merge pending CSV into patients_full.csv, re-run embed script."""
    src = PENDING / filename
    if not src.exists():
        raise HTTPException(404, f"{filename} not found")

    full_path = ROOT / "data" / "patients_full.csv"
    new_df  = pd.read_csv(src)
    full_df = pd.read_csv(full_path)

    # Align columns — only keep columns that exist in patients_full
    common_cols = [c for c in full_df.columns if c in new_df.columns]
    merged = pd.concat([full_df, new_df[common_cols]], ignore_index=True)
    merged.to_csv(full_path, index=False)

    # Re-embed into HTML so Dashboard updates
    embed_script = ROOT / "scripts" / "embed_from_csv.py"
    try:
        subprocess.run(["python", str(embed_script)], check=True, capture_output=True)
    except subprocess.CalledProcessError as e:
        # Non-fatal — data is merged, just couldn't refresh HTML
        pass

    src.unlink()
    meta_path = src.with_suffix(".json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta["status"] = "approved"
    meta["resolved_at"] = datetime.now(timezone.utc).isoformat()
    (COMPLETED / meta_path.name).write_text(json.dumps(meta, indent=2))
    if meta_path.exists():
        meta_path.unlink()

    # Invalidate SQLite cache so next /api/query picks up the merged data
    global _patients_db
    _patients_db = None

    return {"merged": len(new_df), "total": len(merged), "message": "Approved and merged successfully"}


@app.post("/api/reject/{filename}")
async def reject(filename: str):
    """Delete a pending file and its metadata sidecar."""
    path = PENDING / filename
    if not path.exists():
        raise HTTPException(404, f"{filename} not found")
    path.unlink()
    meta_path = path.with_suffix(".json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta["status"] = "rejected"
    meta["resolved_at"] = datetime.now(timezone.utc).isoformat()
    (COMPLETED / meta_path.name).write_text(json.dumps(meta, indent=2))
    if meta_path.exists():
        meta_path.unlink()
    return {"message": f"{filename} rejected and removed"}


# ── Submission status (for Tab 2 polling) ─────────────────────────────────────

@app.get("/api/submission-status/{filename}")
async def submission_status(filename: str):
    """Return approval status for a submitted synthetic file."""
    if (PENDING / filename).exists():
        return {"status": "pending"}
    completed_meta = COMPLETED / (Path(filename).stem + ".json")
    if completed_meta.exists():
        return {"status": json.loads(completed_meta.read_text()).get("status", "unknown")}
    return {"status": "unknown"}


# ── Download Request Queue ────────────────────────────────────────────────────

@app.get("/api/download-requests")
async def list_download_requests():
    """List all download requests."""
    reqs = []
    for p in sorted(DL_REQUESTS.glob("*.json"), key=lambda f: f.stat().st_mtime, reverse=True):
        reqs.append(json.loads(p.read_text()))
    return reqs


@app.post("/api/download-requests")
async def create_download_request(body: dict):
    """Submit a new download request."""
    req_id = str(uuid.uuid4())[:8]
    req = {
        "id":          req_id,
        "requester":   body.get("requester", "Unknown"),
        "purpose":     body.get("purpose", ""),
        "filters":     body.get("filters", {}),
        "created_at":  datetime.now(timezone.utc).isoformat(),
        "status":      "pending",
    }
    (DL_REQUESTS / f"{req_id}.json").write_text(json.dumps(req, indent=2))
    return req


@app.get("/api/download-requests/{req_id}")
async def get_download_request(req_id: str):
    """Get status of a single download request."""
    path = DL_REQUESTS / f"{req_id}.json"
    if not path.exists():
        raise HTTPException(404, "Request not found")
    return json.loads(path.read_text())


@app.post("/api/download-requests/{req_id}/approve")
async def approve_download_request(req_id: str):
    """Approve a download request."""
    path = DL_REQUESTS / f"{req_id}.json"
    if not path.exists():
        raise HTTPException(404, "Request not found")
    req = json.loads(path.read_text())
    req["status"] = "approved"
    req["approved_at"] = datetime.now(timezone.utc).isoformat()
    path.write_text(json.dumps(req, indent=2))
    return req


@app.post("/api/download-requests/{req_id}/reject")
async def reject_download_request(req_id: str):
    """Reject a download request."""
    path = DL_REQUESTS / f"{req_id}.json"
    if not path.exists():
        raise HTTPException(404, "Request not found")
    req = json.loads(path.read_text())
    req["status"] = "rejected"
    path.write_text(json.dumps(req, indent=2))
    return req


# ── Stats ──────────────────────────────────────────────────────────────────────

@app.get("/api/stats")
async def stats():
    """Return overall patient count from patients_full.csv."""
    full_path = ROOT / "data" / "patients_full.csv"
    if not full_path.exists():
        return {"total_patients": 0, "pending_files": len(list(PENDING.glob("*.csv")))}
    df = pd.read_csv(full_path)
    return {
        "total_patients": len(df),
        "pending_files": len(list(PENDING.glob("*.csv"))),
    }


# ── Review UI ─────────────────────────────────────────────────────────────────

@app.get("/review")
async def review_ui():
    """Serve the human review page."""
    return FileResponse(Path(__file__).parent / "review.html")


# ── Health check ──────────────────────────────────────────────────────────────

@app.get("/")
async def root():
    return {"status": "ok", "message": "HealthIntel backend running"}


# ── Real SQL query endpoint ───────────────────────────────────────────────────

@app.post("/api/query")
async def run_sql_query(body: dict):
    """Execute a SELECT query against patients_full.csv via in-memory SQLite."""
    sql = (body.get("sql") or body.get("query") or "").strip()
    if not sql:
        raise HTTPException(400, "No SQL provided")
    if not sql.upper().lstrip().startswith("SELECT"):
        raise HTTPException(400, "Only SELECT queries are allowed")
    try:
        conn = _get_patients_db()
        cursor = conn.execute(sql)
        columns = [d[0] for d in cursor.description]
        rows = cursor.fetchmany(500)
        return {"columns": columns, "rows": [list(r) for r in rows], "count": len(rows)}
    except sqlite3.Error as e:
        raise HTTPException(400, f"SQL error: {e}")
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))


# ── Chat proxy (keeps API key server-side) ────────────────────────────────────

@app.post("/api/chat")
async def chat_proxy(body: dict):
    """Proxy frontend chat messages to Anthropic — API key never leaves the server."""
    try:
        resp = await _ai_client.messages.create(
            model=body.get("model", "claude-sonnet-4-6"),
            max_tokens=body.get("max_tokens", 4096),
            system=body.get("system", ""),
            tools=body.get("tools") or [],
            messages=body["messages"],
        )
        return resp.model_dump()
    except Exception as e:
        raise HTTPException(500, str(e))


def _build_comorbidity_prompt(comorbidity: dict) -> str:
    top_pairs = comorbidity.get("pairs", [])[:5]
    rate = comorbidity.get("rate", 0)
    by_region = comorbidity.get("by_region", {})
    pairs_text = "\n".join(
        f"  - {p['pair'][0]} + {p['pair'][1]}: {p['count']} patients"
        for p in top_pairs if len(p.get("pair", [])) == 2
    )
    region_lines = []
    for region, rdata in list(by_region.items())[:5]:
        pair_str = " + ".join(rdata.get("top_pair", [])) if rdata.get("top_pair") else "N/A"
        region_lines.append(
            f"  - {region}: top comorbidity = {pair_str}, avg age = {rdata.get('avg_age', 'N/A')}"
        )
    region_text = "\n".join(region_lines)
    return (
        f"You are a population health analyst. Based on the following comorbidity statistics from a clinic dataset, "
        f"write a concise 2-3 paragraph population portrait in English. Focus on: what the comorbidity patterns suggest "
        f"about the patient population's health burden, any regional differences worth noting, and clinical implications "
        f"for care delivery.\n\n"
        f"Overall comorbidity rate: {round(rate*100)}%\n\n"
        f"Top comorbidity pairs:\n{pairs_text or '  (none detected)'}\n\n"
        f"Regional breakdown:\n{region_text or '  (no regional data)'}\n\n"
        f"Write in professional but accessible language. Do not include any preamble or headers."
    )


@app.post("/api/population_portrait")
async def population_portrait(body: dict):
    """Stream an AI population portrait from comorbidity data passed directly in the request body."""
    comorbidity = body.get("comorbidity")
    if not comorbidity:
        raise HTTPException(400, "Request body must include 'comorbidity' field")
    prompt = _build_comorbidity_prompt(comorbidity)

    async def _stream():
        async with _ai_client.messages.stream(
            model="claude-sonnet-4-6",
            max_tokens=600,
            messages=[{"role": "user", "content": prompt}],
        ) as stream:
            async for text in stream.text_stream:
                yield text

    return StreamingResponse(_stream(), media_type="text/plain")


@app.post("/api/comorbidity_insight/{file_id}")
async def comorbidity_insight(file_id: str):
    """Stream an AI population portrait based on Tab2 job comorbidity data."""
    job = JOBS.get(file_id, {})
    comorbidity = job.get("comorbidity")
    if not comorbidity:
        raise HTTPException(404, "Comorbidity data not found — run Step 4 first")
    prompt = _build_comorbidity_prompt(comorbidity)

    async def _stream():
        async with _ai_client.messages.stream(
            model="claude-sonnet-4-6",
            max_tokens=600,
            messages=[{"role": "user", "content": prompt}],
        ) as stream:
            async for text in stream.text_stream:
                yield text

    return StreamingResponse(_stream(), media_type="text/plain")
