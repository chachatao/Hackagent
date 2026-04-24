"""
HealthIntel Demo - Landing Page
Medical AI platform for synthetic data generation and healthcare analytics.
"""
import streamlit as st
from pathlib import Path

st.set_page_config(
    page_title="HealthIntel",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("HealthIntel: Privacy-Preserving Healthcare Analytics")

st.markdown("""
A demonstration of how AI can enable healthcare data analysis
while maintaining strict patient privacy through synthetic data generation.
""")

st.divider()

# Architecture diagram
st.header("Architecture: Privacy-by-Design")

st.code("""
┌──────────── PRIVACY BOUNDARY: 100% LOCAL ─────────────┐
│                                                        │
│  Local Medical LLM (Ollama: Meditron-7B)               │
│  + RAG Knowledge Base (ChromaDB + SNOMED CT)           │
│                                                        │
│  Raw CSV (sensitive patient data)                      │
│       │                                                │
│       ▼                                                │
│  NORMALIZATION → STATISTICAL PROFILING → SDV SYNTHESIS │
│       │                                                │
│       ▼                                                │
│  Synthetic Dataset (de-identified, zero PII)           │
│                                                        │
└────────────────────┬───────────────────────────────────┘
                     │
            ═══ privacy barrier ═══
                     │
┌────────────────────▼───────────────────────────────────┐
│  Claude AI Analytics (data is already synthetic)       │
│  Natural Language Q&A → DuckDB → Insights              │
└────────────────────────────────────────────────────────┘
""", language=None)

st.divider()

# Feature cards
col1, col2 = st.columns(2)

with col1:
    st.subheader("Feature 1: Synthetic Data Generation")
    st.markdown("""
    - Upload real patient visit data (CSV)
    - Analyze statistical features: age, gender, conditions, medications, geography
    - Generate privacy-safe synthetic data using GaussianCopula
    - Validate: compare real vs synthetic distributions
    """)
    st.page_link("pages/1_Synthetic_Generation.py", label="Go to Synthetic Generation", icon="🧬")

with col2:
    st.subheader("Feature 2: Healthcare Analytics Chat")
    st.markdown("""
    - Chat with AI about the synthetic dataset
    - Ask questions in natural language (English or Chinese)
    - AI queries real data via SQL — no hallucinated numbers
    - Get insights for regional health resource allocation
    """)
    st.page_link("pages/2_Analytics_Chat.py", label="Go to Analytics Chat", icon="💬")

st.divider()

# Status
st.header("System Status")

from config.settings import SYNTHETIC_DIR, RAW_DIR

status_col1, status_col2, status_col3 = st.columns(3)

with status_col1:
    raw_exists = RAW_DIR.exists() and any(RAW_DIR.glob("*.parquet"))
    st.metric("Raw Data Loaded", "Yes" if raw_exists else "Not yet")

with status_col2:
    synth_exists = SYNTHETIC_DIR.exists() and any(SYNTHETIC_DIR.glob("*.parquet"))
    st.metric("Synthetic Data Generated", "Yes" if synth_exists else "Not yet")

with status_col3:
    import shutil
    try:
        import requests
        resp = requests.get("http://localhost:11434/api/tags", timeout=2)
        ollama_status = "Running" if resp.status_code == 200 else "Not running"
    except Exception:
        ollama_status = "Not running"
    st.metric("Ollama (Local LLM)", ollama_status)
