import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Paths
PROJECT_DIR = Path(__file__).parent.parent
SYNTHEA_DATA_DIR = Path("/Users/taojiajie/Desktop/synthea_1m_fhir_3_0_May_24/output_4/csv/")
DATA_DIR = PROJECT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
SYNTHETIC_DIR = DATA_DIR / "synthetic"
KNOWLEDGE_DIR = DATA_DIR / "knowledge"
CACHE_DIR = DATA_DIR / "cache"

# Data parameters
SUBSET_SIZE = 10_000
SYNTHETIC_SIZE = 10_000
RANDOM_SEED = 42

# Local LLM (Ollama)
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL = "meditron:7b"

# Claude API (for Feature 2 — only touches synthetic data)
CLAUDE_MODEL = "claude-sonnet-4-6"
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
ANTHROPIC_BASE_URL = os.getenv("ANTHROPIC_BASE_URL", None)

# Key LOINC codes for observations filtering
KEY_LOINC_CODES = [
    "8302-2",   # Body Height
    "29463-7",  # Body Weight
    "39156-5",  # BMI
    "8480-6",   # Systolic Blood Pressure
    "8462-4",   # Diastolic Blood Pressure
    "2339-0",   # Glucose
    "2093-3",   # Total Cholesterol
]
