"""
Medical term normalizer: uses local biomedical embeddings + ChromaDB
for RAG-based normalization of clinical terminology.

When Ollama is available with a medical model, uses it for disambiguation.
Falls back to pure vector similarity when Ollama is not running.

100% local — no data leaves the device.
"""
import json
import hashlib
from pathlib import Path

import chromadb
import requests
from sentence_transformers import SentenceTransformer

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config.settings import KNOWLEDGE_DIR, CACHE_DIR, OLLAMA_BASE_URL, OLLAMA_MODEL


# --- SNOMED CT Knowledge Base Builder ---

# A curated subset of common SNOMED CT concepts for the demo.
# In production, this would be loaded from the full UMLS Metathesaurus.
SNOMED_COMMON_TERMS = {
    # Cardiovascular
    "38341003": "Hypertension",
    "44054006": "Type 2 diabetes mellitus",
    "73211009": "Diabetes mellitus",
    "53741008": "Coronary arteriosclerosis",
    "22298006": "Myocardial infarction",
    "49436004": "Atrial fibrillation",
    "84114007": "Heart failure",
    "429007001": "History of cardiac arrest",
    "399211009": "History of myocardial infarction",
    "59621000": "Essential hypertension",
    # Respiratory
    "10509002": "Acute bronchitis",
    "195662009": "Acute viral pharyngitis",
    "444814009": "Viral sinusitis",
    "162864005": "Body mass index 30+ - loss of breath",
    "233604007": "Pneumonia",
    "13645005": "Chronic obstructive pulmonary disease",
    "266361008": "Non-allergic asthma",
    "427295004": "Allergic asthma",
    "195967001": "Asthma",
    # Metabolic / Endocrine
    "237602007": "Metabolic syndrome",
    "44054006": "Type 2 diabetes mellitus",
    "46635009": "Type 1 diabetes mellitus",
    "190905008": "Hyperlipidemia",
    "267432004": "Pure hypercholesterolemia",
    "271737000": "Anemia",
    "40930008": "Hypothyroidism",
    "14304000": "Disorder of thyroid gland",
    # Mental health
    "36971009": "Sinusitis",
    "370143000": "Major depressive disorder",
    "35489007": "Depressive disorder",
    "87512008": "Mild depression",
    "197480006": "Anxiety disorder",
    "69479009": "Allergic rhinitis",
    "386661006": "Fever",
    "301011002": "Escherichia coli urinary tract infection",
    "431855005": "Chronic kidney disease stage 1",
    "431856006": "Chronic kidney disease stage 2",
    "433144002": "Chronic kidney disease stage 3",
    "431857002": "Chronic kidney disease stage 4",
    # Musculoskeletal
    "239873007": "Osteoarthritis",
    "16114001": "Fracture of ankle",
    "33737001": "Fracture of rib",
    "263102004": "Fracture subluxation of wrist",
    "125605004": "Fracture of bone",
    "64859006": "Osteoporosis",
    "202855006": "Lateral epicondylitis",
    "444470001": "Injury of tendon of rotator cuff",
    # Pediatric
    "431855005": "Chronic kidney disease",
    "65363002": "Otitis media",
    "43878008": "Streptococcal sore throat",
    "39848009": "Whiplash injury to neck",
    "283385000": "Laceration of hand",
    "40055000": "Chronic sinusitis",
    "68496003": "Polyp of colon",
    "275272006": "Brain damage from anoxia",
    # Cancer
    "254837009": "Malignant neoplasm of breast",
    "363406005": "Malignant tumor of colon",
    "94260004": "Secondary malignant neoplasm of colon",
    "126906006": "Neoplasm of prostate",
    "254632001": "Small cell carcinoma of lung",
    "162573006": "Suspected lung cancer",
    # Common / General
    "444814009": "Viral sinusitis",
    "36955009": "Loss of taste",
    "68235000": "Nasal congestion",
    "49727002": "Cough",
    "267036007": "Dyspnea",
    "25064002": "Headache",
    "271807003": "Eruption of skin",
    "403190006": "First degree burn",
    "110030002": "Concussion with no loss of consciousness",
    "55822004": "Hyperlipidemia",
    "398254007": "Pre-eclampsia",
    "72892002": "Normal pregnancy",
    "15777000": "Prediabetes",
    "26929004": "Alzheimer's disease",
    "230690007": "Cerebrovascular accident",
    "68566005": "Urinary tract infection",
    "47693006": "Rupture of appendix",
    "75498004": "Acute bacterial sinusitis",
    # Common medications mapped as conditions they treat
}

# Common medication names for normalization
MEDICATION_TERMS = {
    "metformin": "Metformin",
    "lisinopril": "Lisinopril",
    "amlodipine": "Amlodipine",
    "atorvastatin": "Atorvastatin",
    "simvastatin": "Simvastatin",
    "omeprazole": "Omeprazole",
    "amoxicillin": "Amoxicillin",
    "hydrochlorothiazide": "Hydrochlorothiazide",
    "losartan": "Losartan",
    "gabapentin": "Gabapentin",
    "acetaminophen": "Acetaminophen",
    "ibuprofen": "Ibuprofen",
    "aspirin": "Aspirin",
    "prednisone": "Prednisone",
    "albuterol": "Albuterol",
    "insulin": "Insulin",
    "levothyroxine": "Levothyroxine",
    "warfarin": "Warfarin",
    "clopidogrel": "Clopidogrel",
    "furosemide": "Furosemide",
    "dextromethorphan": "Dextromethorphan",
    "penicillin": "Penicillin V",
    "cephalexin": "Cephalexin",
    "azithromycin": "Azithromycin",
    "naproxen": "Naproxen",
}


class MedicalNormalizer:
    def __init__(self):
        self._embedding_model = None
        self._chroma_client = None
        self._condition_collection = None
        self._cache = {}
        self._cache_path = CACHE_DIR / "normalization_cache.json"
        self._load_cache()

    @property
    def embedding_model(self):
        if self._embedding_model is None:
            print("Loading embedding model (first time may download ~100MB)...")
            self._embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
        return self._embedding_model

    @property
    def chroma_client(self):
        if self._chroma_client is None:
            persist_dir = str(KNOWLEDGE_DIR / "chroma_db")
            Path(persist_dir).mkdir(parents=True, exist_ok=True)
            self._chroma_client = chromadb.PersistentClient(path=persist_dir)
        return self._chroma_client

    def _load_cache(self):
        """Load normalization cache from disk."""
        if self._cache_path.exists():
            with open(self._cache_path) as f:
                self._cache = json.load(f)

    def _save_cache(self):
        """Persist normalization cache to disk."""
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._cache_path, "w") as f:
            json.dump(self._cache, f, indent=2)

    def build_knowledge_base(self):
        """Build or load the SNOMED CT ChromaDB collection."""
        try:
            collection = self.chroma_client.get_collection("snomed_conditions")
            print(f"Knowledge base loaded: {collection.count()} terms")
            self._condition_collection = collection
            return
        except Exception:
            pass

        print("Building medical knowledge base...")
        collection = self.chroma_client.create_collection(
            name="snomed_conditions",
            metadata={"hnsw:space": "cosine"},
        )

        # Add SNOMED CT terms
        ids = []
        documents = []
        metadatas = []
        for code, name in SNOMED_COMMON_TERMS.items():
            ids.append(f"snomed_{code}")
            documents.append(name)
            metadatas.append({"code": code, "source": "snomed_ct"})

        # Add medication terms
        for key, name in MEDICATION_TERMS.items():
            ids.append(f"med_{key}")
            documents.append(name)
            metadatas.append({"code": key, "source": "medication"})

        collection.add(ids=ids, documents=documents, metadatas=metadatas)
        self._condition_collection = collection
        print(f"Knowledge base built: {collection.count()} terms indexed")

    def _query_ollama(self, prompt: str) -> str | None:
        """Query local Ollama model. Returns None if Ollama is not available."""
        try:
            resp = requests.post(
                f"{OLLAMA_BASE_URL}/api/generate",
                json={
                    "model": OLLAMA_MODEL,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": 0.1, "num_predict": 100},
                },
                timeout=30,
            )
            if resp.status_code == 200:
                return resp.json().get("response", "").strip()
        except (requests.ConnectionError, requests.Timeout):
            return None
        return None

    def normalize_term(self, raw_term: str, term_type: str = "condition") -> dict:
        """Normalize a single clinical term.

        Returns: {"original": str, "normalized": str, "code": str, "confidence": float}
        """
        # Check cache
        cache_key = f"{term_type}:{raw_term}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        if self._condition_collection is None:
            self.build_knowledge_base()

        # RAG retrieval: find top-5 candidates
        results = self._condition_collection.query(
            query_texts=[raw_term],
            n_results=5,
        )

        candidates = results["documents"][0]
        distances = results["distances"][0]
        metadatas = results["metadatas"][0]

        # Cosine distance → similarity (ChromaDB returns distance, lower = more similar)
        best_similarity = 1 - distances[0]
        best_candidate = candidates[0]
        best_code = metadatas[0].get("code", "")

        # Try Ollama for disambiguation if available and similarity is ambiguous
        if 0.5 < best_similarity < 0.9:
            candidate_list = "\n".join(
                f"  {i+1}. {c} (code: {m.get('code', 'N/A')})"
                for i, (c, m) in enumerate(zip(candidates[:5], metadatas[:5]))
            )
            prompt = (
                f'The clinical record contains the term: "{raw_term}"\n'
                f"Which of these standard medical concepts is the best match?\n"
                f"{candidate_list}\n"
                f"Reply with ONLY the number (1-5) of the best match."
            )
            llm_response = self._query_ollama(prompt)
            if llm_response:
                try:
                    idx = int(llm_response.strip().split()[0]) - 1
                    if 0 <= idx < len(candidates):
                        best_candidate = candidates[idx]
                        best_code = metadatas[idx].get("code", "")
                        best_similarity = max(best_similarity, 0.85)
                except (ValueError, IndexError):
                    pass

        result = {
            "original": raw_term,
            "normalized": best_candidate if best_similarity > 0.5 else raw_term,
            "code": best_code if best_similarity > 0.5 else "",
            "confidence": round(best_similarity, 3),
        }

        self._cache[cache_key] = result
        return result

    def normalize_series(self, series, term_type: str = "condition") -> tuple[list, list, list]:
        """Normalize a pandas Series of clinical terms.

        Returns: (normalized_names, standard_codes, confidences)
        """
        unique_terms = series.dropna().unique()
        print(f"Normalizing {len(unique_terms)} unique {term_type} terms...")

        # Normalize each unique term once
        mapping = {}
        for term in unique_terms:
            mapping[term] = self.normalize_term(str(term), term_type)

        # Save cache after batch
        self._save_cache()

        # Apply mapping to full series
        normalized = series.map(lambda x: mapping.get(x, {}).get("normalized", x) if pd.notna(x) else x)
        codes = series.map(lambda x: mapping.get(x, {}).get("code", "") if pd.notna(x) else "")
        confidences = series.map(lambda x: mapping.get(x, {}).get("confidence", 0) if pd.notna(x) else 0)

        high_conf = sum(1 for t in unique_terms if mapping[t]["confidence"] > 0.75)
        print(f"  {high_conf}/{len(unique_terms)} terms matched with high confidence (>0.75)")

        return normalized.tolist(), codes.tolist(), confidences.tolist()


# Module-level singleton
import pandas as pd
_normalizer = None

def get_normalizer() -> MedicalNormalizer:
    global _normalizer
    if _normalizer is None:
        _normalizer = MedicalNormalizer()
        _normalizer.build_knowledge_base()
    return _normalizer
