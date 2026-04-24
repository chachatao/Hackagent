 > A privacy-first clinical data intelligence platform for York Region North primary care networks.
  
  ## Overview

  HealthIntel is a full-stack healthcare analytics tool that lets clinic operators
  upload raw patient CSV data, automatically clean and standardize it, anonymize
  it using a proprietary risk-stratification model (PSIM), and interrogate the
  resulting population through a multi-agent AI panel — entirely on-device, with
  no data ever transmitted to external servers.

  ---

  ## Features

  ### Tab 1 — Population Dashboard
  - Disease burden, comorbidity pairs, and regional distribution
  - Age / gender / PSIM risk-segment breakdowns across 7 York Region communities
  - AI-generated population portrait

  ### Tab 2 — Clinic Data Upload
  - CSV ingestion with automated schema validation
  - LLM-powered data quality inspection (missing fields, anomalies, date errors)
  - Medical terminology normalization to ICD-10 / RxNorm standards
  - **PSIM Stratification & Anonymization** — buckets patients by disease severity,
    shuffles demographics within each group, and adds calibrated noise (±2 yr age,
    ±7 day visit date) to prevent re-identification while preserving statistical fidelity
  - Fidelity report comparing synthetic vs. original distributions

  ### Tab 3 — AI Chat with Expert Panel
  Five specialist AI personas, each with distinct domain focus:

  | Persona | Focus |
  |---|---|
  | 👩‍⚕️ Population Health Manager | Disease burden, equity, geographic disparities |
  | 👨‍⚕️ Clinical Assistant | Diagnostic appropriateness, Ontario guidelines, care gaps |
  | 🧑‍💻 Data Analyst | Statistical patterns, trends, demographic breakdowns |
  | 👩‍🔬 Clinical Pharmacist | Drug-disease fit, polypharmacy, formulary optimization |
  | 🧑‍💼 Supply Chain Analyst | Medication availability, cost efficiency, procurement gaps |

  **Expert Panel mode** automatically routes questions to the 2–3 most relevant
  specialists, collects independent perspectives, then synthesizes a unified
  actionable response.

  ### Tab 4 — Internal Review
  Structured review and audit trail for processed datasets.

  ---

  ## Privacy & AI Architecture

  - **On-device LLM:** Powered by [Qwen](https://github.com/QwenLM/Qwen) —
    an open-source model running locally via Ollama. No data leaves the device.
  - **Medical domain knowledge** is delivered through RAG (Retrieval-Augmented
    Generation) and clinical rule mapping rather than cloud inference.
  - **PSIM** (Patient Segmentation & Integration Model) ensures no individual
    patient can be re-identified in the synthetic output.

  ---

  ## Tech Stack

  | Layer | Technology |
  |---|---|
  | Frontend | Vanilla HTML / CSS / JS (single-file SPA) |
  | Data | Pandas · NumPy |
  | AI | Anthropic Claude API · Qwen (local via Ollama) |
  | Visualization | Plotly.js · Leaflet.js |

  ---

  ## Getting Started

  ### Prerequisites
  - Python 3.10+
  - [Ollama](https://ollama.com) with `qwen2.5:7b` pulled
  - Anthropic API key

  ### Installation

  ```bash
  git clone https://github.com/your-username/healthintel.git
  cd healthintel
  pip install -r requirements.txt

  Configuration

  Create a .env file in the project root:

  ANTHROPIC_API_KEY=your_key_here

  Run

  bash start.sh

  Then open healthintel.html in your browser.

  ---
