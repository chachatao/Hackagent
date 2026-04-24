"""
backend/canon.py

Canonical term lists for HealthIntel.
Used by llm_normalize to constrain output to known-good terms,
and by generate_demo_csv.py as the ground-truth vocabulary.
"""

CANONICAL_CONDITIONS: list[str] = [
    # ── Segment 1: Healthy / Preventive ──────────────────────────
    "No chronic conditions",
    "Preventive care visit",

    # ── Segment 2A: Physical Early ────────────────────────────────
    "Essential hypertension",
    "Type 2 diabetes mellitus",
    "Obesity",
    "Hypothyroidism",
    "Asthma",
    "COPD",
    "Osteoarthritis",
    "Osteoporosis",
    "Hyperlipidemia",
    "Atrial fibrillation",
    "CKD stage 2",
    "Prediabetes",
    "Metabolic syndrome",

    # ── Segment 2B: Mental Early ──────────────────────────────────
    "Generalized anxiety disorder",
    "Depression",
    "PTSD",
    "Panic disorder",
    "Social anxiety disorder",
    "OCD",

    # ── Segment 3A: Physical Advanced ────────────────────────────
    "Heart failure with reduced ejection fraction",
    "Coronary artery disease",
    "Stroke",
    "Alzheimer's disease",
    "Parkinson's disease",
    "Multiple sclerosis",
    "Epilepsy",
    "CKD stage 3",
    "Breast cancer stage II",
    "Colon cancer stage II",
    "Prostate cancer",

    # ── Segment 3B: Mental Advanced ───────────────────────────────
    "Major depressive disorder",
    "Bipolar disorder",

    # ── Segment 4: Palliative ─────────────────────────────────────
    "Lung cancer",
    "Metastatic breast cancer",
    "End-stage renal disease",
    "Advanced Alzheimer's disease",
]

CANONICAL_MEDICATIONS: list[str] = [
    "None",
    # Cardiovascular
    "Amlodipine 5mg",
    "Lisinopril 10mg",
    "Metoprolol 25mg",
    "Atorvastatin 20mg",
    "Apixaban 5mg",
    "Aspirin 81mg",
    "Clopidogrel 75mg",
    "Furosemide 40mg",
    "Carvedilol 6.25mg",
    "Bisoprolol 5mg",
    # Metabolic
    "Metformin 500mg",
    "Empagliflozin 10mg",
    "Levothyroxine 50mcg",
    "Orlistat 120mg",
    # Respiratory
    "Salbutamol inhaler",
    "Fluticasone inhaler",
    "Tiotropium inhaler",
    # Musculoskeletal
    "Ibuprofen 400mg",
    "Naproxen 250mg",
    "Alendronate 70mg",
    # Mental health
    "Sertraline 50mg",
    "Escitalopram 10mg",
    "Fluoxetine 20mg",
    "Clonazepam 0.5mg",
    "Venlafaxine 75mg",
    "Duloxetine 60mg",
    "Mirtazapine 15mg",
    "Quetiapine 50mg",
    "Lithium 300mg",
    "Valproate 500mg",
    # Neurological
    "Levetiracetam 500mg",
    "Donepezil 10mg",
    "Levodopa 100mg",
    "Interferon beta-1a",
    # Cancer
    "Tamoxifen 20mg",
    "Letrozole 2.5mg",
    "Capecitabine 500mg",
    "Leuprolide 7.5mg",
    # Palliative
    "Morphine 10mg",
    "Dexamethasone 4mg",
    "Ondansetron 4mg",
]

CANONICAL_GENDERS: list[str] = ["Male", "Female"]

CANONICAL_CITIES: list[str] = [
    "Newmarket",
    "Aurora",
    "East Gwillimbury",
    "Bradford West Gwillimbury",
    "Barrie",
    "Whitchurch-Stouffville",
    "Georgina",
]

# Known non-standard → canonical mappings (informs the LLM prompt)
KNOWN_VARIANTS: dict[str, str] = {
    # Condition abbreviations
    "HTN":                              "Essential hypertension",
    "HBP":                              "Essential hypertension",
    "high blood pressure":              "Essential hypertension",
    "hypertension NOS":                 "Essential hypertension",
    "T2DM":                             "Type 2 diabetes mellitus",
    "DM2":                              "Type 2 diabetes mellitus",
    "Type 2 diabetes":                  "Type 2 diabetes mellitus",
    "diabetes mellitus type 2":         "Type 2 diabetes mellitus",
    "GAD":                              "Generalized anxiety disorder",
    "anxiety NOS":                      "Generalized anxiety disorder",
    "MDD":                              "Major depressive disorder",
    "major depression":                 "Major depressive disorder",
    "recurrent depressive disorder":    "Major depressive disorder",
    "CHF":                              "Heart failure with reduced ejection fraction",
    "congestive heart failure":         "Heart failure with reduced ejection fraction",
    "heart failure NOS":                "Heart failure with reduced ejection fraction",
    "HLD":                              "Hyperlipidemia",
    "hypercholesterolemia":             "Hyperlipidemia",
    "dyslipidemia":                     "Hyperlipidemia",
    "AF":                               "Atrial fibrillation",
    "AFib":                             "Atrial fibrillation",
    "a-fib":                            "Atrial fibrillation",
    "OA":                               "Osteoarthritis",
    "degenerative joint disease":       "Osteoarthritis",
    "Chronic obstructive pulmonary disease": "COPD",
    "emphysema":                        "COPD",
    "bipolar affective disorder":       "Bipolar disorder",
    "manic depression":                 "Bipolar disorder",
    "clinical depression":              "Depression",
    "depressive disorder NOS":          "Depression",
    "OSA":                              "Obstructive sleep apnoea",
    # Medication brand names
    "Lipitor":                          "Atorvastatin 20mg",
    "lipitor 20mg":                     "Atorvastatin 20mg",
    "atorvastatin":                     "Atorvastatin 20mg",
    "Zoloft":                           "Sertraline 50mg",
    "zoloft 50mg":                      "Sertraline 50mg",
    "sertraline":                       "Sertraline 50mg",
    "Glucophage":                       "Metformin 500mg",
    "metformin":                        "Metformin 500mg",
    "metformin 500":                    "Metformin 500mg",
    "Lasix":                            "Furosemide 40mg",
    "lasix 40mg":                       "Furosemide 40mg",
    "furosemide":                       "Furosemide 40mg",
    "Prozac":                           "Fluoxetine 20mg",
    "prozac 20mg":                      "Fluoxetine 20mg",
    "fluoxetine":                       "Fluoxetine 20mg",
    "Lexapro":                          "Escitalopram 10mg",
    "lexapro 10mg":                     "Escitalopram 10mg",
    "escitalopram":                     "Escitalopram 10mg",
    "lisinopril":                       "Lisinopril 10mg",
    "prinivil 10mg":                    "Lisinopril 10mg",
    "amlodipine":                       "Amlodipine 5mg",
    "norvasc 5mg":                      "Amlodipine 5mg",
    "Ventolin":                         "Salbutamol inhaler",
    "albuterol inhaler":                "Salbutamol inhaler",
}
