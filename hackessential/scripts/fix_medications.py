"""
为每个患者重新分配符合其诊断的药物组合。
- 每种病对应一个药物池（1-3种药）
- 剂量在临床合理范围内随机波动
- 完全覆盖原有药物（修正错配）
"""
import random
import pandas as pd
from pathlib import Path

random.seed(42)
DATA_PATH = Path(__file__).parent.parent / "data" / "patients_full.csv"

# ─────────────────────────────────────────────────────────────
# 药物池定义
# 格式：condition → {
#   "pool": [(drug_name, [dose_options], unit), ...],
#   "pick": (min, max)   # 从pool里随机选几种
# }
# ─────────────────────────────────────────────────────────────
MED_POOL = {

    # ══════════════════════════════════════════════
    # 1 Prevention
    # ══════════════════════════════════════════════
    "No chronic conditions":       {"pool": [], "pick": (0, 0)},
    "Preventive care visit":       {"pool": [], "pick": (0, 0)},
    "Obesity risk":                {"pool": [], "pick": (0, 0)},
    "Prediabetes": {
        "pool": [("Metformin", [500], "mg Oral Tablet")],
        "pick": (0, 1),
    },
    "Metabolic Syndrome": {
        "pool": [
            ("Metformin", [500], "mg Oral Tablet"),
            ("Atorvastatin", [10, 20], "mg Oral Tablet"),
        ],
        "pick": (0, 1),
    },

    # ══════════════════════════════════════════════
    # 2A Cardiovascular
    # ══════════════════════════════════════════════
    "Hypertension Stage 1 - Mild": {
        "pool": [
            ("Lisinopril",             [5, 10],      "mg Oral Tablet"),
            ("Amlodipine",             [2.5, 5],     "mg Oral Tablet"),
            ("Ramipril",               [2.5, 5],     "mg Oral Tablet"),
        ],
        "pick": (1, 2),
    },
    "Hypertension Stage 2 - Moderate": {
        "pool": [
            ("Lisinopril",             [10, 20],     "mg Oral Tablet"),
            ("Amlodipine",             [5, 10],      "mg Oral Tablet"),
            ("Hydrochlorothiazide",    [12.5, 25],   "mg Oral Tablet"),
            ("Losartan",               [50, 100],    "mg Oral Tablet"),
        ],
        "pick": (1, 3),
    },
    "Isolated Systolic Hypertension": {
        "pool": [
            ("Amlodipine",             [5, 10],      "mg Oral Tablet"),
            ("Indapamide",             [1.25, 2.5],  "mg Oral Tablet"),
        ],
        "pick": (1, 2),
    },
    "Atrial Fibrillation - Paroxysmal": {
        "pool": [
            ("Metoprolol",             [25, 50],     "mg Oral Tablet"),
            ("Diltiazem",              [120, 180],   "mg Oral Tablet"),
        ],
        "pick": (1, 1),
    },
    "Atrial Fibrillation - Persistent": {
        "pool": [
            ("Apixaban",               [2.5, 5],     "mg Oral Tablet"),
            ("Warfarin",               [2, 5],       "mg Oral Tablet"),
            ("Metoprolol",             [25, 50],     "mg Oral Tablet"),
        ],
        "pick": (1, 2),
    },
    "Hyperlipidemia - Managed": {
        "pool": [
            ("Atorvastatin",           [10, 20, 40], "mg Oral Tablet"),
            ("Rosuvastatin",           [5, 10],      "mg Oral Tablet"),
        ],
        "pick": (1, 1),
    },
    "Mixed Hyperlipidemia": {
        "pool": [
            ("Rosuvastatin",           [10, 20],     "mg Oral Tablet"),
            ("Fenofibrate",            [145],        "mg Oral Tablet"),
        ],
        "pick": (1, 2),
    },
    "Pure Hypercholesterolemia": {
        "pool": [
            ("Simvastatin",            [20, 40],     "mg Oral Tablet"),
            ("Ezetimibe",              [10],         "mg Oral Tablet"),
        ],
        "pick": (1, 2),
    },

    # ══════════════════════════════════════════════
    # 2A Metabolic
    # ══════════════════════════════════════════════
    "Type 2 Diabetes - Controlled": {
        "pool": [
            ("Metformin",              [500, 1000],  "mg Oral Tablet"),
            ("Sitagliptin",            [100],        "mg Oral Tablet"),
            ("Empagliflozin",          [10, 25],     "mg Oral Tablet"),
        ],
        "pick": (1, 2),
    },
    "Type 2 Diabetes - Early Stage": {
        "pool": [
            ("Metformin",              [500, 1000],  "mg Oral Tablet"),
            ("Gliclazide",             [30, 60],     "mg Oral Tablet"),
        ],
        "pick": (1, 2),
    },
    "Type 2 Diabetes - Diet Managed": {
        "pool": [
            ("Metformin",              [500],        "mg Oral Tablet"),
        ],
        "pick": (0, 1),
    },
    "Obesity BMI 30-35": {
        "pool": [
            ("Orlistat",               [120],        "mg Oral Capsule"),
        ],
        "pick": (0, 1),
    },
    "Obesity BMI 35-40": {
        "pool": [
            ("Orlistat",               [120],        "mg Oral Capsule"),
            ("Metformin",              [500, 1000],  "mg Oral Tablet"),
        ],
        "pick": (1, 2),
    },
    "Morbid Obesity BMI 40+": {
        "pool": [
            ("Orlistat",               [120],        "mg Oral Capsule"),
            ("Metformin",              [1000],       "mg Oral Tablet"),
        ],
        "pick": (1, 2),
    },
    "Hypothyroidism - Treated": {
        "pool": [
            ("Levothyroxine",          [25, 50, 75, 100], "mcg Oral Tablet"),
        ],
        "pick": (1, 1),
    },
    "Subclinical Hypothyroidism": {
        "pool": [
            ("Levothyroxine",          [25, 50],     "mcg Oral Tablet"),
        ],
        "pick": (0, 1),
    },

    # ══════════════════════════════════════════════
    # 2A Respiratory
    # ══════════════════════════════════════════════
    "Mild Persistent Asthma": {
        "pool": [
            ("Salbutamol",             [100],        "mcg Inhaler"),
            ("Budesonide",             [100, 200],   "mcg Inhaler"),
        ],
        "pick": (1, 2),
    },
    "Moderate Persistent Asthma": {
        "pool": [
            ("Budesonide",             [200, 400],   "mcg Inhaler"),
            ("Salmeterol",             [25, 50],     "mcg Inhaler"),
            ("Montelukast",            [10],         "mg Oral Tablet"),
            ("Salbutamol",             [100],        "mcg Inhaler"),
        ],
        "pick": (2, 3),
    },
    "Allergic Asthma - Controlled": {
        "pool": [
            ("Montelukast",            [10],         "mg Oral Tablet"),
            ("Budesonide",             [100],        "mcg Inhaler"),
            ("Cetirizine",             [10],         "mg Oral Tablet"),
        ],
        "pick": (1, 2),
    },
    "COPD Stage 1 - Mild": {
        "pool": [
            ("Salbutamol",             [100],        "mcg Inhaler"),
            ("Tiotropium",             [18],         "mcg Inhaler"),
        ],
        "pick": (1, 1),
    },
    "COPD Stage 2 - Moderate": {
        "pool": [
            ("Tiotropium",             [18],         "mcg Inhaler"),
            ("Salbutamol",             [100],        "mcg Inhaler"),
            ("Fluticasone/Salmeterol", [250],        "mcg Inhaler"),
        ],
        "pick": (1, 2),
    },

    # ══════════════════════════════════════════════
    # 2A Renal
    # ══════════════════════════════════════════════
    "CKD Stage 1 - Mild": {
        "pool": [
            ("Lisinopril",             [5],          "mg Oral Tablet"),
        ],
        "pick": (0, 1),
    },
    "CKD Stage 2 - Mild to Moderate": {
        "pool": [
            ("Lisinopril",             [5, 10],      "mg Oral Tablet"),
            ("Losartan",               [25, 50],     "mg Oral Tablet"),
        ],
        "pick": (1, 1),
    },

    # ══════════════════════════════════════════════
    # 2A Musculoskeletal
    # ══════════════════════════════════════════════
    "Osteoarthritis - Knee": {
        "pool": [
            ("Naproxen",               [250, 500],   "mg Oral Tablet"),
            ("Acetaminophen",          [500, 1000],  "mg Oral Tablet"),
            ("Diclofenac",             [50],         "mg Oral Tablet"),
        ],
        "pick": (1, 2),
    },
    "Osteoarthritis - Hip": {
        "pool": [
            ("Celecoxib",              [100, 200],   "mg Oral Capsule"),
            ("Naproxen",               [500],        "mg Oral Tablet"),
        ],
        "pick": (1, 1),
    },
    "Osteoarthritis - Generalized": {
        "pool": [
            ("Acetaminophen",          [500, 1000],  "mg Oral Tablet"),
            ("Naproxen",               [250, 500],   "mg Oral Tablet"),
        ],
        "pick": (1, 2),
    },
    "Osteoporosis - Post-menopausal": {
        "pool": [
            ("Alendronate",            [70],         "mg Oral Tablet"),
            ("Calcium",                [500, 600],   "mg Oral Tablet"),
            ("Vitamin D",              [1000],       "IU Oral Tablet"),
        ],
        "pick": (1, 3),
    },
    "Osteoporosis with Fracture Risk": {
        "pool": [
            ("Alendronate",            [70],         "mg Oral Tablet"),
            ("Calcium",                [500],        "mg Oral Tablet"),
            ("Vitamin D",              [1000],       "IU Oral Tablet"),
            ("Zoledronic Acid",        [5],          "mg IV Infusion"),
        ],
        "pick": (2, 3),
    },

    # ══════════════════════════════════════════════
    # 2B Mood
    # ══════════════════════════════════════════════
    "Mild Depression - Reactive": {
        "pool": [
            ("Escitalopram",           [5, 10],      "mg Oral Tablet"),
        ],
        "pick": (0, 1),
    },
    "Moderate Depression": {
        "pool": [
            ("Sertraline",             [50, 100],    "mg Oral Tablet"),
            ("Escitalopram",           [10, 20],     "mg Oral Tablet"),
            ("Fluoxetine",             [20, 40],     "mg Oral Tablet"),
        ],
        "pick": (1, 1),
    },
    "Depression - First Episode": {
        "pool": [
            ("Fluoxetine",             [10, 20],     "mg Oral Tablet"),
            ("Escitalopram",           [5, 10],      "mg Oral Tablet"),
        ],
        "pick": (1, 1),
    },
    "PTSD - Managed": {
        "pool": [
            ("Sertraline",             [50, 100],    "mg Oral Tablet"),
            ("Prazosin",               [1, 2],       "mg Oral Tablet"),
        ],
        "pick": (1, 2),
    },
    "PTSD - Subclinical": {
        "pool": [
            ("Sertraline",             [25, 50],     "mg Oral Tablet"),
        ],
        "pick": (0, 1),
    },

    # ══════════════════════════════════════════════
    # 2B Anxiety
    # ══════════════════════════════════════════════
    "Generalized Anxiety Disorder": {
        "pool": [
            ("Escitalopram",           [10, 20],     "mg Oral Tablet"),
            ("Sertraline",             [50, 100],    "mg Oral Tablet"),
            ("Buspirone",              [10, 15],     "mg Oral Tablet"),
        ],
        "pick": (1, 1),
    },
    "Generalized Anxiety Disorder - Mild": {
        "pool": [
            ("Escitalopram",           [5, 10],      "mg Oral Tablet"),
            ("Sertraline",             [25, 50],     "mg Oral Tablet"),
        ],
        "pick": (0, 1),
    },
    "Anxiety Disorder - Managed": {
        "pool": [
            ("Buspirone",              [10],         "mg Oral Tablet"),
            ("Escitalopram",           [10],         "mg Oral Tablet"),
        ],
        "pick": (1, 1),
    },
    "Panic Disorder - Managed": {
        "pool": [
            ("Escitalopram",           [10, 20],     "mg Oral Tablet"),
            ("Clonazepam",             [0.25, 0.5],  "mg Oral Tablet"),
            ("Sertraline",             [50, 100],    "mg Oral Tablet"),
        ],
        "pick": (1, 2),
    },
    "Panic Disorder with Agoraphobia": {
        "pool": [
            ("Escitalopram",           [20],         "mg Oral Tablet"),
            ("Clonazepam",             [0.5],        "mg Oral Tablet"),
        ],
        "pick": (1, 2),
    },
    "Social Anxiety Disorder - Moderate": {
        "pool": [
            ("Sertraline",             [50, 100],    "mg Oral Tablet"),
            ("Propranolol",            [10, 20],     "mg Oral Tablet"),
        ],
        "pick": (1, 1),
    },
    "Social Anxiety Disorder - Mild": {
        "pool": [
            ("Sertraline",             [25, 50],     "mg Oral Tablet"),
        ],
        "pick": (0, 1),
    },
    "Obsessive-Compulsive Disorder": {
        "pool": [
            ("Fluoxetine",             [40, 60],     "mg Oral Tablet"),
            ("Sertraline",             [100, 200],   "mg Oral Tablet"),
        ],
        "pick": (1, 1),
    },
    "OCD - Moderate Severity": {
        "pool": [
            ("Sertraline",             [100, 150],   "mg Oral Tablet"),
            ("Clomipramine",           [25, 50],     "mg Oral Tablet"),
        ],
        "pick": (1, 1),
    },

    # ══════════════════════════════════════════════
    # 3A Cardiovascular
    # ══════════════════════════════════════════════
    "Stable Coronary Artery Disease": {
        "pool": [
            ("Aspirin",                [81],         "mg Oral Tablet"),
            ("Atorvastatin",           [40, 80],     "mg Oral Tablet"),
            ("Metoprolol",             [25, 50],     "mg Oral Tablet"),
            ("Lisinopril",             [5, 10],      "mg Oral Tablet"),
        ],
        "pick": (2, 3),
    },
    "Coronary Artery Disease with Angina": {
        "pool": [
            ("Aspirin",                [81],         "mg Oral Tablet"),
            ("Atorvastatin",           [80],         "mg Oral Tablet"),
            ("Nitroglycerin",          [0.4],        "mg Sublingual Tablet"),
            ("Isosorbide Mononitrate", [30, 60],     "mg Oral Tablet"),
            ("Metoprolol",             [50, 100],    "mg Oral Tablet"),
        ],
        "pick": (2, 3),
    },
    "Heart Failure HFrEF - Stage C": {
        "pool": [
            ("Furosemide",             [20, 40],     "mg Oral Tablet"),
            ("Lisinopril",             [5, 10],      "mg Oral Tablet"),
            ("Carvedilol",             [3.125, 6.25],"mg Oral Tablet"),
            ("Spironolactone",         [25],         "mg Oral Tablet"),
        ],
        "pick": (2, 4),
    },
    "Congestive Heart Failure - Stable": {
        "pool": [
            ("Furosemide",             [20, 40],     "mg Oral Tablet"),
            ("Lisinopril",             [5, 10],      "mg Oral Tablet"),
            ("Carvedilol",             [6.25, 12.5], "mg Oral Tablet"),
        ],
        "pick": (2, 3),
    },

    # ══════════════════════════════════════════════
    # 3A Cancer
    # ══════════════════════════════════════════════
    "Breast Cancer": {
        "pool": [
            ("Tamoxifen",              [20],         "mg Oral Tablet"),
            ("Anastrozole",            [1],          "mg Oral Tablet"),
            ("Letrozole",              [2.5],        "mg Oral Tablet"),
        ],
        "pick": (1, 1),
    },
    "Metastatic Breast Cancer": {
        "pool": [
            ("Letrozole",              [2.5],        "mg Oral Tablet"),
            ("Morphine",               [5, 10],      "mg Oral Tablet"),
            ("Dexamethasone",          [4],          "mg Oral Tablet"),
        ],
        "pick": (1, 2),
    },
    "Colon Cancer": {
        "pool": [
            ("Capecitabine",           [500, 1500],  "mg Oral Tablet"),
        ],
        "pick": (1, 1),
    },
    "Metastatic Colon Cancer": {
        "pool": [
            ("Capecitabine",           [1500],       "mg Oral Tablet"),
            ("Morphine",               [10],         "mg Oral Tablet"),
            ("Dexamethasone",          [4],          "mg Oral Tablet"),
        ],
        "pick": (2, 3),
    },
    "Prostate Cancer": {
        "pool": [
            ("Bicalutamide",           [50],         "mg Oral Tablet"),
            ("Leuprolide Acetate",     [7.5],        "mg Injection"),
        ],
        "pick": (1, 2),
    },
    "Lung Cancer early stage": {
        "pool": [
            ("Erlotinib",              [100, 150],   "mg Oral Tablet"),
            ("Osimertinib",            [80],         "mg Oral Tablet"),
        ],
        "pick": (1, 1),
    },
    "Lymphoma": {
        "pool": [
            ("Prednisone",             [50],         "mg Oral Tablet"),
            ("Rituximab",              [375],        "mg/m2 IV Infusion"),
        ],
        "pick": (1, 2),
    },

    # ══════════════════════════════════════════════
    # 3A Neurological
    # ══════════════════════════════════════════════
    "Alzheimer's Disease": {
        "pool": [
            ("Donepezil",              [5, 10],      "mg Oral Tablet"),
            ("Memantine",              [10, 20],     "mg Oral Tablet"),
        ],
        "pick": (1, 2),
    },
    "Parkinson's Disease": {
        "pool": [
            ("Levodopa/Carbidopa",     [100, 250],   "mg Oral Tablet"),
            ("Pramipexole",            [0.5, 1],     "mg Oral Tablet"),
            ("Rasagiline",             [1],          "mg Oral Tablet"),
        ],
        "pick": (1, 2),
    },
    "Stroke": {
        "pool": [
            ("Aspirin",                [81, 325],    "mg Oral Tablet"),
            ("Clopidogrel",            [75],         "mg Oral Tablet"),
            ("Atorvastatin",           [40, 80],     "mg Oral Tablet"),
            ("Lisinopril",             [5, 10],      "mg Oral Tablet"),
        ],
        "pick": (2, 3),
    },
    "Multiple Sclerosis": {
        "pool": [
            ("Interferon Beta-1a",     [30],         "mcg Injection"),
            ("Dimethyl Fumarate",      [240],        "mg Oral Capsule"),
        ],
        "pick": (1, 1),
    },
    "Epilepsy": {
        "pool": [
            ("Levetiracetam",          [500, 1000],  "mg Oral Tablet"),
            ("Lamotrigine",            [100, 200],   "mg Oral Tablet"),
            ("Valproate",              [500],        "mg Oral Tablet"),
        ],
        "pick": (1, 1),
    },

    # ══════════════════════════════════════════════
    # 3B Mood
    # ══════════════════════════════════════════════
    "Major Depressive Disorder - Recurrent": {
        "pool": [
            ("Venlafaxine",            [75, 150],    "mg Oral Tablet"),
            ("Mirtazapine",            [15, 30],     "mg Oral Tablet"),
            ("Bupropion",              [150, 300],   "mg Oral Tablet"),
        ],
        "pick": (1, 2),
    },
    "Major Depressive Disorder - Severe": {
        "pool": [
            ("Venlafaxine",            [150, 225],   "mg Oral Tablet"),
            ("Mirtazapine",            [30, 45],     "mg Oral Tablet"),
            ("Quetiapine",             [25, 50],     "mg Oral Tablet"),
        ],
        "pick": (1, 2),
    },
    "Bipolar Disorder Type 1": {
        "pool": [
            ("Lithium",                [300, 600],   "mg Oral Tablet"),
            ("Valproate",              [500, 1000],  "mg Oral Tablet"),
            ("Quetiapine",             [100, 200],   "mg Oral Tablet"),
        ],
        "pick": (1, 2),
    },
    "Bipolar Disorder Type 2": {
        "pool": [
            ("Lamotrigine",            [100, 200],   "mg Oral Tablet"),
            ("Quetiapine",             [50, 100],    "mg Oral Tablet"),
        ],
        "pick": (1, 2),
    },

    # ══════════════════════════════════════════════
    # 4 Palliative
    # ══════════════════════════════════════════════
    "Lung Cancer": {
        "pool": [
            ("Morphine",               [5, 10, 20],  "mg Oral Tablet"),
            ("Ondansetron",            [4, 8],       "mg Oral Tablet"),
            ("Dexamethasone",          [4, 8],       "mg Oral Tablet"),
            ("Lorazepam",              [0.5, 1],     "mg Oral Tablet"),
        ],
        "pick": (2, 3),
    },
    "End-stage Heart Failure": {
        "pool": [
            ("Furosemide",             [40, 80],     "mg Oral Tablet"),
            ("Morphine",               [2.5, 5],     "mg Oral Solution"),
            ("Spironolactone",         [25, 50],     "mg Oral Tablet"),
            ("Digoxin",                [0.125, 0.25],"mg Oral Tablet"),
        ],
        "pick": (2, 3),
    },
    "End-stage Renal Disease": {
        "pool": [
            ("Furosemide",             [80, 160],    "mg Oral Tablet"),
            ("Calcium Acetate",        [667],        "mg Oral Tablet"),
            ("Erythropoietin",         [4000],       "IU Injection"),
        ],
        "pick": (2, 3),
    },
    "Advanced Alzheimer's Disease": {
        "pool": [
            ("Donepezil",              [10],         "mg Oral Tablet"),
            ("Memantine",              [20],         "mg Oral Tablet"),
            ("Lorazepam",              [0.5, 1],     "mg Oral Tablet"),
            ("Haloperidol",            [0.5, 1],     "mg Oral Tablet"),
        ],
        "pick": (2, 3),
    },
}


def assign_medications(condition: str) -> str:
    profile = MED_POOL.get(condition)
    if not profile or not profile["pool"]:
        return "None"

    pool = profile["pool"]
    min_pick, max_pick = profile["pick"]
    if min_pick == 0 and max_pick == 0:
        return "None"

    n = random.randint(min_pick, min(max_pick, len(pool)))
    if n == 0:
        return "None"

    chosen = random.sample(pool, n)
    parts = []
    for drug, doses, unit in chosen:
        dose = random.choice(doses)
        parts.append(f"{drug} {dose}{unit}")

    return ", ".join(parts)


def main():
    print("读取数据...")
    df = pd.read_csv(DATA_PATH)
    print(f"  总行数: {len(df)}")

    unmapped = set()
    fixed = 0

    print("\n重新分配药物...")
    for i, row in df.iterrows():
        cond = str(row["condition"]).strip()
        if cond in MED_POOL:
            df.at[i, "medication"] = assign_medications(cond)
            fixed += 1
        else:
            unmapped.add(cond)

    print(f"  已处理: {fixed} 条")
    if unmapped:
        print(f"  未覆盖条件（{len(unmapped)} 种）:")
        for c in sorted(unmapped):
            count = (df["condition"] == c).sum()
            print(f"    {c}: {count}人")

    df.to_csv(DATA_PATH, index=False)
    print(f"\n保存至: {DATA_PATH}")

    # 展示样本
    print("\n=== 药物分配样本 ===")
    examples = [
        "Hypertension Stage 2 - Moderate",
        "Type 2 Diabetes - Controlled",
        "Heart Failure HFrEF - Stage C",
        "Stable Coronary Artery Disease",
        "Major Depressive Disorder - Recurrent",
        "Bipolar Disorder Type 1",
        "Lung Cancer",
        "COPD Stage 2 - Moderate",
    ]
    for cond in examples:
        sample = df[df["condition"] == cond]["medication"].head(3).tolist()
        print(f"\n{cond}:")
        for s in sample:
            print(f"  → {s}")


if __name__ == "__main__":
    main()
