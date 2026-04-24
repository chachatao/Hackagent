"""
把 patients_full.csv 里的 general 疾病名称替换成
带 PHM 阶段信息的具体版本，并同步更新对应药物。
"""
import random
import pandas as pd
from pathlib import Path

random.seed(42)

DATA_PATH = Path(__file__).parent.parent / "data" / "patients_full.csv"

# ─────────────────────────────────────────────────────────────
# 替换规则：old_condition → [(new_condition, medication, weight), ...]
# weight 控制分配比例
# ─────────────────────────────────────────────────────────────
REFINEMENT = {

    # ── 2A Cardiovascular ─────────────────────────────────────
    "Hypertension": [
        ("Hypertension Stage 1 - Mild",           "Lisinopril 5mg Oral Tablet",              40),
        ("Hypertension Stage 2 - Moderate",        "Lisinopril 10mg Oral Tablet",             40),
        ("Isolated Systolic Hypertension",         "Amlodipine 5mg Oral Tablet",              20),
    ],
    "Atrial Fibrillation": [
        ("Atrial Fibrillation - Paroxysmal",      "Metoprolol 25mg Oral Tablet",             50),
        ("Atrial Fibrillation - Persistent",      "Warfarin 5mg Oral Tablet",                50),
    ],
    "Hyperlipidemia": [
        ("Hyperlipidemia - Managed",              "Atorvastatin 10mg Oral Tablet",           50),
        ("Mixed Hyperlipidemia",                  "Rosuvastatin 10mg Oral Tablet",           30),
        ("Pure Hypercholesterolemia",             "Simvastatin 20mg Oral Tablet",            20),
    ],

    # ── 2A Metabolic ──────────────────────────────────────────
    "Type 2 Diabetes": [
        ("Type 2 Diabetes - Controlled",         "Metformin 500mg Oral Tablet",             50),
        ("Type 2 Diabetes - Diet Managed",       "None",                                    20),
        ("Type 2 Diabetes - Early Stage",        "Metformin 1000mg Oral Tablet",            30),
    ],
    "Obesity": [
        ("Obesity BMI 30-35",                    "None",                                    50),
        ("Obesity BMI 35-40",                    "Orlistat 120mg Oral Capsule",             30),
        ("Morbid Obesity BMI 40+",               "Orlistat 120mg Oral Capsule",             20),
    ],
    "Hypothyroidism": [
        ("Hypothyroidism - Treated",             "Levothyroxine 50mcg Oral Tablet",         60),
        ("Subclinical Hypothyroidism",           "Levothyroxine 25mcg Oral Tablet",         40),
    ],

    # ── 2A Respiratory ────────────────────────────────────────
    "Asthma": [
        ("Mild Persistent Asthma",               "Salbutamol 100mcg Inhaler",               40),
        ("Moderate Persistent Asthma",           "Budesonide 200mcg Inhaler",               40),
        ("Allergic Asthma - Controlled",         "Montelukast 10mg Oral Tablet",            20),
    ],
    "COPD": [
        ("COPD Stage 2 - Moderate",              "Salbutamol 100mcg Inhaler",               50),
        ("COPD Stage 1 - Mild",                  "Tiotropium 18mcg Inhaler",                50),
    ],

    # ── 2A Renal ──────────────────────────────────────────────
    "Chronic Kidney Disease": [
        ("CKD Stage 1 - Mild",                   "None",                                    40),
        ("CKD Stage 2 - Mild to Moderate",       "Lisinopril 5mg Oral Tablet",              60),
    ],

    # ── 2A Musculoskeletal ────────────────────────────────────
    "Osteoarthritis": [
        ("Osteoarthritis - Knee",                "Naproxen 500mg Oral Tablet",              50),
        ("Osteoarthritis - Hip",                 "Celecoxib 200mg Oral Capsule",            30),
        ("Osteoarthritis - Generalized",         "Acetaminophen 500mg Oral Tablet",         20),
    ],
    "Osteoporosis": [
        ("Osteoporosis - Post-menopausal",       "Alendronate 70mg Oral Tablet",            60),
        ("Osteoporosis with Fracture Risk",      "Calcium 500mg Oral Tablet",               40),
    ],

    # ── 2B Mood ───────────────────────────────────────────────
    "Depression": [
        ("Mild Depression - Reactive",           "Escitalopram 5mg Oral Tablet",            40),
        ("Moderate Depression",                  "Sertraline 50mg Oral Tablet",             40),
        ("Depression - First Episode",           "Fluoxetine 20mg Oral Tablet",             20),
    ],
    "PTSD": [
        ("PTSD - Managed",                       "Sertraline 50mg Oral Tablet",             60),
        ("PTSD - Subclinical",                   "None",                                    40),
    ],

    # ── 2B Anxiety ────────────────────────────────────────────
    "Anxiety Disorder": [
        ("Generalized Anxiety Disorder",         "Escitalopram 10mg Oral Tablet",           40),
        ("Generalized Anxiety Disorder - Mild",  "Sertraline 25mg Oral Tablet",             40),
        ("Anxiety Disorder - Managed",           "Buspirone 10mg Oral Tablet",              20),
    ],
    "Panic Disorder": [
        ("Panic Disorder - Managed",             "Clonazepam 0.5mg Oral Tablet",            50),
        ("Panic Disorder with Agoraphobia",      "Escitalopram 10mg Oral Tablet",           50),
    ],
    "Social Anxiety Disorder": [
        ("Social Anxiety Disorder - Moderate",   "Sertraline 50mg Oral Tablet",             60),
        ("Social Anxiety Disorder - Mild",       "None",                                    40),
    ],
    "OCD": [
        ("Obsessive-Compulsive Disorder",        "Fluoxetine 40mg Oral Tablet",             60),
        ("OCD - Moderate Severity",              "Sertraline 100mg Oral Tablet",            40),
    ],

    # ── 3A Cardiovascular ─────────────────────────────────────
    "Coronary Artery Disease": [
        ("Stable Coronary Artery Disease",       "Aspirin 81mg + Atorvastatin 40mg",        50),
        ("Coronary Artery Disease with Angina",  "Nitroglycerin 0.4mg Sublingual",          50),
    ],
    "Heart Failure": [
        ("Heart Failure HFrEF - Stage C",        "Furosemide 40mg Oral Tablet",             50),
        ("Congestive Heart Failure - Stable",    "Lisinopril 10mg + Furosemide 20mg",       50),
    ],

    # ── 3B Mood ───────────────────────────────────────────────
    "Major Depressive Disorder": [
        ("Major Depressive Disorder - Recurrent", "Venlafaxine 75mg Oral Tablet",           50),
        ("Major Depressive Disorder - Severe",   "Mirtazapine 15mg Oral Tablet",            50),
    ],
    "Bipolar Disorder": [
        ("Bipolar Disorder Type 1",              "Lithium 300mg Oral Tablet",               50),
        ("Bipolar Disorder Type 2",              "Lamotrigine 100mg Oral Tablet",           50),
    ],
}


def refine_row(row):
    cond = str(row["condition"]).strip()
    if cond not in REFINEMENT:
        return row

    options = REFINEMENT[cond]
    conditions = [o[0] for o in options]
    medications = [o[1] for o in options]
    weights = [o[2] for o in options]

    chosen = random.choices(range(len(options)), weights=weights)[0]
    row = row.copy()
    row["condition"] = conditions[chosen]
    # 只在原来药物是 none/null 时替换，否则保留原药
    if str(row["medication"]).strip().lower() in ("none", "nan", ""):
        row["medication"] = medications[chosen]
    return row


def main():
    print("读取数据...")
    df = pd.read_csv(DATA_PATH)
    print(f"  总行数: {len(df)}")

    before_unique = df["condition"].nunique()
    print(f"  替换前唯一条件数: {before_unique}")

    print("\n替换条件...")
    total_changed = 0
    for old_cond in REFINEMENT:
        count = (df["condition"] == old_cond).sum()
        if count > 0:
            print(f"  {old_cond}: {count} 条 → 细分")
            total_changed += count

    df = df.apply(refine_row, axis=1)

    after_unique = df["condition"].nunique()
    print(f"\n  替换后唯一条件数: {after_unique}")
    print(f"  共影响: {total_changed} 条记录")

    df.to_csv(DATA_PATH, index=False)
    print(f"\n保存至: {DATA_PATH}")

    print("\n=== 各 PHM 桶条件样本 ===")
    samples = {
        "2A-cardiovascular": ["Hypertension Stage 1 - Mild", "Hypertension Stage 2 - Moderate"],
        "2A-metabolic":      ["Type 2 Diabetes - Controlled", "Obesity BMI 30-35"],
        "2A-respiratory":    ["Mild Persistent Asthma", "COPD Stage 2 - Moderate"],
        "2B-mood":           ["Moderate Depression", "PTSD - Managed"],
        "2B-anxiety":        ["Generalized Anxiety Disorder", "Panic Disorder - Managed"],
        "3A-cardiovascular": ["Stable Coronary Artery Disease", "Heart Failure HFrEF - Stage C"],
        "3B-mood":           ["Major Depressive Disorder - Recurrent", "Bipolar Disorder Type 1"],
    }
    for bucket, conds in samples.items():
        counts = [len(df[df["condition"] == c]) for c in conds]
        print(f"\n{bucket}:")
        for c, n in zip(conds, counts):
            print(f"  {c}: {n}人")


if __name__ == "__main__":
    main()
