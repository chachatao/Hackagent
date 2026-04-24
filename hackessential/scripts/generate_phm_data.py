"""
生成补充 PHM 患者数据，填充缺失或不足的桶：
- 1-healthy:       64 → 300 人
- 4-palliative:     0 → 250 人
- 3A-cancer:        0 → 200 人
- 3A-neurological:  0 → 150 人
- 标准化 unknown 175 人 → 映射到正确桶
"""
import random
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta

random.seed(42)
np.random.seed(42)

DATA_PATH = Path(__file__).parent.parent / "data" / "patients_full.csv"
OUTPUT_PATH = DATA_PATH  # 直接追加到原文件

CITIES = [
    "Aurora", "Newmarket", "East Gwillimbury",
    "Whitchurch-Stouffville", "Bradford West Gwillimbury",
    "Georgina", "Barrie",
]
CITY_CLINIC = {c: f"clinic{c.upper().replace(' ', '').replace('-', '')}" for c in CITIES}

# 每个桶的定义：condition → (medications, age_range, gender_bias)
# gender_bias: None=均等, "M"=偏男, "F"=偏女
BUCKET_PROFILES = {

    # ── 1 Prevention（健康/预防期）───────────────────────────────
    "1-healthy": [
        ("No chronic conditions",        ["None"],                            (18, 45), None),
        ("Preventive care visit",        ["None"],                            (18, 50), None),
        ("Obesity risk",                 ["None"],                            (25, 55), None),
        ("Prediabetes",                  ["Metformin 500mg Oral Tablet"],     (30, 60), None),
        ("Metabolic Syndrome",           ["None"],                            (35, 60), None),
    ],

    # ── 4 Palliative（姑息/终末期）──────────────────────────────
    "4-palliative": [
        ("Lung Cancer",                  ["Morphine 10mg Oral Tablet",
                                          "Ondansetron 4mg Oral Tablet"],     (55, 85), None),
        ("Metastatic Colon Cancer",      ["Morphine 10mg Oral Tablet",
                                          "Dexamethasone 4mg Oral Tablet"],   (60, 85), None),
        ("Metastatic Breast Cancer",     ["Morphine 10mg Oral Tablet",
                                          "Letrozole 2.5mg Oral Tablet"],     (55, 80), "F"),
        ("End-stage Heart Failure",      ["Furosemide 40mg Oral Tablet",
                                          "Morphine 2.5mg Oral Solution"],    (65, 90), None),
        ("End-stage Renal Disease",      ["Furosemide 80mg Oral Tablet",
                                          "Erythropoietin Injection"],        (60, 85), None),
        ("Advanced Alzheimer's Disease", ["Donepezil 10mg Oral Tablet",
                                          "Lorazepam 0.5mg Oral Tablet"],     (75, 95), None),
    ],

    # ── 3A Cancer（进展期癌症）──────────────────────────────────
    "3A-cancer": [
        ("Breast Cancer",                ["Tamoxifen 20mg Oral Tablet",
                                          "Anastrozole 1mg Oral Tablet"],     (40, 75), "F"),
        ("Colon Cancer",                 ["Capecitabine 500mg Oral Tablet"],  (50, 80), None),
        ("Prostate Cancer",              ["Bicalutamide 50mg Oral Tablet",
                                          "Leuprolide Acetate Injection"],    (55, 85), "M"),
        ("Lung Cancer early stage",      ["Erlotinib 150mg Oral Tablet"],     (50, 80), None),
        ("Lymphoma",                     ["Prednisone 50mg Oral Tablet"],     (30, 70), None),
    ],

    # ── 3A Neurological（进展期神经/认知）───────────────────────
    "3A-neurological": [
        ("Alzheimer's Disease",          ["Donepezil 5mg Oral Tablet",
                                          "Memantine 10mg Oral Tablet"],      (65, 90), None),
        ("Parkinson's Disease",          ["Levodopa 100mg Oral Tablet",
                                          "Pramipexole 0.5mg Oral Tablet"],   (60, 85), "M"),
        ("Stroke",                       ["Aspirin 81mg Oral Tablet",
                                          "Clopidogrel 75mg Oral Tablet"],    (55, 85), None),
        ("Multiple Sclerosis",           ["Interferon Beta Injection"],       (25, 60), "F"),
        ("Epilepsy",                     ["Levetiracetam 500mg Oral Tablet"], (20, 65), None),
    ],
}

UNKNOWN_MAPPING = {
    "generalized anxiety":   ("Anxiety Disorder",          "Escitalopram 10mg Oral Tablet"),
    "anxiety nos":           ("Anxiety Disorder",          "Escitalopram 10mg Oral Tablet"),
    "gad":                   ("Anxiety Disorder",          "Sertraline 50mg Oral Tablet"),
    "social anxiety disorder": ("Social Anxiety Disorder", "Sertraline 25mg Oral Tablet"),
    "panic disorder":        ("Panic Disorder",            "Clonazepam 0.5mg Oral Tablet"),
    "obese":                 ("Obesity",                   "None"),
    "overweight-obese":      ("Obesity",                   "None"),
    "hld":                   ("Hyperlipidemia",            "Atorvastatin 10mg Oral Tablet"),
    "elevated lipids":       ("Hyperlipidemia",            "Atorvastatin 10mg Oral Tablet"),
    "hypercholesterolemia":  ("Hyperlipidemia",            "Atorvastatin 10mg Oral Tablet"),
    "mdd":                   ("Major Depressive Disorder", "Fluoxetine 20mg Oral Tablet"),
    "depressive episode":    ("Major Depressive Disorder", "Sertraline 50mg Oral Tablet"),
    "thyroid deficiency":    ("Hypothyroidism",            "Levothyroxine 50mcg Oral Tablet"),
    "hbp":                   ("Hypertension",              "Lisinopril 10mg Oral Tablet"),
    "htn":                   ("Hypertension",              "Lisinopril 10mg Oral Tablet"),
    "rad":                   ("Asthma",                    "Salbutamol 100mcg Inhaler"),
    "bronchial asthma":      ("Asthma",                    "Salbutamol 100mcg Inhaler"),
    "diabetes mellitus ii":  ("Type 2 Diabetes",           "Metformin 1000mg Oral Tablet"),
    "depression":            ("Depression",                "Escitalopram 10mg Oral Tablet"),
    "major depressive disorder": ("Major Depressive Disorder", "Fluoxetine 20mg Oral Tablet"),
}


def random_date(start="2025-01-01", end="2026-02-27"):
    s = datetime.strptime(start, "%Y-%m-%d")
    e = datetime.strptime(end, "%Y-%m-%d")
    return (s + timedelta(days=random.randint(0, (e - s).days))).strftime("%Y-%m-%d")


def random_gender(bias):
    if bias == "M":
        return random.choices(["M", "F"], weights=[0.8, 0.2])[0]
    if bias == "F":
        return random.choices(["M", "F"], weights=[0.2, 0.8])[0]
    return random.choice(["M", "F"])


def generate_patients(bucket_name, profiles, n, id_start):
    rows = []
    weights = [1] * len(profiles)
    for i in range(n):
        condition, meds, age_range, gender_bias = random.choices(profiles, weights=weights)[0]
        city = random.choice(CITIES)
        gender = random_gender(gender_bias)
        # 男性前列腺癌不给女性
        if "Prostate" in condition and gender == "F":
            gender = "M"
        # 乳腺癌主要给女性
        if "Breast" in condition and gender == "M":
            gender = "F"
        medication = random.choice(meds)
        rows.append({
            "patient_id": f"GEN-{id_start + i:05d}",
            "age": random.randint(*age_range),
            "gender": gender,
            "city": city,
            "clinic": CITY_CLINIC[city],
            "visit_date": random_date(),
            "condition": condition,
            "medication": medication,
        })
    return pd.DataFrame(rows)


def normalize_unknown(df):
    mask = pd.Series(False, index=df.index)
    for i, row in df.iterrows():
        c = str(row["condition"]).strip().lower()
        if c in UNKNOWN_MAPPING:
            new_cond, new_med = UNKNOWN_MAPPING[c]
            df.at[i, "condition"] = new_cond
            if str(row["medication"]).strip().lower() in ("none", "nan", ""):
                df.at[i, "medication"] = new_med
            mask.at[i] = True
    normalized = mask.sum()
    print(f"  标准化 unknown 患者: {normalized} 条")
    return df


def main():
    print("读取原始数据...")
    df = pd.read_csv(DATA_PATH)
    original_len = len(df)
    print(f"  原始患者数: {original_len}")

    # Step 1: 标准化 unknown
    print("\nStep 1: 标准化 unknown 患者...")
    df = normalize_unknown(df)

    # 找当前最大 ID 序号
    gen_ids = df["patient_id"].str.extract(r"GEN-(\d+)").dropna()
    id_counter = int(gen_ids[0].astype(int).max()) + 1 if len(gen_ids) > 0 else 1

    # Step 2: 统计各桶现有人数
    print("\n现有各桶人数:")
    bucket_map = {
        "no chronic conditions noted": "1-healthy",
        "preventive care visit":       "1-healthy",
        "prediabetes":                 "1-healthy",
        "lung cancer":                 "4-palliative",
        "end-stage heart failure":     "4-palliative",
        "advanced alzheimer's disease": "4-palliative",
        "breast cancer":               "3A-cancer",
        "colon cancer":                "3A-cancer",
        "prostate cancer":             "3A-cancer",
        "alzheimer's disease":         "3A-neurological",
        "stroke":                      "3A-neurological",
        "parkinson's disease":         "3A-neurological",
    }
    targets = {
        "1-healthy":         300,
        "4-palliative":      250,
        "3A-cancer":         200,
        "3A-neurological":   150,
    }
    current = {k: 0 for k in targets}
    for _, row in df.iterrows():
        c = str(row["condition"]).strip().lower()
        bucket = bucket_map.get(c)
        if bucket and bucket in current:
            current[bucket] += 1
    for b, cnt in current.items():
        print(f"  {b}: {cnt} 人（目标 {targets[b]} 人）")

    # Step 3: 按需生成
    new_dfs = []
    for bucket_name, target in targets.items():
        existing = current.get(bucket_name, 0)
        needed = max(0, target - existing)
        if needed == 0:
            print(f"\n{bucket_name}: 已足够，跳过")
            continue
        print(f"\n生成 {bucket_name}: {needed} 人...")
        profiles = BUCKET_PROFILES[bucket_name]
        new_df = generate_patients(bucket_name, profiles, needed, id_counter)
        id_counter += needed
        new_dfs.append(new_df)
        print(f"  完成，生成 {len(new_df)} 人")

    # Step 4: 合并保存
    if new_dfs:
        df = pd.concat([df] + new_dfs, ignore_index=True)

    df.to_csv(OUTPUT_PATH, index=False)
    added = len(df) - original_len
    print(f"\n完成！原始 {original_len} → 现在 {len(df)} 人（新增 {added} 人）")
    print(f"文件保存至: {OUTPUT_PATH}")

    # 最终各桶分布
    print("\n=== 最终桶分布 ===")
    cond_counts = df["condition"].value_counts()
    print(cond_counts.head(40).to_string())


if __name__ == "__main__":
    main()
