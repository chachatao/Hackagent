#!/usr/bin/env python3
"""
Generate row-level CSV from precomputed.json + add mental health records.
"""
import json
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta

ROOT = Path(__file__).parent.parent
np.random.seed(42)

CLINIC_MAP = {
    'Newmarket': 'clinicNEWMARKET',
    'Aurora': 'clinicAURORA',
    'Barrie': 'clinicBARRIE',
    'East Gwillimbury': 'clinicEGWILLIMBURY',
    'Bradford West Gwillimbury': 'clinicBRADFORD',
    'Balfour Beach': 'clinicBALFOUR',
    'Gilford Beach': 'clinicGILFORD',
}

MENTAL_HEALTH_CONDITIONS = [
    ('Anxiety Disorder', 800),
    ('Major Depressive Disorder', 700),
    ('PTSD', 300),
    ('Bipolar Disorder', 250),
    ('Panic Disorder', 200),
    ('Social Anxiety Disorder', 150),
    ('OCD', 100),
]

def generate_visit_date():
    """Random date 2025-01-01 to 2026-02-28 with seasonal weights."""
    start = datetime(2025, 1, 1)
    end = datetime(2026, 2, 28)
    days = (end - start).days

    # Generate random day
    day_offset = np.random.randint(0, days)
    date = start + timedelta(days=day_offset)

    # Apply seasonal weight (re-sample if needed for distribution)
    month = date.month
    if month in [1, 2, 12]:  # Winter - more visits
        if np.random.random() > 0.7:  # 30% chance to resample
            return generate_visit_date()
    elif month in [7, 8]:  # Summer - fewer visits
        if np.random.random() > 0.6:  # 40% chance to resample
            return generate_visit_date()

    return date.strftime('%Y-%m-%d')

def generate_patients_full():
    """Generate patients_full.csv from precomputed.json."""
    json_path = ROOT / 'data' / 'precomputed.json'
    data = json.loads(json_path.read_text())

    # Extract distributions
    city_dist = {r[0]: r[1] for r in data['top_cities']['data']}
    condition_dist = {r[0]: r[1] for r in data['top_conditions']['data']}
    age_ranges = [r[0] for r in data['age_hist']['data']]
    age_counts = [r[1] for r in data['age_hist']['data']]
    gender_dist = {r[0]: r[1] for r in data['gender_dist']['data']}

    total_patients = 10000
    records = []

    # Generate 10,000 existing records
    for i in range(total_patients):
        # Sample city
        city = np.random.choice(list(city_dist.keys()), p=np.array(list(city_dist.values()))/sum(city_dist.values()))
        clinic = CLINIC_MAP[city]

        # Sample age range
        age_range = np.random.choice(age_ranges, p=np.array(age_counts)/sum(age_counts))
        age_min, age_max = map(int, age_range.replace('+','').split('-')) if '-' in age_range else (90, 95)
        age = np.random.randint(age_min, age_max+1)

        # Sample gender
        gender = np.random.choice(list(gender_dist.keys()), p=np.array(list(gender_dist.values()))/sum(gender_dist.values()))

        # Sample condition
        condition = np.random.choice(list(condition_dist.keys()), p=np.array(list(condition_dist.values()))/sum(condition_dist.values()))

        # Sample medication (simplified - pick from top meds)
        meds = [r[0] for r in data['top_medications']['data'][:20]]
        medication = np.random.choice(meds + ['none'] * 5)  # 20% chance of no med

        records.append({
            'patient_id': f'P{i+1:05d}',
            'age': age,
            'gender': gender,
            'city': city,
            'clinic': clinic,
            'visit_date': generate_visit_date(),
            'condition': condition,
            'medication': medication,
        })

    # Add 2,500 mental health records
    mh_start_id = total_patients + 1
    for condition, count in MENTAL_HEALTH_CONDITIONS:
        for j in range(count):
            city = np.random.choice(list(city_dist.keys()), p=np.array(list(city_dist.values()))/sum(city_dist.values()))
            clinic = CLINIC_MAP[city]
            age = np.random.randint(18, 75)  # Mental health more common in adults
            gender = np.random.choice(['M', 'F'])

            # Mental health meds
            mh_meds = ['Escitalopram 10mg', 'Sertraline 50mg', 'Fluoxetine 20mg', 'Bupropion 150mg', 'none']
            medication = np.random.choice(mh_meds)

            records.append({
                'patient_id': f'P{mh_start_id + len(records) - total_patients:05d}',
                'age': age,
                'gender': gender,
                'city': city,
                'clinic': clinic,
                'visit_date': generate_visit_date(),
                'condition': condition,
                'medication': medication,
            })

    df = pd.DataFrame(records)
    output_path = ROOT / 'data' / 'patients_full.csv'
    df.to_csv(output_path, index=False)
    print(f'✓ Generated {output_path} ({len(df)} rows)')
    print(f'  Mental health records: {len(df[df["condition"].str.contains("Anxiety|Depression|PTSD|Bipolar|Panic|OCD", na=False)])}')

def update_clinic_csvs():
    """Add clinic column + mental health records to 4 clinic CSVs."""
    clinic_dir = ROOT / 'data' / 'clinics'

    # Mental health records to add per clinic
    mh_allocation = {
        'newmarket_community_health_jan2025.csv': 120,
        'aurora_wellbeing_centre_jan2025.csv': 90,
        'bradford_family_clinic_jan2025.csv': 130,
        'barrie_senior_care_jan2025.csv': 75,
    }

    for csv_file, mh_count in mh_allocation.items():
        csv_path = clinic_dir / csv_file
        df = pd.read_csv(csv_path)

        # Add clinic column
        df['clinic'] = df['neighbourhood'].map(CLINIC_MAP)

        # Generate mental health records
        city = df['neighbourhood'].iloc[0]  # All rows same city
        clinic = CLINIC_MAP[city]

        mh_records = []
        for i in range(mh_count):
            condition = np.random.choice([c for c, _ in MENTAL_HEALTH_CONDITIONS])
            mh_records.append({
                'clinic_patient_id': f'{csv_file[:3].upper()}-2025-{len(df)+i+1:04d}',
                'first_name': np.random.choice(['Alex', 'Jordan', 'Taylor', 'Morgan', 'Casey']),
                'last_name': np.random.choice(['Smith', 'Johnson', 'Williams', 'Brown', 'Jones']),
                'date_of_birth': f'{np.random.randint(1950, 2005)}-{np.random.randint(1,13):02d}-{np.random.randint(1,29):02d}',
                'ohip_number': f'{np.random.randint(1000,9999)}-{np.random.randint(100,999)}-{np.random.randint(100,999)}-AA',
                'gender': np.random.choice(['M', 'F']),
                'age': np.random.randint(18, 70),
                'neighbourhood': city,
                'address': df['address'].iloc[0],  # Reuse existing address format
                'phone': f'905-{np.random.randint(100,999)}-{np.random.randint(1000,9999)}',
                'family_doctor': df['family_doctor'].iloc[0],
                'visit_date': generate_visit_date(),
                'diagnoses': condition.lower(),
                'medications': np.random.choice(['escitalopram 10mg', 'sertraline 50mg', 'none']),
                'chief_complaint': 'mental health consultation',
                'clinic': clinic,
            })

        df_mh = pd.DataFrame(mh_records)
        df_combined = pd.concat([df, df_mh], ignore_index=True)
        df_combined.to_csv(csv_path, index=False)
        print(f'✓ Updated {csv_file} (+{mh_count} mental health rows, +clinic column)')

if __name__ == '__main__':
    generate_patients_full()
    update_clinic_csvs()
    print('\n✓ All files updated.')
