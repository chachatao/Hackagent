#!/usr/bin/env python3
"""
scripts/generate_gta_data.py

Generates GTA-focused synthetic healthcare data for HealthIntel demo.

Outputs:
  data/precomputed.json          — embedded into healthintel.html as const D
  data/clinics/*.csv             — 4 clinic files with PII + messy terminology
"""

import json
import uuid
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import date, timedelta

SEED = 42
N_PATIENTS = 10_000
rng = np.random.default_rng(SEED)

ROOT = Path(__file__).parent.parent

# ─────────────────────────────────────────────────────────────
# GTA AREA CONFIGURATION
# ─────────────────────────────────────────────────────────────
GTA_AREAS = {
    'Downtown Toronto': {
        'weight': 0.14, 'age_mu': 32, 'age_sigma': 10,
        'lat': 43.651, 'lon': -79.383,
        'ethnicity': {'East Asian': 0.15, 'South Asian': 0.12, 'Black': 0.10,
                      'White': 0.45, 'Middle Eastern': 0.08, 'Other': 0.10},
        'modifiers': {'Anxiety Disorder': 1.5, 'Depression': 1.4, 'Hypertension': 0.75},
    },
    'Midtown Toronto': {
        'weight': 0.08, 'age_mu': 42, 'age_sigma': 12,
        'lat': 43.699, 'lon': -79.397,
        'ethnicity': {'East Asian': 0.12, 'South Asian': 0.08, 'Black': 0.06,
                      'White': 0.62, 'Middle Eastern': 0.05, 'Other': 0.07},
        'modifiers': {'Coronary Artery Disease': 1.2, 'Hyperlipidemia': 1.2},
    },
    'North York': {
        'weight': 0.10, 'age_mu': 40, 'age_sigma': 15,
        'lat': 43.761, 'lon': -79.411,
        'ethnicity': {'East Asian': 0.30, 'South Asian': 0.20, 'Black': 0.12,
                      'White': 0.25, 'Middle Eastern': 0.07, 'Other': 0.06},
        'modifiers': {},
    },
    'Scarborough': {
        'weight': 0.09, 'age_mu': 38, 'age_sigma': 15,
        'lat': 43.773, 'lon': -79.258,
        'ethnicity': {'East Asian': 0.25, 'South Asian': 0.30, 'Black': 0.20,
                      'White': 0.15, 'Middle Eastern': 0.05, 'Other': 0.05},
        'modifiers': {'Type 2 Diabetes': 1.30, 'Hypertension': 1.20, 'Obesity': 1.25},
    },
    'Etobicoke': {
        'weight': 0.07, 'age_mu': 48, 'age_sigma': 16,
        'lat': 43.640, 'lon': -79.552,
        'ethnicity': {'East Asian': 0.10, 'South Asian': 0.15, 'Black': 0.10,
                      'White': 0.52, 'Middle Eastern': 0.07, 'Other': 0.06},
        'modifiers': {'COPD': 1.45, 'Coronary Artery Disease': 1.30, 'Atrial Fibrillation': 1.20},
    },
    'Markham': {
        'weight': 0.08, 'age_mu': 39, 'age_sigma': 14,
        'lat': 43.856, 'lon': -79.337,
        'ethnicity': {'East Asian': 0.55, 'South Asian': 0.15, 'Black': 0.03,
                      'White': 0.20, 'Middle Eastern': 0.03, 'Other': 0.04},
        'modifiers': {'Hypertension': 0.88},
    },
    'Richmond Hill': {
        'weight': 0.06, 'age_mu': 40, 'age_sigma': 15,
        'lat': 43.882, 'lon': -79.438,
        'ethnicity': {'East Asian': 0.42, 'South Asian': 0.14, 'Black': 0.04,
                      'White': 0.30, 'Middle Eastern': 0.05, 'Other': 0.05},
        'modifiers': {},
    },
    'Vaughan': {
        'weight': 0.06, 'age_mu': 38, 'age_sigma': 14,
        'lat': 43.837, 'lon': -79.508,
        'ethnicity': {'East Asian': 0.12, 'South Asian': 0.25, 'Black': 0.05,
                      'White': 0.45, 'Middle Eastern': 0.08, 'Other': 0.05},
        'modifiers': {'Type 2 Diabetes': 1.10},
    },
    'Brampton': {
        'weight': 0.09, 'age_mu': 35, 'age_sigma': 13,
        'lat': 43.731, 'lon': -79.762,
        'ethnicity': {'East Asian': 0.05, 'South Asian': 0.55, 'Black': 0.15,
                      'White': 0.18, 'Middle Eastern': 0.04, 'Other': 0.03},
        'modifiers': {'Type 2 Diabetes': 1.45, 'Hypertension': 1.30, 'Obesity': 1.30},
    },
    'Mississauga': {
        'weight': 0.08, 'age_mu': 40, 'age_sigma': 15,
        'lat': 43.589, 'lon': -79.644,
        'ethnicity': {'East Asian': 0.20, 'South Asian': 0.30, 'Black': 0.08,
                      'White': 0.30, 'Middle Eastern': 0.07, 'Other': 0.05},
        'modifiers': {'Type 2 Diabetes': 1.15},
    },
    'Oakville': {
        'weight': 0.04, 'age_mu': 50, 'age_sigma': 16,
        'lat': 43.467, 'lon': -79.687,
        'ethnicity': {'East Asian': 0.12, 'South Asian': 0.10, 'Black': 0.04,
                      'White': 0.65, 'Middle Eastern': 0.05, 'Other': 0.04},
        'modifiers': {'Coronary Artery Disease': 1.20, 'Hyperlipidemia': 1.20, 'Osteoporosis': 1.35},
    },
    'Burlington': {
        'weight': 0.03, 'age_mu': 52, 'age_sigma': 16,
        'lat': 43.316, 'lon': -79.799,
        'ethnicity': {'East Asian': 0.08, 'South Asian': 0.06, 'Black': 0.04,
                      'White': 0.72, 'Middle Eastern': 0.05, 'Other': 0.05},
        'modifiers': {'COPD': 1.30, 'Osteoarthritis': 1.30, 'Heart Failure': 1.20},
    },
    'Pickering/Ajax': {
        'weight': 0.04, 'age_mu': 36, 'age_sigma': 12,
        'lat': 43.838, 'lon': -79.089,
        'ethnicity': {'East Asian': 0.10, 'South Asian': 0.20, 'Black': 0.15,
                      'White': 0.45, 'Middle Eastern': 0.05, 'Other': 0.05},
        'modifiers': {'Asthma': 1.20},
    },
    'Newmarket': {
        'weight': 0.03, 'age_mu': 42, 'age_sigma': 15,
        'lat': 44.059, 'lon': -79.461,
        'ethnicity': {'East Asian': 0.10, 'South Asian': 0.10, 'Black': 0.05,
                      'White': 0.65, 'Middle Eastern': 0.05, 'Other': 0.05},
        'modifiers': {},
    },
    'Oshawa': {
        'weight': 0.03, 'age_mu': 40, 'age_sigma': 15,
        'lat': 43.897, 'lon': -78.865,
        'ethnicity': {'East Asian': 0.05, 'South Asian': 0.08, 'Black': 0.08,
                      'White': 0.70, 'Middle Eastern': 0.04, 'Other': 0.05},
        'modifiers': {'COPD': 1.20},
    },
}

# ─────────────────────────────────────────────────────────────
# CLINICAL KNOWLEDGE BASE
# ─────────────────────────────────────────────────────────────

BASE_PREVALENCE = {
    'Hypertension':             0.34,
    'Hyperlipidemia':           0.28,
    'Type 2 Diabetes':          0.22,
    'Obesity':                  0.20,
    'Anxiety Disorder':         0.14,
    'Asthma':                   0.12,
    'Depression':               0.10,
    'COPD':                     0.08,
    'Hypothyroidism':           0.07,
    'Osteoarthritis':           0.08,
    'Coronary Artery Disease':  0.06,
    'Chronic Kidney Disease':   0.05,
    'Heart Failure':            0.04,
    'Atrial Fibrillation':      0.04,
    'Osteoporosis':             0.04,
}

# (age_min, age_max, multiplier) — 0.0 = impossible at that age
AGE_MODIFIERS = {
    'Hypertension':             [(0,30,0.10),(30,45,0.50),(45,60,1.20),(60,75,2.00),(75,100,2.50)],
    'Hyperlipidemia':           [(0,30,0.05),(30,45,0.40),(45,60,1.20),(60,75,2.00),(75,100,2.20)],
    'Type 2 Diabetes':          [(0,20,0.02),(20,40,0.30),(40,55,1.00),(55,70,2.00),(70,100,2.30)],
    'Obesity':                  [(0,18,0.30),(18,40,0.80),(40,60,1.20),(60,80,1.10),(80,100,0.80)],
    'Anxiety Disorder':         [(0,15,0.20),(15,35,1.40),(35,55,1.00),(55,75,0.60),(75,100,0.40)],
    'Asthma':                   [(0,18,1.50),(18,40,1.00),(40,60,0.70),(60,80,0.50),(80,100,0.40)],
    'Depression':               [(0,15,0.20),(15,35,1.50),(35,55,1.00),(55,75,0.70),(75,100,0.60)],
    'COPD':                     [(0,45,0.00),(45,60,0.50),(60,75,1.50),(75,100,2.50)],
    'Hypothyroidism':           [(0,20,0.10),(20,40,0.50),(40,60,1.00),(60,80,1.50),(80,100,2.00)],
    'Osteoarthritis':           [(0,40,0.10),(40,55,0.60),(55,70,1.50),(70,85,2.50),(85,100,2.80)],
    'Coronary Artery Disease':  [(0,40,0.05),(40,55,0.50),(55,70,1.50),(70,85,2.50),(85,100,3.00)],
    'Chronic Kidney Disease':   [(0,30,0.10),(30,50,0.40),(50,70,1.20),(70,85,2.50),(85,100,3.00)],
    'Heart Failure':            [(0,50,0.05),(50,65,0.50),(65,80,2.00),(80,100,4.00)],
    'Atrial Fibrillation':      [(0,40,0.05),(40,60,0.30),(60,75,1.50),(75,100,3.00)],
    'Osteoporosis':             [(0,50,0.00),(50,65,0.30),(65,80,1.50),(80,100,3.00)],
}

GENDER_MODIFIERS = {
    'Hypertension':             {'M': 1.20, 'F': 0.85},
    'Coronary Artery Disease':  {'M': 1.50, 'F': 0.65},
    'Atrial Fibrillation':      {'M': 1.40, 'F': 0.70},
    'COPD':                     {'M': 1.20, 'F': 0.85},
    'Anxiety Disorder':         {'M': 0.70, 'F': 1.35},
    'Depression':               {'M': 0.70, 'F': 1.35},
    'Osteoporosis':             {'M': 0.20, 'F': 1.80},
    'Hypothyroidism':           {'M': 0.30, 'F': 1.70},
    'Obesity':                  {'M': 0.90, 'F': 1.10},
}

COMORBIDITIES = {
    'Type 2 Diabetes':   {'Hypertension': 2.0, 'Hyperlipidemia': 1.8, 'Obesity': 1.8,
                          'Chronic Kidney Disease': 2.5, 'Coronary Artery Disease': 1.8},
    'Hypertension':      {'Type 2 Diabetes': 1.5, 'Coronary Artery Disease': 2.0,
                          'Chronic Kidney Disease': 1.8, 'Atrial Fibrillation': 1.5, 'Heart Failure': 2.0},
    'Obesity':           {'Type 2 Diabetes': 2.0, 'Hypertension': 1.8, 'Hyperlipidemia': 1.5,
                          'Osteoarthritis': 1.6, 'Coronary Artery Disease': 1.4},
    'Coronary Artery Disease': {'Heart Failure': 2.5, 'Atrial Fibrillation': 2.0,
                                'Hyperlipidemia': 2.0, 'Hypertension': 1.5},
    'COPD':              {'Heart Failure': 1.5, 'Anxiety Disorder': 1.4, 'Coronary Artery Disease': 1.3},
    'Depression':        {'Anxiety Disorder': 2.5},
    'Anxiety Disorder':  {'Depression': 2.0},
}

# (template_with_{dose}, (default_dose, [dose_options]))
CONDITION_MEDICATIONS = {
    'Hypertension': [
        ('Ramipril {dose}mg Oral Tablet',                    (5,   [2.5, 5, 10])),
        ('Lisinopril {dose}mg Oral Tablet',                  (10,  [5, 10, 20, 40])),
        ('Amlodipine {dose}mg Oral Tablet',                  (5,   [2.5, 5, 10])),
        ('Hydrochlorothiazide {dose}mg Oral Tablet',         (12.5,[12.5, 25])),
        ('Telmisartan {dose}mg Oral Tablet',                 (40,  [40, 80])),
        ('Perindopril {dose}mg Oral Tablet',                 (4,   [4, 8])),
        ('Bisoprolol {dose}mg Oral Tablet',                  (5,   [2.5, 5, 10])),
        ('Indapamide {dose}mg Oral Tablet',                  (1.25,[1.25, 2.5])),
    ],
    'Type 2 Diabetes': [
        ('Metformin {dose}mg Oral Tablet',                   (1000,[500, 850, 1000])),
        ('Metformin {dose}mg Extended Release Oral Tablet',  (1000,[500, 1000])),
        ('Gliclazide {dose}mg Modified Release Oral Tablet', (60,  [30, 60, 90, 120])),
        ('Empagliflozin {dose}mg Oral Tablet',               (10,  [10, 25])),
        ('Sitagliptin {dose}mg Oral Tablet',                 (100, [100])),
        ('Semaglutide {dose}mg/dose Subcutaneous Injection', (0.5, [0.25, 0.5, 1.0])),
        ('Dapagliflozin {dose}mg Oral Tablet',               (10,  [5, 10])),
    ],
    'Hyperlipidemia': [
        ('Rosuvastatin {dose}mg Oral Tablet',                (10,  [5, 10, 20, 40])),
        ('Atorvastatin {dose}mg Oral Tablet',                (20,  [10, 20, 40, 80])),
        ('Pravastatin {dose}mg Oral Tablet',                 (20,  [10, 20, 40])),
        ('Ezetimibe {dose}mg Oral Tablet',                   (10,  [10])),
    ],
    'Anxiety Disorder': [
        ('Escitalopram {dose}mg Oral Tablet',                (10,  [5, 10, 20])),
        ('Sertraline {dose}mg Oral Tablet',                  (100, [50, 100, 150, 200])),
        ('Venlafaxine {dose}mg Extended Release Capsule',    (75,  [37.5, 75, 150])),
        ('Buspirone {dose}mg Oral Tablet',                   (10,  [5, 10, 15])),
        ('Clonazepam {dose}mg Oral Tablet',                  (0.5, [0.25, 0.5, 1.0])),
    ],
    'Depression': [
        ('Sertraline {dose}mg Oral Tablet',                  (100, [50, 100, 150, 200])),
        ('Escitalopram {dose}mg Oral Tablet',                (10,  [5, 10, 20])),
        ('Bupropion {dose}mg Extended Release Oral Tablet',  (150, [150, 300])),
        ('Venlafaxine {dose}mg Extended Release Capsule',    (75,  [37.5, 75, 150, 225])),
        ('Duloxetine {dose}mg Delayed Release Capsule',      (60,  [30, 60])),
        ('Fluoxetine {dose}mg Oral Capsule',                 (20,  [10, 20, 40])),
    ],
    'Asthma': [
        ('Salbutamol {dose}mcg/dose Metered Dose Inhaler',   (100, [100])),
        ('Fluticasone Propionate {dose}mcg Inhaler',         (100, [50, 100, 250])),
        ('Budesonide {dose}mcg Turbuhaler',                  (200, [100, 200, 400])),
        ('Fluticasone/Salmeterol {dose}mcg Diskus',          (250, [100, 250, 500])),
        ('Montelukast {dose}mg Oral Tablet',                 (10,  [5, 10])),
    ],
    'COPD': [
        ('Salbutamol {dose}mcg/dose Metered Dose Inhaler',   (100, [100])),
        ('Tiotropium {dose}mcg Spiriva HandiHaler',          (18,  [18])),
        ('Formoterol {dose}mcg Turbuhaler',                  (12,  [12])),
        ('Fluticasone/Salmeterol {dose}mcg Diskus',          (250, [250, 500])),
        ('Umeclidinium {dose}mcg Incruse Ellipta',           (62.5,[62.5])),
    ],
    'Hypothyroidism': [
        ('Levothyroxine {dose}mcg Oral Tablet',              (75,  [25, 50, 75, 100, 125, 150, 200])),
    ],
    'Osteoarthritis': [
        ('Celecoxib {dose}mg Oral Capsule',                  (200, [100, 200])),
        ('Meloxicam {dose}mg Oral Tablet',                   (15,  [7.5, 15])),
        ('Naproxen {dose}mg Oral Tablet',                    (500, [250, 375, 500])),
        ('Acetaminophen {dose}mg Oral Tablet',               (500, [325, 500, 650])),
    ],
    'Coronary Artery Disease': [
        ('Aspirin {dose}mg Oral Tablet',                     (81,  [81])),
        ('Atorvastatin {dose}mg Oral Tablet',                (40,  [40, 80])),
        ('Metoprolol Succinate {dose}mg Extended Release',   (50,  [25, 50, 100])),
        ('Ramipril {dose}mg Oral Tablet',                    (5,   [5, 10])),
        ('Nitroglycerin {dose}mg Sublingual Tablet',         (0.4, [0.3, 0.4, 0.6])),
        ('Clopidogrel {dose}mg Oral Tablet',                 (75,  [75])),
    ],
    'Chronic Kidney Disease': [
        ('Ramipril {dose}mg Oral Tablet',                    (5,   [2.5, 5, 10])),
        ('Furosemide {dose}mg Oral Tablet',                  (40,  [20, 40, 80])),
        ('Ferrous Sulfate {dose}mg Oral Tablet',             (300, [300])),
        ('Calcitriol {dose}mcg Oral Capsule',                (0.25,[0.25, 0.5])),
    ],
    'Heart Failure': [
        ('Carvedilol {dose}mg Oral Tablet',                  (6.25,[3.125, 6.25, 12.5, 25])),
        ('Bisoprolol {dose}mg Oral Tablet',                  (5,   [1.25, 2.5, 5, 10])),
        ('Furosemide {dose}mg Oral Tablet',                  (40,  [20, 40, 80])),
        ('Sacubitril/Valsartan {dose}mg Oral Tablet',        (100, [50, 100, 200])),
        ('Spironolactone {dose}mg Oral Tablet',              (25,  [25, 50])),
        ('Ramipril {dose}mg Oral Tablet',                    (5,   [2.5, 5, 10])),
    ],
    'Atrial Fibrillation': [
        ('Apixaban {dose}mg Oral Tablet',                    (5,   [2.5, 5])),
        ('Rivaroxaban {dose}mg Oral Tablet',                 (20,  [15, 20])),
        ('Metoprolol Succinate {dose}mg Extended Release',   (50,  [25, 50, 100, 200])),
        ('Diltiazem {dose}mg Extended Release Capsule',      (180, [120, 180, 240, 360])),
        ('Warfarin {dose}mg Oral Tablet',                    (5,   [1, 2, 2.5, 3, 4, 5])),
    ],
    'Osteoporosis': [
        ('Alendronate {dose}mg Oral Tablet',                 (70,  [70])),
        ('Risedronate {dose}mg Oral Tablet',                 (35,  [35])),
        ('Denosumab {dose}mg Subcutaneous Injection',        (60,  [60])),
        ('Calcium Carbonate {dose}mg + Vitamin D3 400IU',   (500, [500])),
    ],
    'Obesity': [
        ('Orlistat {dose}mg Oral Capsule',                   (120, [120])),
        ('Liraglutide {dose}mg/dose Subcutaneous Pen',       (1.2, [0.6, 1.2, 1.8])),
        ('Metformin {dose}mg Oral Tablet',                   (500, [500, 1000])),
    ],
}

VITALS_BASE = {
    # (mean, std, clamp_min, clamp_max, unit)
    'Systolic BP':      (118, 15, 70,  200, 'mmHg'),
    'Diastolic BP':     (76,  10, 40,  130, 'mmHg'),
    'Body Weight':      (75,  18, 40,  180, 'kg'),
    'Body Height':      (168, 10, 140, 210, 'cm'),
    'BMI':              (26.5, 5.5, 15, 50, 'kg/m2'),
    'Glucose':          (5.2,  1.0,  3.0, 20.0, 'mmol/L'),
    'Total Cholesterol':(4.8,  1.0,  2.5,  9.0, 'mmol/L'),
}

VITALS_COND_ADJ = {
    'Hypertension':    {'Systolic BP': +25, 'Diastolic BP': +15},
    'Type 2 Diabetes': {'Glucose': +3.8, 'BMI': +4},
    'Obesity':         {'BMI': +10, 'Body Weight': +22, 'Systolic BP': +8},
    'Hyperlipidemia':  {'Total Cholesterol': +1.6},
    'Heart Failure':   {'Systolic BP': -10},
    'COPD':            {'Body Weight': -5, 'BMI': -2},
}

# ─────────────────────────────────────────────────────────────
# GENERATION FUNCTIONS
# ─────────────────────────────────────────────────────────────

def _age_mult(age, mods):
    for lo, hi, m in mods:
        if lo <= age < hi:
            return m
    return 1.0


def generate_patients():
    areas = list(GTA_AREAS.keys())
    weights = [GTA_AREAS[a]['weight'] for a in areas]
    area_counts = rng.multinomial(N_PATIENTS, weights)

    rows = []
    for area, n in zip(areas, area_counts):
        cfg = GTA_AREAS[area]
        ages = np.clip(rng.normal(cfg['age_mu'], cfg['age_sigma'], n), 0, 99).astype(int)
        genders = rng.choice(['M', 'F'], size=n, p=[0.47, 0.53])
        eth_keys = list(cfg['ethnicity'].keys())
        eth_wts  = list(cfg['ethnicity'].values())
        ethnicities = rng.choice(eth_keys, size=n, p=eth_wts)

        for i in range(n):
            age = int(ages[i])
            bdate = date(2025, 1, 1) - timedelta(days=age * 365 + int(rng.integers(0, 365)))
            rows.append({
                'ID':        str(uuid.uuid4()),
                'AGE':       age,
                'GENDER':    genders[i],
                'ETHNICITY': ethnicities[i],
                'CITY':      area,
                'BIRTHDATE': str(bdate),
            })

    return pd.DataFrame(rows)


def assign_conditions(patients):
    rows = []
    for _, p in patients.iterrows():
        age, gender, area = p['AGE'], p['GENDER'], p['CITY']
        area_mods = GTA_AREAS[area].get('modifiers', {})
        assigned = []

        for cond, base_p in BASE_PREVALENCE.items():
            age_m = _age_mult(age, AGE_MODIFIERS.get(cond, [(0,100,1.0)]))
            if age_m == 0.0:
                continue
            gender_m = GENDER_MODIFIERS.get(cond, {}).get(gender, 1.0)
            area_m   = area_mods.get(cond, 1.0)
            comorbid_m = 1.0
            for existing in assigned:
                comorbid_m *= COMORBIDITIES.get(existing, {}).get(cond, 1.0)
            comorbid_m = min(comorbid_m, 5.0)

            prob = min(base_p * age_m * gender_m * area_m * comorbid_m, 0.95)
            if rng.random() < prob:
                assigned.append(cond)
                start_yr = 2025 - int(rng.integers(1, max(2, min(age, 20)) + 1))
                sdate = date(start_yr, int(rng.integers(1, 13)), int(rng.integers(1, 29)))
                rows.append({
                    'PATIENT':     p['ID'],
                    'DESCRIPTION': cond,
                    'START':       str(sdate),
                    'STOP':        None,
                    'ENCOUNTER':   str(uuid.uuid4()),
                    'CODE':        str(int(rng.integers(100000, 999999))),
                })
    return pd.DataFrame(rows) if rows else pd.DataFrame(
        columns=['PATIENT','DESCRIPTION','START','STOP','ENCOUNTER','CODE'])


def assign_medications(patients, conditions):
    if conditions.empty:
        return pd.DataFrame(columns=['PATIENT','DESCRIPTION','REASONDESCRIPTION',
                                     'START','STOP','ENCOUNTER','CODE'])
    patient_conds = conditions.groupby('PATIENT')['DESCRIPTION'].apply(list).to_dict()
    rows = []
    for _, p in patients.iterrows():
        pid = p['ID']
        for cond in patient_conds.get(pid, []):
            meds = CONDITION_MEDICATIONS.get(cond, [])
            if not meds or rng.random() > 0.85:
                continue
            n_pick = rng.choice([1, 1, 2], p=[0.65, 0.20, 0.15])
            idxs = rng.choice(len(meds), size=min(int(n_pick), len(meds)), replace=False)
            for idx in idxs:
                tmpl, (_, dose_opts) = meds[idx]
                dose = rng.choice(dose_opts)
                name = tmpl.replace('{dose}', str(dose))
                syr = 2024 - int(rng.integers(0, 5))
                sdate = date(syr, int(rng.integers(1, 13)), int(rng.integers(1, 29)))
                rows.append({
                    'PATIENT':          pid,
                    'DESCRIPTION':      name,
                    'REASONDESCRIPTION':cond,
                    'START':            str(sdate),
                    'STOP':             None,
                    'ENCOUNTER':        str(uuid.uuid4()),
                    'CODE':             str(int(rng.integers(1000000, 9999999))),
                })
    return pd.DataFrame(rows)


def generate_vitals(patients, conditions):
    patient_conds = {}
    if not conditions.empty:
        patient_conds = conditions.groupby('PATIENT')['DESCRIPTION'].apply(list).to_dict()
    loinc = {
        'Systolic BP': '8480-6', 'Diastolic BP': '8462-4',
        'Body Weight': '29463-7', 'Body Height': '8302-2',
        'BMI': '39156-5', 'Glucose': '2339-0', 'Total Cholesterol': '2093-3',
    }
    rows = []
    for _, p in patients.iterrows():
        pid   = p['ID']
        age   = p['AGE']
        gender= p['GENDER']
        conds = patient_conds.get(pid, [])
        raw_vitals = {}

        for vital, (mu, sigma, vmin, vmax, unit) in VITALS_BASE.items():
            if vital == 'Systolic BP':  mu += age * 0.3
            if vital == 'Diastolic BP': mu += age * 0.1
            if vital == 'Body Weight':  mu += 5 if gender == 'M' else -5
            if vital == 'Body Height':
                mu += 8 if gender == 'M' else -8
                mu -= max(0, (age - 60) * 0.1)

            for cond in conds:
                mu += VITALS_COND_ADJ.get(cond, {}).get(vital, 0)

            if vital == 'BMI' and 'Body Weight' in raw_vitals and 'Body Height' in raw_vitals:
                h = raw_vitals['Body Height'] / 100.0
                val = raw_vitals['Body Weight'] / (h * h)
            else:
                val = float(rng.normal(mu, sigma))

            val = round(float(np.clip(val, vmin, vmax)), 1)
            raw_vitals[vital] = val

            obs_date = date(2024, int(rng.integers(1, 13)), int(rng.integers(1, 29)))
            rows.append({
                'PATIENT':     pid,
                'DESCRIPTION': vital,
                'VALUE':       val,
                'UNITS':       unit,
                'CODE':        loinc[vital],
                'DATE':        str(obs_date),
                'ENCOUNTER':   str(uuid.uuid4()),
            })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────
# PRECOMPUTED JSON BUILDER
# ─────────────────────────────────────────────────────────────

def _df2l(df):
    return {"columns": list(df.columns), "data": [
        [None if (hasattr(v, '__class__') and v.__class__.__name__ == 'NaTType') else
         (None if (isinstance(v, float) and np.isnan(v)) else
          (int(v) if isinstance(v, (np.integer,)) else
           (float(round(v, 2)) if isinstance(v, (np.floating, float)) else v)))
         for v in row]
        for row in df.itertuples(index=False)
    ]}


def build_precomputed(patients, conditions, medications, observations):
    age_order = ['0-9','10-19','20-29','30-39','40-49','50-59','60-69','70-79','80+']

    def age_bucket(a):
        for lo, hi in [(0,10),(10,20),(20,30),(30,40),(40,50),(50,60),(60,70),(70,80)]:
            if lo <= a < hi: return f'{lo}-{hi-1}'
        return '80+'

    def age_grp(a):
        return 'pediatric' if a < 18 else ('adult' if a < 65 else 'elderly')

    patients = patients.copy()
    patients['age_range'] = patients['AGE'].apply(age_bucket)
    patients['age_group'] = patients['AGE'].apply(age_grp)

    # age_hist
    ah = patients.groupby('age_range').size().reset_index(name='count')
    ah['_o'] = ah['age_range'].map({a: i for i, a in enumerate(age_order)})
    ah = ah.sort_values('_o')[['age_range','count']]

    # age_dist
    ad = patients.groupby('age_group').size().reset_index(name='count')
    grp_ord = {'pediatric': 0, 'adult': 1, 'elderly': 2}
    ad = ad.sort_values('age_group', key=lambda s: s.map(grp_ord))

    # gender_dist
    gd = patients.groupby('GENDER').size().reset_index(name='count')

    # race_dist (use ETHNICITY field, rename for JS compat)
    rd = patients.groupby('ETHNICITY').size().reset_index(name='count')
    rd = rd.sort_values('count', ascending=False).head(6)
    rd.columns = ['RACE','count']

    # top_cities
    tc = patients.groupby('CITY').size().reset_index(name='count')
    tc = tc.sort_values('count', ascending=False).head(15)

    # top_conditions
    if not conditions.empty:
        top_cond = (conditions.groupby('DESCRIPTION')['PATIENT']
                    .nunique().reset_index(name='patients'))
        top_cond = top_cond.sort_values('patients', ascending=False).head(15)
        top_cond.columns = ['condition','patients']
    else:
        top_cond = pd.DataFrame(columns=['condition','patients'])

    # conditions_by_age
    if not conditions.empty:
        top6 = top_cond.head(6)['condition'].tolist()
        cba = (conditions.merge(patients[['ID','age_group']], left_on='PATIENT', right_on='ID')
               .query('DESCRIPTION in @top6')
               .groupby(['DESCRIPTION','age_group'])['PATIENT'].nunique()
               .reset_index(name='patients'))
        cba.columns = ['condition','age_group','patients']
    else:
        cba = pd.DataFrame(columns=['condition','age_group','patients'])

    # conditions_by_city
    if not conditions.empty:
        top8  = top_cond.head(8)['condition'].tolist()
        top10c= tc.head(10)['CITY'].tolist()
        cbc = (conditions.merge(patients[['ID','CITY']], left_on='PATIENT', right_on='ID')
               .query('DESCRIPTION in @top8 and CITY in @top10c')
               .groupby(['CITY','DESCRIPTION'])['PATIENT'].nunique()
               .reset_index(name='patients'))
        cbc.columns = ['CITY','condition','patients']
    else:
        cbc = pd.DataFrame(columns=['CITY','condition','patients'])

    # top_medications
    if not medications.empty:
        tm = (medications.groupby('DESCRIPTION')['PATIENT']
              .nunique().reset_index(name='patients'))
        tm = tm.sort_values('patients', ascending=False).head(15)
        tm.columns = ['medication','patients']
    else:
        tm = pd.DataFrame(columns=['medication','patients'])

    # vitals_summary
    if not observations.empty:
        vs = observations.copy()
        vs['VALUE'] = pd.to_numeric(vs['VALUE'], errors='coerce')
        vs = (vs.groupby(['DESCRIPTION','UNITS'])['VALUE']
              .mean().reset_index(name='mean'))
        vs['mean'] = vs['mean'].round(1)
        vs = vs[['DESCRIPTION','mean','UNITS']].sort_values('mean', ascending=False)
    else:
        vs = pd.DataFrame(columns=['DESCRIPTION','mean','UNITS'])

    # age_hist_by_city  (for map click filter)
    ahbc = (patients.groupby(['CITY','age_range']).size()
            .reset_index(name='count'))
    ahbc.columns = ['CITY','age_range','count']

    # medications_by_city  (for map click filter)
    if not medications.empty:
        top15m  = tm.head(15)['medication'].tolist()
        top10c2 = tc.head(10)['CITY'].tolist()
        mbc = (medications.merge(patients[['ID','CITY']], left_on='PATIENT', right_on='ID')
               .query('DESCRIPTION in @top15m and CITY in @top10c2')
               .groupby(['CITY','DESCRIPTION'])['PATIENT'].nunique()
               .reset_index(name='patients'))
        mbc.columns = ['CITY','medication','patients']
    else:
        mbc = pd.DataFrame(columns=['CITY','medication','patients'])

    # GTA area centroids for the map
    area_map_data = [
        {'area': a, 'lat': cfg['lat'], 'lon': cfg['lon'],
         'count': int(patients[patients['CITY'] == a].shape[0])}
        for a, cfg in GTA_AREAS.items()
    ]

    return {
        "summary": {
            "total_patients":   len(patients),
            "total_conditions": int(conditions['DESCRIPTION'].nunique()) if not conditions.empty else 0,
            "total_medications":int(medications['DESCRIPTION'].nunique()) if not medications.empty else 0,
            "total_cities":     int(patients['CITY'].nunique()),
        },
        "age_hist":           _df2l(ah),
        "age_dist":           _df2l(ad),
        "gender_dist":        _df2l(gd),
        "race_dist":          _df2l(rd),
        "top_cities":         _df2l(tc),
        "top_conditions":     _df2l(top_cond),
        "conditions_by_age":  _df2l(cba),
        "conditions_by_city": _df2l(cbc),
        "top_medications":    _df2l(tm),
        "vitals_summary":     _df2l(vs),
        "age_hist_by_city":   _df2l(ahbc),
        "medications_by_city":_df2l(mbc),
        "area_map":           area_map_data,
        "quality_scores":     [],
    }


# ─────────────────────────────────────────────────────────────
# CLINIC CSV GENERATION  (rich PII + messy terminology)
# ─────────────────────────────────────────────────────────────

NAME_BANKS = {
    'East Asian':    {'M': ['Wei','Hao','Jian','Ming','Xiang','Yi','Zhen','Jun','Lei','Kai','Bo','Feng'],
                      'F': ['Yan','Lin','Mei','Jing','Xin','Hui','Ling','Fang','Na','Yun','Xue','Qian'],
                      'last': ['Chen','Li','Zhang','Wang','Liu','Yang','Huang','Wu','Zhou','Xu','Sun','Gao']},
    'South Asian':   {'M': ['Harpreet','Arjun','Raj','Vikram','Sanjay','Deepak','Ravi','Kiran','Mohit','Amir'],
                      'F': ['Priya','Anjali','Neha','Sunita','Pooja','Kavita','Meena','Rekha','Nisha','Divya'],
                      'last': ['Patel','Singh','Sharma','Gupta','Kumar','Gill','Kaur','Bhat','Mehta','Shah']},
    'Black':         {'M': ['James','Marcus','Jordan','Andre','Darnell','Kofi','Emmanuel','Malik','Rashid','Leon'],
                      'F': ['Aisha','Destiny','Imani','Keisha','Latoya','Naomi','Sade','Tamara','Zoe','Monique'],
                      'last': ['Johnson','Williams','Brown','Davis','Thompson','Okafor','Mensah','Boateng','Asante','Robinson']},
    'White':         {'M': ['Michael','David','Robert','John','William','Thomas','Andrew','Christopher','Matthew','Daniel'],
                      'F': ['Jennifer','Sarah','Emily','Amanda','Ashley','Stephanie','Rachel','Lauren','Megan','Nicole'],
                      'last': ['Smith','Anderson','Wilson','Taylor','Moore','Martin','Thompson','White','Harris','Clark']},
    'Middle Eastern':{'M': ['Ahmad','Mohamed','Hassan','Ali','Omar','Khalid','Tariq','Faisal','Nader','Rami'],
                      'F': ['Fatima','Leila','Rania','Yasmin','Nora','Hana','Sara','Dina','Mona','Rana'],
                      'last': ['Ahmed','Hassan','Ali','Mohamed','Ibrahim','Rahman','Khalil','Mansour','Yousef','Nasser']},
    'Other':         {'M': ['Carlos','Pedro','Ivan','Stefan','Jean','Marco','Felipe','Alexander','Ricardo','Hugo'],
                      'F': ['Maria','Sofia','Elena','Ana','Isabel','Carmen','Rosa','Lucia','Valentina','Natalia'],
                      'last': ['Rodriguez','Santos','Fernandez','Kim','Park','Lee','Garcia','Martinez','Popescu','Kovacs']},
}

MESSY_CONDITIONS = {
    'Hypertension':             ['HTN','high blood pressure','high BP','elevated BP','HBP','hypertension'],
    'Type 2 Diabetes':          ['T2DM','type 2 diabetes','DM2','T2 diabetes','adult-onset DM','diabetes mellitus II'],
    'Hyperlipidemia':           ['high cholesterol','hypercholesterolemia','dyslipidemia','elevated lipids','HLD'],
    'Obesity':                  ['obese','obesity','BMI > 30','overweight-obese','morbid obesity'],
    'Anxiety Disorder':         ['anxiety','GAD','generalized anxiety','anxiety NOS'],
    'Asthma':                   ['asthma','reactive airway disease','bronchial asthma','RAD'],
    'Depression':               ['depression','MDD','major depressive disorder','depressive episode'],
    'COPD':                     ['COPD','chronic obstructive lung disease','emphysema','chronic bronchitis'],
    'Hypothyroidism':           ['hypothyroidism','low thyroid','underactive thyroid','thyroid deficiency'],
    'Osteoarthritis':           ['OA','osteoarthritis','DJD','degenerative joint disease','arthritis - OA'],
    'Coronary Artery Disease':  ['CAD','coronary artery disease','ischemic heart disease','IHD'],
    'Chronic Kidney Disease':   ['CKD','chronic kidney disease','renal insufficiency','chronic renal failure'],
    'Heart Failure':            ['CHF','congestive heart failure','HF','cardiac failure'],
    'Atrial Fibrillation':      ['AFib','atrial fibrillation','A-fib','AF'],
    'Osteoporosis':             ['osteoporosis','bone density loss','low bone mass'],
}

MESSY_MEDICATIONS = {
    'Ramipril':          ['ramipril 5mg','altace 5mg','ramipril 10 OD','ramipril 2.5mg daily'],
    'Lisinopril':        ['lisinopril 10','prinivil 10mg','lisinopril 20mg daily'],
    'Amlodipine':        ['amlodipine 5','norvasc 5mg','amlodipine 10mg OD'],
    'Metformin':         ['metformin 1g BID','glucophage 1000mg','metformin 500 TID','metformin XR 1g'],
    'Gliclazide':        ['gliclazide MR 60','diamicron 60mg','gliclazide 60mg OD'],
    'Empagliflozin':     ['jardiance 10','empagliflozin 10mg','jardiance 25mg OD'],
    'Rosuvastatin':      ['crestor 10','rosuvastatin 10mg','crestor 20'],
    'Atorvastatin':      ['lipitor 40','atorvastatin 40mg','atorvastatin 20mg QHS'],
    'Levothyroxine':     ['synthroid 100mcg','levothyroxine 0.1mg','eltroxin 75mcg OD'],
    'Escitalopram':      ['lexapro 10','cipralex 10mg','escitalopram 10mg OD'],
    'Sertraline':        ['zoloft 100','sertraline 50mg OD','sertraline 100mg'],
    'Salbutamol':        ['ventolin PRN','salbutamol MDI PRN','albuterol inh PRN'],
    'Apixaban':          ['eliquis 5mg BID','apixaban 5mg BID','eliquis 2.5 BID'],
    'Tiotropium':        ['spiriva 18mcg','tiotropium HandiHaler OD','spiriva OD'],
    'Bisoprolol':        ['bisoprolol 5mg OD','monocor 5','bisoprolol 10mg OD'],
}

CLINIC_CONFIGS = [
    {
        'filename':   'markham_family_clinic_jan2025.csv',
        'clinic_name':'Markham Family Medical Centre',
        'prefix':     'MFC',
        'area':        'Markham',
        'n':          420,
        'doctor_pool':['Dr. Ying Zhang','Dr. James Liu','Dr. Sarah Chen','Dr. Kevin Wang','Dr. Priya Sharma'],
        'streets':    ['Highway 7 E','Birchmount Rd','Warden Ave','Markham Rd','Steeles Ave E'],
        'ethnicity_bias': {'East Asian': 0.58, 'South Asian': 0.15, 'White': 0.17, 'Black': 0.03, 'Middle Eastern': 0.04, 'Other': 0.03},
    },
    {
        'filename':   'brampton_community_health_jan2025.csv',
        'clinic_name':'Brampton Community Health Centre',
        'prefix':     'BCH',
        'area':        'Brampton',
        'n':          380,
        'doctor_pool':['Dr. Harpreet Gill','Dr. Sunita Patel','Dr. Rajiv Kumar','Dr. Maria Santos','Dr. John Smith'],
        'streets':    ['Queen St W','Bovaird Dr E','Sandalwood Pkwy W','Hurontario St','Bramalea Rd'],
        'ethnicity_bias': {'South Asian': 0.57, 'Black': 0.16, 'White': 0.16, 'East Asian': 0.05, 'Middle Eastern': 0.04, 'Other': 0.02},
    },
    {
        'filename':   'downtown_wellbeing_centre_jan2025.csv',
        'clinic_name':'Downtown Toronto Wellbeing Centre',
        'prefix':     'DWC',
        'area':        'Downtown Toronto',
        'n':          290,
        'doctor_pool':['Dr. Michael Brown','Dr. Aisha Thompson','Dr. David Lee','Dr. Jennifer Park','Dr. Carlos Rodriguez'],
        'streets':    ['King St W','Queen St W','Dundas St W','Bloor St W','College St'],
        'ethnicity_bias': {'White': 0.43, 'East Asian': 0.17, 'Black': 0.12, 'South Asian': 0.13, 'Middle Eastern': 0.09, 'Other': 0.06},
    },
    {
        'filename':   'oakville_senior_care_jan2025.csv',
        'clinic_name':'Oakville Senior Care Associates',
        'prefix':     'OSC',
        'area':        'Oakville',
        'n':          240,
        'doctor_pool':['Dr. William Anderson','Dr. Elizabeth Taylor','Dr. Robert Moore','Dr. Patricia White'],
        'streets':    ['Lakeshore Rd E','Trafalgar Rd','Dorval Dr','Upper Middle Rd','Kerr St'],
        'ethnicity_bias': {'White': 0.68, 'East Asian': 0.12, 'South Asian': 0.10, 'Black': 0.04, 'Middle Eastern': 0.03, 'Other': 0.03},
    },
]


def _fake_ohip():
    """Generate a fake OHIP number (Ontario format: 4-3-3-2 digit groups)."""
    a = rng.integers(1000, 9999)
    b = rng.integers(100, 999)
    c = rng.integers(100, 999)
    d = rng.choice(['AA','AB','BC','JA','JB','KC','KM','MN','TC','VA'])
    return f'{a}-{b}-{c}-{d}'


def _fake_phone():
    area = rng.choice(['416','647','437','905','289','365'])
    return f'{area}-{rng.integers(200,999)}-{rng.integers(1000,9999)}'


def generate_clinic_csv(cfg, clinic_rng):
    n = cfg['n']
    area = cfg['area']
    area_cfg = GTA_AREAS[area]
    area_mods = area_cfg.get('modifiers', {})

    eth_keys = list(cfg['ethnicity_bias'].keys())
    eth_wts  = list(cfg['ethnicity_bias'].values())

    rows = []
    for i in range(n):
        pid = f'{cfg["prefix"]}-2025-{i+1:04d}'
        eth = str(clinic_rng.choice(eth_keys, p=eth_wts))
        gender = str(clinic_rng.choice(['M', 'F'], p=[0.46, 0.54]))
        age = int(np.clip(clinic_rng.normal(area_cfg['age_mu'], area_cfg['age_sigma']), 18, 95))
        dob = date(2025, 1, 1) - timedelta(days=age * 365 + int(clinic_rng.integers(0, 365)))

        nb = NAME_BANKS.get(eth, NAME_BANKS['Other'])
        first = str(clinic_rng.choice(nb[gender]))
        last  = str(clinic_rng.choice(nb['last']))

        house = int(clinic_rng.integers(1, 400))
        street = str(clinic_rng.choice(cfg['streets']))
        addr = f'{house} {street}, {area}, ON'

        doctor = str(clinic_rng.choice(cfg['doctor_pool']))
        visit_day = int(clinic_rng.integers(1, 29))
        visit_date = date(2025, 1, min(visit_day, 28))

        # Assign conditions (same logic as master but simplified)
        patient_conds = []
        for cond, base_p in BASE_PREVALENCE.items():
            age_m    = _age_mult(age, AGE_MODIFIERS.get(cond, [(0,100,1.0)]))
            if age_m == 0.0:
                continue
            gender_m = GENDER_MODIFIERS.get(cond, {}).get(gender, 1.0)
            area_m   = area_mods.get(cond, 1.0)
            comorbid_m = 1.0
            for existing in patient_conds:
                comorbid_m *= COMORBIDITIES.get(existing, {}).get(cond, 1.0)
            prob = min(base_p * age_m * gender_m * area_m * min(comorbid_m, 5.0), 0.95)
            if clinic_rng.random() < prob:
                patient_conds.append(cond)

        # Convert conditions to messy terminology
        messy_diags = []
        for cond in patient_conds:
            opts = MESSY_CONDITIONS.get(cond, [cond])
            messy_diags.append(str(clinic_rng.choice(opts)))

        # Pick 1-3 medications from conditions
        meds_list = []
        for cond in patient_conds[:3]:
            canonical_meds = CONDITION_MEDICATIONS.get(cond, [])
            if not canonical_meds:
                continue
            tmpl, (_, dose_opts) = canonical_meds[int(clinic_rng.integers(0, len(canonical_meds)))]
            # Extract base drug name from template
            base_name = tmpl.split(' ')[0]
            messy_opts = MESSY_MEDICATIONS.get(base_name, None)
            if messy_opts:
                meds_list.append(str(clinic_rng.choice(messy_opts)))

        # Chief complaint — free text
        COMPLAINTS = ['routine checkup','annual physical','follow-up for chronic conditions',
                      'fatigue','shortness of breath','chest pain - non-cardiac',
                      'dizziness','headache','back pain','knee pain','blood work review',
                      'medication refill','anxiety/mood concerns','weight management','cough']
        complaint = str(clinic_rng.choice(COMPLAINTS))

        rows.append({
            'clinic_patient_id': pid,
            'first_name':        first,
            'last_name':         last,
            'date_of_birth':     str(dob),
            'ohip_number':       _fake_ohip(),
            'gender':            gender,
            'age':               age,
            'neighbourhood':     area,
            'address':           addr,
            'phone':             _fake_phone(),
            'family_doctor':     doctor,
            'visit_date':        str(visit_date),
            'diagnoses':         '; '.join(messy_diags) if messy_diags else 'no chronic conditions noted',
            'medications':       ', '.join(meds_list) if meds_list else 'none',
            'chief_complaint':   complaint,
        })

    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

def main():
    print('HealthIntel GTA Data Generator')
    print('=' * 40)

    # 1. Generate master dataset
    print('\n[1/5] Generating 10,000 GTA patients...')
    patients = generate_patients()
    print(f'      Areas: {patients["CITY"].nunique()} | Age mean: {patients["AGE"].mean():.1f}')

    print('[2/5] Assigning conditions...')
    conditions = assign_conditions(patients)
    n_with_cond = conditions['PATIENT'].nunique()
    print(f'      {len(conditions):,} condition records | {conditions["DESCRIPTION"].nunique()} unique | {n_with_cond:,} patients affected')

    print('[3/5] Assigning medications...')
    medications = assign_medications(patients, conditions)
    print(f'      {len(medications):,} medication records | {medications["DESCRIPTION"].nunique()} unique')

    print('[4/5] Generating vitals...')
    observations = generate_vitals(patients, conditions)
    print(f'      {len(observations):,} observation records')

    # 2. Build and save precomputed.json
    print('[5/5] Computing analytics JSON...')
    precomputed = build_precomputed(patients, conditions, medications, observations)

    data_dir = ROOT / 'data'
    data_dir.mkdir(exist_ok=True)
    out_path = data_dir / 'precomputed.json'
    with open(out_path, 'w') as f:
        json.dump(precomputed, f, indent=2, default=str)
    print(f'\n✓ Saved {out_path}  ({out_path.stat().st_size / 1024:.1f} KB)')

    # 3. Print summary
    s = precomputed['summary']
    print(f'\nSummary:')
    print(f'  Patients:          {s["total_patients"]:,}')
    print(f'  Unique conditions: {s["total_conditions"]}')
    print(f'  Unique medications:{s["total_medications"]}')
    print(f'  GTA areas:         {s["total_cities"]}')
    print(f'\nTop 5 conditions:')
    for row in precomputed['top_conditions']['data'][:5]:
        print(f'  {row[0]:<32} {row[1]:>5} patients')
    print(f'\nTop 5 cities:')
    for row in precomputed['top_cities']['data'][:5]:
        print(f'  {row[0]:<25} {row[1]:>5} patients')

    # 4. Generate clinic CSVs
    clinics_dir = data_dir / 'clinics'
    clinics_dir.mkdir(exist_ok=True)
    print(f'\nGenerating clinic demo CSV files...')
    clinic_rng = np.random.default_rng(SEED + 100)
    for cfg in CLINIC_CONFIGS:
        df = generate_clinic_csv(cfg, clinic_rng)
        path = clinics_dir / cfg['filename']
        df.to_csv(path, index=False)
        print(f'  ✓ {cfg["filename"]}  ({len(df)} rows, {path.stat().st_size // 1024} KB)')

    print('\nAll done! Next step: run  python scripts/embed_data.py')


if __name__ == '__main__':
    main()
