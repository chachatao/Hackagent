#!/usr/bin/env python3
"""
scripts/embed_from_csv.py

Reads data/patients_full.csv, recomputes all aggregated stats,
and replaces the `const D = {...};` in healthintel.html.

Usage:
    python scripts/embed_from_csv.py
"""
import json
import re
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).parent.parent
CSV_PATH  = ROOT / 'data' / 'patients_full.csv'
HTML_PATH = ROOT / 'healthintel.html'

# Approximate lat/lon for map
CITY_COORDS = {
    'Newmarket':                 (44.0592, -79.4613),
    'Aurora':                    (44.0065, -79.4504),
    'East Gwillimbury':          (44.0833, -79.4333),
    'Bradford West Gwillimbury': (44.1167, -79.5667),
    'Barrie':                    (44.3894, -79.6903),
    'Whitchurch-Stouffville':    (43.9700, -79.2500),
    'Georgina':                  (44.3000, -79.4300),
}

def age_group(age):
    if age < 18:
        return 'pediatric'
    elif age < 65:
        return 'adult'
    else:
        return 'elderly'

def age_range_bucket(age):
    if age < 10:   return '0-9'
    elif age < 20: return '10-19'
    elif age < 30: return '20-29'
    elif age < 40: return '30-39'
    elif age < 50: return '40-49'
    elif age < 60: return '50-59'
    elif age < 70: return '60-69'
    elif age < 80: return '70-79'
    else:           return '80+'

def build_data(df):
    D = {}

    # ── summary ──
    D['summary'] = {
        'total_patients':   len(df),
        'total_conditions': df['condition'].nunique(),
        'total_medications': df['medication'].nunique(),
        'total_cities':     df['city'].nunique(),
    }

    # ── age_hist ──
    df['_age_range'] = df['age'].apply(age_range_bucket)
    order = ['0-9','10-19','20-29','30-39','40-49','50-59','60-69','70-79','80+']
    ah = df['_age_range'].value_counts().reindex(order, fill_value=0)
    D['age_hist'] = {
        'columns': ['age_range', 'count'],
        'data': [[k, int(v)] for k, v in ah.items()],
    }

    # ── age_dist ──
    df['_age_group'] = df['age'].apply(age_group)
    ad = df['_age_group'].value_counts()
    D['age_dist'] = {
        'columns': ['age_group', 'count'],
        'data': [[k, int(v)] for k, v in ad.items()],
    }

    # ── gender_dist ──
    gd = df['gender'].value_counts()
    D['gender_dist'] = {
        'columns': ['GENDER', 'count'],
        'data': [[k, int(v)] for k, v in gd.items()],
    }

    # ── race_dist (not in CSV — keep synthetic placeholder) ──
    D['race_dist'] = {
        'columns': ['RACE', 'count'],
        'data': [
            ['White', 3818], ['South Asian', 2078], ['East Asian', 2048],
            ['Black', 926], ['Other', 595], ['Middle Eastern', 535],
        ],
    }

    # ── top_cities ──
    tc = df['city'].value_counts().head(20)
    D['top_cities'] = {
        'columns': ['CITY', 'count'],
        'data': [[k, int(v)] for k, v in tc.items()],
    }

    # ── top_conditions ──
    cond_counts = df['condition'].value_counts().head(20)
    D['top_conditions'] = {
        'columns': ['condition', 'patients'],
        'data': [[k, int(v)] for k, v in cond_counts.items()],
    }

    # ── conditions_by_age ──
    cba = df.groupby(['condition', '_age_group']).size().reset_index(name='cnt')
    cba = cba.sort_values('cnt', ascending=False)
    D['conditions_by_age'] = {
        'columns': ['condition', 'age_group', 'patients'],
        'data': [[r['condition'], r['_age_group'], int(r['cnt'])] for _, r in cba.iterrows()],
    }

    # ── conditions_by_city ──
    cbc = df.groupby(['city', 'condition']).size().reset_index(name='cnt')
    cbc = cbc.sort_values('cnt', ascending=False)
    D['conditions_by_city'] = {
        'columns': ['CITY', 'condition', 'patients'],
        'data': [[r['city'], r['condition'], int(r['cnt'])] for _, r in cbc.iterrows()],
    }

    # ── top_medications ──
    med_df = df[df['medication'] != 'none']
    meds = med_df['medication'].value_counts().head(20)
    D['top_medications'] = {
        'columns': ['medication', 'patients'],
        'data': [[k, int(v)] for k, v in meds.items()],
    }

    # ── age_hist_by_city ──
    ahbc = df.groupby(['city', '_age_range']).size().reset_index(name='cnt')
    D['age_hist_by_city'] = {
        'columns': ['CITY', 'age_range', 'count'],
        'data': [[r['city'], r['_age_range'], int(r['cnt'])] for _, r in ahbc.iterrows()],
    }

    # ── medications_by_city ──
    mbc = med_df.groupby(['city', 'medication']).size().reset_index(name='cnt')
    mbc = mbc.sort_values('cnt', ascending=False)
    D['medications_by_city'] = {
        'columns': ['CITY', 'medication', 'patients'],
        'data': [[r['city'], r['medication'], int(r['cnt'])] for _, r in mbc.iterrows()],
    }

    # ── area_map ──
    city_counts = df['city'].value_counts()
    D['area_map'] = [
        {
            'area': city,
            'lat':  CITY_COORDS.get(city, (0, 0))[0],
            'lon':  CITY_COORDS.get(city, (0, 0))[1],
            'count': int(city_counts.get(city, 0)),
        }
        for city in city_counts.index
    ]

    # ── visit_date distribution (new — for timeline chart) ──
    df['_month'] = pd.to_datetime(df['visit_date']).dt.to_period('M').astype(str)
    monthly = df['_month'].value_counts().sort_index()
    D['visits_by_month'] = {
        'columns': ['month', 'visits'],
        'data': [[k, int(v)] for k, v in monthly.items()],
    }

    # ── mental health summary (keyword match to handle refined condition names) ──
    mh_keywords = ['anxiety', 'depression', 'depressive', 'ptsd', 'bipolar',
                   'panic', 'ocd', 'obsessive', 'mood', 'social anxiety']
    mh_mask = df['condition'].str.lower().apply(
        lambda c: any(kw in c for kw in mh_keywords)
    )
    mh_counts = df[mh_mask]['condition'].value_counts()
    D['mental_health'] = {
        'columns': ['condition', 'patients'],
        'data': [[k, int(v)] for k, v in mh_counts.items()],
    }

    D['quality_scores'] = []

    # ── phm_by_city（按城市的 PHM 桶分布，供 Segmentation 视图用）──
    import sys as _sys
    _sys.path.insert(0, str(ROOT))
    from backend.psim_bucket import assign_buckets as _assign_buckets
    df_b = _assign_buckets(df.copy(), 'condition')
    phm_by_city = {}
    for city, grp in df_b.groupby('city'):
        phm_by_city[str(city)] = {k: int(v) for k, v in grp['psim_bucket'].value_counts().items()}
    D['psim_by_city'] = phm_by_city

    # ── comorbidity (for Tab1 Comorbidity view) ──
    from backend.processor import detect_comorbidities as _dc
    D['comorbidity'] = _dc(df)

    return D


def main():
    if not CSV_PATH.exists():
        print(f'ERROR: {CSV_PATH} not found. Run generate_row_level_data.py first.')
        raise SystemExit(1)

    print(f'Reading {CSV_PATH} …')
    df = pd.read_csv(CSV_PATH)
    print(f'  {len(df):,} rows loaded')

    D = build_data(df)
    compact = json.dumps(D, separators=(',', ':'), ensure_ascii=False)

    html = HTML_PATH.read_text(encoding='utf-8')
    new_html, n = re.subn(
        r'const D = \{.*?\};',
        f'const D = {compact};',
        html,
        count=1,
        flags=re.DOTALL,
    )

    if n == 0:
        print('ERROR: Could not find `const D = {...};` in healthintel.html')
        raise SystemExit(1)

    HTML_PATH.write_text(new_html, encoding='utf-8')
    size_kb = HTML_PATH.stat().st_size / 1024
    print(f'✓ Embedded patients_full.csv stats into healthintel.html  ({size_kb:.0f} KB)')
    print(f'  total_patients:   {D["summary"]["total_patients"]:,}')
    print(f'  total_conditions: {D["summary"]["total_conditions"]}')
    print(f'  total_cities:     {D["summary"]["total_cities"]}')
    print(f'  mental health:    {sum(v for _,v in D["mental_health"]["data"]):,} records')


if __name__ == '__main__':
    main()
