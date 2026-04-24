#!/usr/bin/env python3
"""
Replace GTA cities with Southlake service area cities.
Updates precomputed.json + 4 clinic CSVs.
"""
import json
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).parent.parent

# Deterministic mapping: old GTA city → new Southlake-area city
CITY_MAP = {
    'Downtown Toronto': 'Newmarket',
    'North York': 'Aurora',
    'Scarborough': 'Barrie',
    'Brampton': 'East Gwillimbury',
    'Markham': 'Bradford West Gwillimbury',
    'Mississauga': 'Newmarket',
    'Midtown Toronto': 'Aurora',
    'Etobicoke': 'Gilford Beach',
    'Vaughan': 'Newmarket',
    'Richmond Hill': 'Aurora',
    'Pickering/Ajax': 'East Gwillimbury',
    'Oakville': 'Balfour Beach',
    'Burlington': 'Balfour Beach',
    'Newmarket': 'Newmarket',
    'Oshawa': 'Barrie',
}

# Approximate lat/lon for new cities (for area_map)
CITY_COORDS = {
    'Newmarket': (44.0592, -79.4613),
    'Aurora': (44.0065, -79.4504),
    'East Gwillimbury': (44.0833, -79.4333),
    'Bradford West Gwillimbury': (44.1167, -79.5667),
    'Balfour Beach': (44.3833, -79.3500),
    'Barrie': (44.3894, -79.6903),
    'Gilford Beach': (44.4167, -79.4000),
}

def replace_precomputed():
    json_path = ROOT / 'data' / 'precomputed.json'
    data = json.loads(json_path.read_text())

    # 1. top_cities: replace city names, re-aggregate counts
    city_counts = {}
    for old_city, count in data['top_cities']['data']:
        new_city = CITY_MAP.get(old_city, old_city)
        city_counts[new_city] = city_counts.get(new_city, 0) + count
    data['top_cities']['data'] = sorted(city_counts.items(), key=lambda x: -x[1])

    # 2. conditions_by_city: replace + re-aggregate
    cbc_agg = {}
    for city, cond, cnt in data['conditions_by_city']['data']:
        new_city = CITY_MAP.get(city, city)
        key = (new_city, cond)
        cbc_agg[key] = cbc_agg.get(key, 0) + cnt
    data['conditions_by_city']['data'] = [[c, cond, cnt] for (c, cond), cnt in cbc_agg.items()]

    # 3. age_hist_by_city: replace + re-aggregate
    ahbc_agg = {}
    for city, age_range, cnt in data['age_hist_by_city']['data']:
        new_city = CITY_MAP.get(city, city)
        key = (new_city, age_range)
        ahbc_agg[key] = ahbc_agg.get(key, 0) + cnt
    data['age_hist_by_city']['data'] = [[c, ar, cnt] for (c, ar), cnt in ahbc_agg.items()]

    # 4. medications_by_city: replace + re-aggregate
    mbc_agg = {}
    for city, med, cnt in data['medications_by_city']['data']:
        new_city = CITY_MAP.get(city, city)
        key = (new_city, med)
        mbc_agg[key] = mbc_agg.get(key, 0) + cnt
    data['medications_by_city']['data'] = [[c, m, cnt] for (c, m), cnt in mbc_agg.items()]

    # 5. area_map: replace + merge + update coords
    area_agg = {}
    for entry in data['area_map']:
        old_city = entry['area']
        new_city = CITY_MAP.get(old_city, old_city)
        if new_city not in area_agg:
            lat, lon = CITY_COORDS.get(new_city, (entry['lat'], entry['lon']))
            area_agg[new_city] = {'area': new_city, 'lat': lat, 'lon': lon, 'count': 0}
        area_agg[new_city]['count'] += entry['count']
    data['area_map'] = list(area_agg.values())

    # Update summary
    data['summary']['total_cities'] = len(city_counts)

    json_path.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    print(f'✓ Updated {json_path}')
    print(f'  New cities: {sorted(city_counts.keys())}')

def replace_clinic_csvs():
    clinic_dir = ROOT / 'data' / 'clinics'
    for csv_path in clinic_dir.glob('*.csv'):
        df = pd.read_csv(csv_path)
        if 'neighbourhood' in df.columns:
            df['neighbourhood'] = df['neighbourhood'].map(lambda x: CITY_MAP.get(x, x))
            df.to_csv(csv_path, index=False)
            print(f'✓ Updated {csv_path.name}')

if __name__ == '__main__':
    replace_precomputed()
    replace_clinic_csvs()
    print('\n✓ All files updated. Run `python scripts/embed_data.py` to refresh HTML.')
