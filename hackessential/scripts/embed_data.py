#!/usr/bin/env python3
"""
scripts/embed_data.py

Reads data/precomputed.json and replaces the `const D = {...};` line
in healthintel.html with the new data.

Usage:
    python scripts/embed_data.py
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).parent.parent
JSON_PATH = ROOT / 'data' / 'precomputed.json'
HTML_PATH = ROOT / 'healthintel.html'


def main():
    if not JSON_PATH.exists():
        print(f'ERROR: {JSON_PATH} not found. Run generate_gta_data.py first.')
        raise SystemExit(1)

    data = json.loads(JSON_PATH.read_text())
    compact = json.dumps(data, separators=(',', ':'), ensure_ascii=False)

    html = HTML_PATH.read_text(encoding='utf-8')

    # Replace the entire `const D = {...};` line (may span across chars on a single line)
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
    print(f'✓ Embedded precomputed.json into healthintel.html  (HTML now {size_kb:.0f} KB)')


if __name__ == '__main__':
    main()
