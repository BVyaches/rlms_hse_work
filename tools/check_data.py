#!/usr/bin/env python3
"""Safely check local Stata metadata; does not load respondent records."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'raw'


def main() -> int:
    files = sorted(RAW.rglob('*.dta'))
    if not files:
        print('Нет .dta в data/raw/. Поместите официально полученный индивидуальный longitudinal файл RLMS-HSE.')
        return 2
    try:
        import pyreadstat
    except ImportError:
        print('Сначала установите requirements.txt: отсутствует pyreadstat.')
        return 2
    results = []
    for fp in files[:8]:
        try:
            _, meta = pyreadstat.read_dta(str(fp), metadataonly=True)
        except Exception as e:
            print(f'Не удалось прочитать метаданные {fp.name}: {type(e).__name__}')
            continue
        cols = [x.lower() for x in meta.column_names]
        def present(name):
            return name in cols
        candidates = [x for x in cols if 'j60_1' in x or 'j60.1' in x]
        item_count = sum('j445_' in x or 'j445.' in x for x in cols)
        results.append({
            'file': fp.name,
            'metadata_number_rows': int(meta.number_rows) if meta.number_rows is not None else None,
            'variables': len(cols),
            'idind': present('idind'),
            'year': present('year'),
            'wave_field_id_w': present('id_w'),
            'ever_attempt_candidates': candidates[:8],
            'personality_item_candidates_count': item_count,
        })
    if not results:
        print('Ни один .dta не открылся; нужен корректный RLMS-HSE Stata файл.')
        return 2
    output = ROOT / 'outputs' / 'metadata_check.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf8')
    for r in results:
        print(f"{r['file']}: {r['variables']} переменных; idind={r['idind']}; "
              f"year={r['year']}; J60.1={','.join(r['ever_attempt_candidates']) or 'NOT FOUND'}; "
              f"BigFive candidates={r['personality_item_candidates_count']}")
    print('Сохранены только метаданные: outputs/metadata_check.json')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
