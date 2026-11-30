#!/usr/bin/env python3
"""Run one bounded local Codex stage. Token counters are reactive, NOT billing limits.

No raw JSONL, prompt echo, model messages, or respondent rows are persisted.
On Windows, uses the resolved codex.cmd path to avoid WinError 2.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys
from threading import Timer

ROOT = Path(__file__).resolve().parents[1]
BUDGET = ROOT / 'outputs' / 'codex_budget.json'
STAGES = {
    '01': ('prompts/01_label_audit.md', 25_000000, 25, None),
    '02': ('prompts/02_eda_cohort.md', 40_000000, 45, 'docs/LABEL_AUDIT.md'),
    '03': ('prompts/03_fit_models.md', 45_000000, 30, 'data/derived/cohort.parquet'),
    '04': ('prompts/04_xai_notebook.md', 55_000000, 30, 'outputs/summary.json'),
}
OVERALL_BUDGET = 180_000000


def read_budget():
    if not BUDGET.exists():
        return {'total_observed_tokens': 0, 'runs': []}
    return json.loads(BUDGET.read_text(encoding='utf8'))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=sorted(STAGES))
    args = p.parse_args()
    prompt_path, cap, minutes, dependency = STAGES[args.stage]
    previous = read_budget()
    if previous['total_observed_tokens'] >= OVERALL_BUDGET:
        print('Общий наблюдаемый бюджет исчерпан. Не запускать новые стадии без решения пользователя.')
        return 3
    executable = shutil.which('codex')
    if not executable:
        print('Codex CLI не найден в PATH. Проверьте `where codex` и `codex --version`.')
        return 3
    if dependency and not (ROOT / dependency).exists():
        print(f'Не найден файл предыдущего этапа: {dependency}')
        return 3
    if not any((ROOT / 'data' / 'raw').rglob('*.dta')):
        print('Нет локального файла .dta в data/raw/.')
        return 3

    prompt = (ROOT / prompt_path).read_text(encoding='utf8')
    command = [executable, 'exec', '--sandbox',
               'workspace-write', '--json', '-']
    print(
        f'Этап {args.stage}: до {minutes} мин; ориентир {cap:,} наблюдаемых токенов.')
    print('Вывод модели не показывается и не записывается; сохраняются только счетчики.\n'
          'В случае зависания либо методологического блокера смотрите docs/STATUS.md.')
    proc = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            text=True, encoding='utf8', errors='replace', bufsize=1)
    assert proc.stdin and proc.stdout
    proc.stdin.write(prompt)
    proc.stdin.close()
    timed_out = {'yes': False}
    capped = False

    def kill_when_timeout():
        if proc.poll() is None:
            timed_out['yes'] = True
            proc.kill()

    timer = Timer(minutes * 60, kill_when_timeout)
    timer.daemon = True
    timer.start()
    counters = {'input': 0, 'output': 0,
                'cached_input': 0, 'observed': 0, 'turns': 0}
    try:
        for line in proc.stdout:
            try:
                event = json.loads(line)
            except (ValueError, TypeError):
                continue
            if event.get('type') == 'turn.completed':
                usage = event.get('usage') or {}
                x = int(usage.get('input_tokens', 0) or 0)
                y = int(usage.get('output_tokens', 0) or 0)
                z = int(usage.get('cached_input_tokens', 0) or 0)
                counters['input'] += x
                counters['output'] += y
                counters['cached_input'] += z
                counters['observed'] += x + y
                counters['turns'] += 1
                if counters['observed'] >= cap or previous['total_observed_tokens'] + counters['observed'] >= OVERALL_BUDGET:
                    capped = True
                    proc.kill()
                    break
        result_code = proc.wait()
    finally:
        timer.cancel()
        if proc.poll() is None:
            proc.kill()
            proc.wait()

    outcome = ('timeout' if timed_out['yes'] else 'token_cap' if capped
               else 'ok' if result_code == 0 else 'error')
    previous['total_observed_tokens'] += counters['observed']
    previous['runs'].append({'stage': args.stage, 'outcome': outcome,
                             'utc': datetime.now(timezone.utc).isoformat(), **counters})
    BUDGET.parent.mkdir(parents=True, exist_ok=True)
    BUDGET.write_text(json.dumps(
        previous, ensure_ascii=False, indent=2), encoding='utf8')
    print(f'Итог: {outcome}; наблюдаемые токены этапа {counters["observed"]:,}, '
          f'всего v2 {previous["total_observed_tokens"]:,}.')
    print('Проверьте docs/STATUS.md. Останов по лимиту может оставить незавершённые файлы.')
    return 0 if outcome == 'ok' else 3


if __name__ == '__main__':
    sys.exit(main())
