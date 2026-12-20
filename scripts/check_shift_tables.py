"""Recompute the two Shift120 tables in the TeX paper from paired outcomes, offline."""
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results' / 'paired'
ARMS = {
    'single': 'YOLO26n, один кадр',
    'pair': 'YOLO26n, два кадра',
    'delta': 'YOLO26n, два кадра и карта разности',
    'raw_diff': 'Рамка изменённых пикселей',
    'movement': 'Корреляция контуров',
}
THRESHOLD = .03


def design():
    # The archive has no participant data, screenshots, answer keys or original text.
    if (OUT / 'design.json').exists():
        return json.loads((OUT / 'design.json').read_text('utf-8'))
    manifest = json.loads((OUT / 'benchmark' / 'manifest.json').read_text('utf-8'))
    return [{k: row[k] for k in ('id', 'axis', 'px', 'cue', 'role')} for row in manifest]


def verify(tex):
    strata, labels = defaultdict(list), []
    for row in sorted(design(), key=lambda r: r['id']):
        strata[row['axis'], row['px'], row['cue']].append(row['id'])
        if row['role'] == 'label':
            labels.append(row['id'])
    pages = {p for ids in strata.values() for p in ids}
    if len(pages) != 120 or len(labels) != 24 or len(strata) != 12 or any(len(v) != 10 for v in strata.values()):
        raise ValueError('Unexpected design')
    scores = defaultdict(dict)
    strict_successes, strict_alarms = defaultdict(int), defaultdict(int)
    with (OUT / 'challenge.csv').open(encoding='utf-8', newline='') as stream:
        for r in csv.DictReader(stream):
            model, page = r['model'], r['id']
            if page in scores[model]:
                raise ValueError('Repeated page')
            hit, visible, alarm = (float(r[k]) >= THRESHOLD for k in ('target', 'visible', 'benign'))
            # Sensitivity analysis at the higher confidence threshold, pooled over three runs.
            arm = model.split('_s')[0]
            strict_alarm = float(r['benign']) >= .15
            strict_alarms[arm] += strict_alarm
            strict_successes[arm] += float(r['target']) >= .15 and not strict_alarm
            scores[model][page] = (hit, alarm, hit and not alarm, visible, visible and not alarm)
    if len(scores) != 11 or any(rows.keys() != pages for rows in scores.values()):
        raise ValueError('Incomplete outputs')

    if (strict_successes['pair'], strict_successes['single'], strict_alarms['pair']) != (42, 12, 291):
        raise ValueError('Check outcomes at confidence 0.15')

    def check_row(name, values):
        row = ' & '.join([name, *values]) + r' \\'
        if tex.splitlines().count(row) != 1:
            raise ValueError(f'Check printed values for {row}')

    def decimal(value):
        return f'{value:.1f}'.replace('.', ',')

    for arm, name in ARMS.items():
        models = [arm] if arm in ('raw_diff', 'movement') else [f'{arm}_s{i}' for i in range(3)]
        totals = [sum(t[j] for m in models for t in scores[m].values()) for j in (0, 1, 2)]
        values = [str(n) if len(models) == 1 else decimal(n / 3) for n in totals]
        check_row(name, values + [decimal(100 * totals[2] / (120 * len(models))) + r'\%'])
        if arm in ('pair', 'movement'):
            for i, m in enumerate(models):
                label = name if len(models) == 1 else f'{name}, повтор {i}'
                check_row(label, [str(sum(scores[m][p][j] for p in labels)) for j in (0, 3, 2, 4)])

    # Resample complete scenarios in each design cell, preserving all three runs.
    diff = {p: mean(scores[f'pair_s{i}'][p][2] - scores[f'single_s{i}'][p][2]
                    for i in range(3)) for p in pages}
    rng = random.Random(20261219)
    groups = [[diff[p] for p in ids] for ids in strata.values()]
    samples = sorted(sum(sum(rng.choices(v, k=len(v))) for v in groups) / 120 for _ in range(10000))
    interval = [round(samples[k], 6) for k in (249, 9749)]
    result = (round(mean(diff.values()), 6), interval)
    if result != (-.025, [-.063889, .013889]):
        raise ValueError(f'Unexpected primary contrast {result}')
    if r'\ensuremath{-}6,39 до +1,39' not in tex:
        raise ValueError('Check reported interval')
    return result


if __name__ == '__main__':
    print('OK: Shift120 table rows and stratified contrast', verify((ROOT / 'tests/fixtures/pr42-tables.tex').read_text('utf-8')))
