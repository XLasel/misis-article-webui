"""Apply the unchanged Shift120 decision rule to a paired set of static page copies."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
from types import FunctionType

if __package__:
    from .ru_score import ROOT, iou, read, require, sha
else:
    from ru_score import ROOT, iou, read, require, sha

OUT = ROOT / 'results/shift-prices'
MANIFEST = '2d042ec29a72b125c32561dd61e9519184a375c180a217d8f515663e6b9913c8'
SOURCE = ROOT / 'scripts/shift_baseline.py'
VIEWS = ('shift', 'edit', 'both')
METHODS = ('contours', 'no_thresholds', 'peak_only', 'margin_only')


def generate(folder):
    import numpy as np
    from PIL import Image
    if __package__:
        from . import shift_baseline as base
    else:
        import shift_baseline as base

    def override(func, **kwargs):
        return FunctionType(func.__code__, {**func.__globals__, **kwargs})

    def predict(func, a, b):
        boxes = func(a, b)
        if not boxes:
            return []
        (x, y, x2, y2), = boxes
        return [int(x), int(y), int(x2 - x), int(y2 - y)]

    raw = override(base._translation, MIN_CORRELATION=-np.inf, MIN_MARGIN=-np.inf)
    methods = (base.detect, override(base.detect, _translation=raw),
               override(base.detect, _translation=override(base._translation, MIN_MARGIN=-np.inf)),
               override(base.detect, _translation=override(base._translation, MIN_CORRELATION=-np.inf)))
    manifest = folder / 'manifest.json'
    require(sha(manifest) == MANIFEST, 'Wrong dataset manifest')
    result = []
    for case in read(manifest):
        row = {k: case[k] for k in ('id', 'site', 'element', 'dx', 'dy', 'digits')}
        for view in ('base', *VIEWS):
            path = folder / 'data' / (case['id'] + '_' + view + '.png')
            entry = case[view]
            require(sha(path) == entry['sha256'], f'Bad input {path.name}')
            with Image.open(path) as im:
                pixels = np.array(im.convert('RGB'))
            require(pixels.shape == (800, 1280, 3), 'Wrong frame size')
            row[view] = {k: entry[k] for k in ('sha256', 'line', 'block')}
            if view == 'base':
                before = pixels
                continue
            for key, fn in zip(METHODS, methods):
                row[view][key] = predict(fn, before, pixels)
        result.append(row)
    return result


def summarize(rows):
    sites = read(ROOT / 'experiments/screen-only/sites.json')
    require(len(rows) == len({r['id'] for r in rows}) == 304, 'Incomplete trial')
    names = {r['site'] for r in rows}
    require(len(names) == 19 and names <= set(sites), 'Unexpected sites')
    design = Counter((r['site'], r['element'], r['dx'], r['dy']) for r in rows)
    require(design == Counter((s, e, x, y) for s in names for e in (1, 2)
                              for d in (-12, -4, 4, 12) for x, y in ((d, 0), (0, d))), 'Unpaired design')
    for v in ('base', *VIEWS):
        require(len({r[v]['sha256'] for r in rows}) == (32 if v == 'base' else 304), 'Duplicate frame')
    require(Counter((r['site'], r['element'], r['digits']) for r in rows) ==
            Counter({(s, e, n): 4 for s in names for e in (1, 2) for n in (1, 3)}), 'Digits')
    for row in rows:
        for v in VIEWS:
            view = row[v]
            raw = view['no_thresholds']
            for method in METHODS:
                require(view[method] in ([], raw), 'Filter changed the predicted box')
            require(view['contours'] == (view['peak_only'] and view['margin_only']), 'Invalid filter')
        for v in ('shift', 'both'):
            for target in ('block', 'line'):
                x, y, w, h = row['base' if v == 'shift' else 'edit'][target]
                expected = [x + row['dx'], y + row['dy'], w, h]
                require(row[v][target] == expected, 'Unexpected geometry')
    summary = {}
    for method in METHODS:
        counts = {v + '_signals': sum(bool(r[v][method]) for r in rows) for v in VIEWS}
        for target in ('block', 'line'):
            paired = Counter(tuple(iou(r[v][method], r[v][target]) >= .5 for v in ('shift', 'both'))
                             for r in rows)
            counts[target] = dict(shift=paired[True, True]+paired[True, False],
                                  both=paired[True, True]+paired[False, True],
                                  lost=paired[True, False], gained=paired[False, True])
        counts['by_digits'] = {
            str(n): {v: sum(iou(r[v][method], r[v]['block']) >= .5 for r in rows if r['digits'] == n)
                     for v in ('shift', 'both')} for n in (1, 3)
        }
        summary[method] = counts
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    opts = parser.add_mutually_exclusive_group(required=True)
    opts.add_argument('--check', action='store_true')
    opts.add_argument('--frames', type=Path, help='Private directory with manifest.json and data/')
    args = parser.parse_args()
    cases, run = OUT / 'cases.json', OUT / 'run.json'
    if args.check:
        receipt = read(run)
        require(receipt['manifest'] == MANIFEST and receipt['method'] == sha(SOURCE)
                and receipt['script'] == sha(Path(__file__)) and receipt['cases'] == sha(cases),
                'Recorded source or case checksum differs')
        result = summarize(read(cases))
        require(result == receipt['summary'], 'Summary mismatch')
    else:
        rows = generate(args.frames)
        result = summarize(rows)
        cases.write_text('[\n' + ',\n'.join(json.dumps(r, separators=(',', ':')) for r in rows)
                         + '\n]\n', encoding='utf-8')
        receipt = dict(utc=datetime.now(timezone.utc).isoformat(),
                       base_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                       method=sha(SOURCE), script=sha(Path(__file__)), manifest=MANIFEST, cases=sha(cases),
                       checkpoint=None, seed=None, settings=dict(delta=24, support=16, iou=.5,
                       correlation=2**-.5, margin=.05, ablation='disable each correlation threshold separately and both together'),
                       hardware=platform.machine() + ' CPU', system=platform.platform(),
                       python=platform.python_version(), numpy=version('numpy'), pillow=version('Pillow'),
                       summary=result)
        run.write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
