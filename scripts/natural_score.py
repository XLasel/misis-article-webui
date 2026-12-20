"""Recompute the natural-layout transfer check from public coordinates (stdlib)."""
import argparse
import re
from collections import Counter
from statistics import mean, median
from urllib.parse import urlsplit

if __package__:
    from .ru_score import ROOT, iou, read, require, sha
else:
    from ru_score import ROOT, iou, read, require, sha

OUT = ROOT/'results/natural-layout'
INPUTS = dict(protocol=ROOT/'experiments/natural-layout/README.md', manifest=OUT/'manifest.json',
              controlled=ROOT/'results/screen-only/manifest.json',
              diagnostic=ROOT/'experiments/natural-layout/extent.md',
              freeze=ROOT/'results/price288/freeze.json', selection=ROOT/'results/final/selection.json',
              **{name:ROOT/f'scripts/{name}.py' for name in
                 ('natural_trial', 'ru_methods', 'screen_methods', 'screen_trial', 'price_trial',
                  'shift_baseline', 'reference_input', 'ru_trial', 'run_reference')})
FRAMES = ('bad', 'good', 'bad2', 'good2')
PAIRS = dict(first=('good','bad'), repeat=('good2','bad2'), control=('good','good2'))
KINDS = dict(clip=7, overlap=0)
METHODS = dict(diff=1, tight=1, geo=1, revised=1, compact=1, screen=1, plain=3, hybrid=3, fusion=3)


def check_manifest(cases):
    sites = set()
    for c in cases:
        host = urlsplit(c['url']).hostname.removeprefix('www.')
        require(host not in sites and re.fullmatch('[a-z0-9_-]+', c['id']), 'duplicate or id')
        sites.add(host)
        require(c['kind'] in KINDS and c['note'], 'missing label')
        for k in ('good', 'bad'):
            a, b = c[k], c[k+'2']
            require(all(a[f] == b[f] for f in ('width','height','scroll_y')), 'changed conditions')
        require(c['bad']['width'] != c['good']['width'], 'same width')
        for k, key in [('bad', 'box'), ('bad2', 'repeat_box')]:
            x,y,w,h = c[key]
            require(0 <= x < x+w <= c[k]['width'] and 0 <= y < y+h <= c[k]['height'],
                    'target outside viewport')
    require(cases and len(cases) == len(set(c['id'] for c in cases)), 'id count')


def top(boxes, truth, kind):
    eligible = sorted((b for b in boxes if b[1] >= .03), key=lambda b:-b[1])
    winner = eligible[0] if eligible else None
    best = max((iou(b[2:], truth) for b in eligible), default=0.)
    strict = max((iou(b[2:], truth) for b in eligible if b[0] == KINDS[kind]), default=0.)
    return dict(signal=bool(winner), iou=iou(winner[2:] if winner else None, truth),
                cls=winner[0] if winner else None, best=best, strict=strict,
                correct=bool(winner and winner[0] == KINDS[kind]), n=len(eligible))


def score(cases, rows):
    check_manifest(cases)
    outcomes = []
    for c,r in zip(cases, rows, strict=True):
        require(c['id'] == r['id'] and set(r['single']) == set(FRAMES), 'unmatched row')
        views = {}
        for label,(base,key) in PAIRS.items():
            ref = c['repeat_box' if label == 'repeat' else 'box']
            p = r['paired'][label]
            w,h = [min(c[base][f], c[key][f]) for f in ('width','height')]
            require(p['size'] == [w,h] and set(p['pred']) == set(METHODS), 'paired size or keys')
            metrics = {}
            for m, n in METHODS.items():
                group = p['pred'][m]
                require(len(group) == n, 'seeds')
                hits = [iou(v[:4] if v else None, ref) for v in group]
                metrics[m] = dict(signal=mean(int(v is not None) for v in group),
                                  iou=mean(hits), at50=mean(int(j>=.5) for j in hits),
                                  at25=mean(int(j>=.25) for j in hits))
            # The single-frame control uses 'good', never a cropped image.
            single = top(r['single']['good' if label=='control' else key], ref, c['kind'])
            metrics['yolo'] = dict(**single, at50=int(single['iou']>=.5), at25=int(single['iou']>=.25))
            views[label] = metrics
        outcomes.append(dict(id=c['id'], kind=c['kind'], **views))
        # Check both affected frames explicitly, even when the widths were reversed.
        outcomes[-1]['fits_common'] = all(
            rect[0]+rect[2]<=min(c['good']['width'],c['bad']['width']) and
            rect[1]+rect[3]<=min(c['good']['height'],c['bad']['height'])
            for rect in (c['box'], c['repeat_box']))
    return outcomes


def extent(rows, controls):
    grouped = {}
    for c, ref in zip(controls, read(INPUTS['controlled']), strict=True):
        require(c['id'] == ref['id'], 'control order')
        l,t,r,b = c['bounds'] or (0,0,0,0)
        require(0 <= l <= r <= 1280 and 0 <= t <= b <= 800, 'control area')
        grouped.setdefault(ref['site'], []).append((r-l)*(b-t)/(1280*800))
    require(len(grouped)==19 and len(controls)==304, 'control size')
    field = {}
    for r,c in zip(rows, read(INPUTS['manifest']), strict=True):
        views = {}
        for label,target in [('first','box'), ('repeat','repeat_box')]:
            p = r['paired'][label]
            w,h = p['size']
            x,y,a,b = p['pred']['diff'][0] or (0,0,0,0)
            require(0<=x<=x+a<=w and 0<=y<=y+b<=h, 'field area')
            u,v = sorted([a*b, c[target][2]*c[target][3]])
            views[label] = dict(share=a*b/(w*h), upper=u/v)
        field[c['id']] = views
    return dict(controlled=median(median(v) for v in grouped.values()),
                native=median(v['first']['share'] for v in field.values()),
                repeat=median(v['repeat']['share'] for v in field.values()),
                excluded=sum(v['first']['upper']<.5 for v in field.values()), per_site=field)


def summary(outcomes, rows, controls):
    counts = {}
    for m in ['yolo', *METHODS]:
        def total(view, key):
            return round(sum(c[view][m][key] for c in outcomes), 6)
        counts[m] = dict(signal=total('first','signal'), hit=total('first','at50'),
                         relaxed=total('first','at25'), repeat=total('repeat','at50'),
                         repeat_signal=total('repeat','signal'), control=total('control','signal'),
                         max_site_mean_iou=max(c['first'][m]['iou'] for c in outcomes))
    diag = {}
    for k in ('first','repeat'):
        results = [c[k]['yolo'] for c in outcomes]
        diag[k] = dict(candidates=sum(b['n'] for b in results), best=max(b['best'] for b in results),
                       strict_top=sum(b['correct'] and b['at50'] for b in results),
                       any_hit=sum(b['best'] >= .5 for b in results),
                       strict_any=sum(b['strict'] >= .5 for b in results))
    return dict(sites=len(outcomes), kinds=dict(Counter(c['kind'] for c in outcomes)),
                extent=extent(rows, controls), outside=[c['id'] for c in outcomes if not c['fits_common']], counts=counts, yolo=diag)


def verify():
    meta = read(OUT/'run.json')
    require(meta['inputs'] == {k:sha(path) for k,path in INPUTS.items()} and
            meta['rows'] == sha(OUT/'rows.json') and not meta['code']['dirty'], 'hash or code')
    freeze = read(INPUTS['freeze'])
    require(meta['weights']['yolo']==read(INPUTS['selection'])['selected']['weights_sha256']
            and meta['settings']['cutoff']==.03 and meta['settings']['imgsz']==960, 'YOLO26s')
    require(len(meta['weights']['paired']) == 3, 'weights')
    for seed, info in enumerate(meta['weights']['paired']):
        src = freeze['models'][f'pair_s{seed}']
        require(info == dict(seed=seed, threshold=freeze['thresholds'][f'B{seed}'],
                             projection=src['B']['checkpoint_sha256'], reference=src['pretrained_sha256']),
                'paired weights or operating point')
    require(meta['extent']==sha(OUT/'extent.json'), 'extent hash')
    rows = read(OUT/'rows.json')
    results = summary(score(read(OUT/'manifest.json'), rows), rows, read(OUT/'extent.json'))
    require(results == read(OUT/'scores.json'), 'scores')
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', required=True)
    parser.parse_args()
    print('Natural-layout sites verified:', verify()['sites'])
