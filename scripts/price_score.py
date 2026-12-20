"""Replay paired Price288 from compact per-page confidence scores, standard library only."""
import argparse
import csv
import hashlib
import io
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/price288'
MODELS = ('movement',) + tuple(f'{a}{s}' for s in range(3) for a in 'FAB')
METRICS = ('alert', 'hit', 'text', 'joint', 'joint_text')
GROUPS = ('tight', 'medium', 'wide')


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def pages(rows):
    require(len(rows) == len({r['id'] for r in rows}) == 288, 'Page count')
    require(len({v for r in rows for v in r['sha256'].values()}) == 1152, 'Repeated image')
    require(len({r['family'] for r in rows}) == 12, 'Leaking family')
    for split, n in [('train', 4), ('val', 2), ('test', 6)]:
        data = [r for r in rows if r['split'] == split]
        require(len(data) == n*24 and len({r['family'] for r in data}) == n, 'Split')
        for fam in {r['family'] for r in data}:
            part = [r for r in data if r['family'] == fam]
            require(Counter(r['padding'] for r in part) == {k:8 for k in GROUPS}, 'Padding')
            require({(r['dx'], r['dy'], r['digits']) for r in part} ==
                    {(d,0,k) if axis else (0,d,k) for k in [1,3] for d in (-36,-24,-12,12,24,36)
                     for axis in (0,1)}, 'Incomplete factorial design')
    for r in rows:
        require(set(r['sha256']) == {'base','shift','edit','both'}, 'Images')
        old, new = r['price_before'],r['price_after']
        require(len(old)==len(new) and all(a==b or (a.isdigit() and b.isdigit()) for a,b in zip(old,new)), 'Digits')
        require(sum(x != y for x,y in zip(r['price_before'], r['price_after'])) == r['digits'], 'Price')
        for key in ('bbox','text_bbox'):
            a,b = r['before_'+key],r[key]
            require(a[2:] == b[2:] and (b[0]-a[0], b[1]-a[1]) == (r['dx'], r['dy']), 'Shift')
    return {r['id']:r for r in rows}


def dump_scores(path, scores):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator='\n')
    w.writerow(['model','id',*METRICS])
    for m in sorted(scores):
        for uid, p in sorted(scores[m].items()):
            w.writerow([m,uid,*(p[k] for k in METRICS)])
    path.write_text(buf.getvalue(), encoding='utf-8')


def load_scores(path, rows, split):
    data = {m:{} for m in MODELS}
    ids = {i for i,r in rows.items() if r['split'] == split}
    with path.open(encoding='utf-8') as f:
        for x in csv.DictReader(f):
            uid, m = x['id'], x['model']
            require(uid in ids and uid not in data[m], 'Unknown or duplicate observation')
            data[m][uid] = {k:float(x[k]) for k in METRICS}
            require(all(v==0 or .001 <= v <= 1 for v in data[m][uid].values()), 'Invalid confidence')
    require(all(set(obs)==ids for obs in data.values()), 'Missing observations')
    return data


def counts(obs, t):
    def flag(k, clean=False):
        return sum(x[k] >= t and (not clean or x['alert'] < t) for x in obs.values())
    return dict(n=len(obs), alerts=flag('alert'), hits=flag('hit'), success=flag('hit',True),
                text_hits=flag('text'), text_success=flag('text',True), both_hits=flag('joint'),
                both_success=flag('joint',True), both_text_hits=flag('joint_text'),
                both_text_success=flag('joint_text',True))


def choose(obs):
    require(len(obs)==48, 'Thresholds require the complete validation set')
    candidates = {.001, math.nextafter(1.,2.)} | {r['hit'] for r in obs.values() if r['hit']>0}
    def rank(t):
        c = counts(obs,t)
        return c['success'], -c['alerts'], c['hits'], t
    return max((t for t in candidates if counts(obs,t)['alerts']<=2), key=rank)


def thresholds(val):
    return {m:(1. if m=='movement' else choose(obs)) for m,obs in val.items()}


def evaluate(test, cuts, rows):
    def measure(sample):
        return {m:counts({i:x for i,x in obs.items() if i in sample}, cuts[m]) for m,obs in test.items()}

    def delta(result, key):
        return 100*mean((result['B'+s][key]-result['A'+s][key])/result['A'+s]['n'] for s in '012')

    ids = set(test['movement'])
    groups = sorted({rows[i]['family'] for i in ids})
    total = measure(ids)
    per_family = {g:measure([i for i in ids if rows[i]['family']==g]) for g in groups}
    omitted = {g:delta(measure([i for i in ids if rows[i]['family']!=g]),'success') for g in groups}
    differences = {k:delta(total,k) for k in ['success','hits','alerts','both_success','text_success']}
    alarms = mean(total['B'+s]['alerts']/total['B'+s]['n'] for s in '012')
    return dict(overall=total, by_family=per_family,
                by_padding={g:measure([i for i in ids if rows[i]['padding']==g]) for g in GROUPS},
                by_digits={str(g):measure([i for i in ids if rows[i]['digits']==g]) for g in (1,3)},
                B_minus_A_pp=differences, B_alert_rate=alarms,
                family_effect_pp={g:delta(c,'success') for g,c in per_family.items()},
                leave_one_family_out_pp=omitted,
                meets_primary_criteria=(differences['success']>=5 and differences['hits']>=-5 and alarms<=.05))


def replay():
    rows = pages(read(OUT/'manifest.json'))
    seal = read(OUT/'freeze.json')
    run = read(OUT/'run.json')
    require(sha(OUT/'manifest.json') == seal['manifest_sha256'] == run['manifest_sha256'], 'Manifest')
    require(sha(OUT/'freeze.json')==run['freeze_sha256'], 'Thresholds changed')
    require(sha(OUT/'val.csv')==seal['val_sha256'] and sha(OUT/'test.csv')==run['test_sha256'], 'Scores')
    val = load_scores(OUT/'val.csv', rows, 'val')
    test = load_scores(OUT/'test.csv', rows, 'test')
    cuts = thresholds(val)
    require(cuts==seal['thresholds'], 'Threshold selection')
    require(seal['validation']=={m:counts(x,cuts[m]) for m,x in val.items()}, 'Validation')
    return dict(selected=evaluate(test,cuts,rows), fixed_003=evaluate(test,dict.fromkeys(test,.03),rows))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--check',action='store_true')
    args = ap.parse_args()
    result = replay()
    path = OUT/'eval_price.json'
    if args.check:
        require(read(path)==result,'Results differ')
    else:
        path.write_text(json.dumps(result, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    print('Price288 OK',result['selected']['B_minus_A_pp'])
