"""Rescore the reference experiment from compact page-level results, without GPU or images."""
import argparse
import csv
import hashlib
import io
import json
import math
import random
from collections import Counter, defaultdict
from statistics import mean

from score_val_geometry import ROOT, COCO, best_iou, load_targets, require, sha, iou

OUT = ROOT / 'results/paired'
RAW = ROOT / 'reports/paired'
TRAIN = '175c958ab4f88ec823127b10befa9c2049228bc7'
ARMS = ('single', 'pair', 'delta')
SEEDS = (0, 1, 2)
MODELS = [f'{arm}_s{s}' for s in SEEDS for arm in ARMS]
RULES = ['raw_diff', 'movement']
CONF = .03
DRAWS = 10000
RNG = 20261219
FIELDS = ('model', 'id', 'target', 'visible', 'any', 'benign', 'benign_align', 'reverse_hit', 'reverse_any')
VAL_FIELDS = ('model', 'id', 'n', 'matched', 'alert', 'normal', 'kind', 'hit', 'boxes', 'normal_boxes')


def read(file):
    return json.loads(file.read_text(encoding='utf-8'))


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def table(rows, fields):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fields, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def training():
    models = {}
    manifest = sha(ROOT / 'data/manifests/webui-v2.2.files.csv')
    for s in SEEDS:
        receipt = read(OUT / 'training' / f's{s}.json')
        require(receipt['kernel'] == f'katerinbulgakova/webui-reference-v22-s{s}/1', 'Wrong source version')
        for arm in ARMS:
            m = f'{arm}_s{s}'
            folder = OUT / 'training' / m
            run = read(folder / 'run.json')
            cfg, env = run['settings'], run['environment']
            require(sha(folder/'run.json') == receipt['runs'][m] and run['arm'] == arm and run['seed'] == cfg['seed'] == s
                    and run['code']['commit'] == TRAIN and not run['code']['dirty']
                    and run['manifest_sha256'] == manifest and not run['smoke'] and not run['test_evaluated']
                    and run['split'] == 'val' and not run.get('final') and len(run['box']['per_class']) == 9
                    and env['gpus'] == ['Tesla T4'] and env['ultralytics'] == '8.4.207'
                    and env['torch'] == '2.11.0+cu130' and env['albumentations'] is None
                    and cfg['imgsz'] == 960 and cfg['epochs'] == 60 and cfg['batch'] == 16
                    and sha(folder/'results.csv') == run['csv_sha256']
                    and len((folder/'results.csv').read_text().splitlines()) == 61, f'Invalid run {m}')
            if models:
                other = next(iter(models.values()))
                require(cfg == dict(other['settings'], seed=s) and run['predict'] == other['predict']
                        and run['pretrained_sha256'] == other['pretrained_sha256']
                        and run['parameters'] == other['parameters'], 'Settings differ')
            models[m] = run
        require(len({models[f'{a}_s{s}']['initial_state_sha256'] for a in ARMS}) == 1, 'Unmatched initial states')
    require(len({r['initial_state_sha256'] for r in models.values()}) == 3, 'Duplicated seed')
    require(len({r['weights_sha256'] for r in models.values()}) == 9, 'Repeated weights')
    return models


def check_boxes(boxes, dimensions=None):
    for b in boxes:
        require(len(b) == 6 and all(math.isfinite(x) for x in b) and b[0] in range(1, 10)
                and .001 <= b[1] <= 1 and b[4] >= b[2] and b[5] >= b[3], 'Bad detection')
        # Clipping to the viewport can collapse a prediction onto its boundary.
        # Keep the original score for any-alert counts. Its intersection area is zero.
        for axis in (0, 1):
            low, high = b[2+axis], b[4+axis]
            if dimensions is not None:
                require(0 <= low <= high <= dimensions[axis], 'Box outside screenshot')
            if low == high:
                require(dimensions is not None and low in (0, dimensions[axis]), 'Empty interior box')
    return boxes


def val_rows(models):
    with (ROOT / 'data/manifests/webui-v2.2.files.csv').open() as f:
        (expected,) = [row['sha256'] for row in csv.DictReader(f) if row['path']=='annotations/instances_val.json']
    require(sha(COCO) == expected, 'Wrong val annotations')
    targets, _, names = load_targets()
    sizes = {img['file_name']:(img['width'], img['height']) for img in read(COCO)['images']}
    for m, info in models.items():
        file = RAW / f"s{info['seed']}/out" / m / 'predictions.json'
        require(sha(file) == info['predictions_sha256'], 'Wrong T4 predictions')
        pred = read(file)
        require(pred.keys() == names, 'Wrong val pages')
        pred = {n: [b for b in check_boxes(rows, sizes[n]) if b[1] >= CONF] for n, rows in pred.items()}
        for name, gt in sorted(targets.items()):
            boxes = pred[name]
            hits = {c for c, a in gt.items() if best_iou(boxes, c, a['bbox']) >= .5}
            kind = ''
            if 3 in gt:
                kind = 'shift' if abs(gt[3]['attributes']['param']) >= 14 else 'rotation'
            controls = pred[name[:-5]+'n.jpg']
            yield dict(model=m, id=name[:-6], n=len(gt), matched=len(hits), alert=int(bool(boxes)),
                       normal=int(bool(controls)), kind=kind, hit=int(3 in hits),
                       boxes=len(boxes), normal_boxes=len(controls))


def confidence(boxes, ref):
    return max((b[1] for b in boxes if b[0] == 3 and iou(b[2:], ref) >= .5), default=0.)


def observation(model, row, outputs):
    size = row['width'], row['height']
    pos, neg = check_boxes(outputs['after'], size), check_boxes(outputs['benign'], size)
    repaired = check_boxes(outputs['repaired'], size)
    return dict(model=model, id=row['id'], target=confidence(pos, row['bbox']),
                visible=confidence(pos, row['visible_bbox']), any=max((b[1] for b in pos), default=0.),
                benign=max((b[1] for b in neg), default=0.),
                benign_align=max((b[1] for b in neg if b[0] == 3), default=0.),
                reverse_hit=confidence(repaired, row['before_bbox']),
                reverse_any=max((b[1] for b in repaired), default=0.))


def extract(models, cases):
    raw = RAW / 'predictions'
    logs, rows = {}, []
    for m in RULES + MODELS:
        log = logs[m] = read(raw / (m + '_receipt.json'))
        pred = raw / (m + '.json')
        require(log['predictions_sha256'] == sha(pred), 'Wrong challenge predictions')
        predictions = read(pred)
        require(predictions.keys() == cases.keys(), 'Unexpected challenge IDs')
        rows.extend(observation(m, r, predictions[i]) for i, r in cases.items())
    return {'inference.json': json.dumps(logs, indent=2) + '\n',
            'validation.csv': table(val_rows(models), VAL_FIELDS), 'challenge.csv': table(rows, FIELDS)}


def verify_logs(logs, models):
    require(logs.keys() == set(MODELS + RULES), 'Missing inference receipts')
    manifest = sha(OUT / 'benchmark/manifest.json')
    generation = read(OUT / 'benchmark/generation.json')
    require(generation['manifest_sha256'] == manifest and not generation['code']['dirty']
            and not generation['quick'], 'Invalid benchmark provenance')
    template = logs[MODELS[0]]
    for m, info in logs.items():
        expected = models[m]['weights_sha256'] if m in models else sha(ROOT/'scripts/shift_baseline.py')
        cfg = info['settings']
        require(info['name'] == m and info['source_sha256'] == expected
                and cfg == template['settings'] and cfg['conf'] == .001 and cfg['device'] == 'cpu'
                and cfg['imgsz'] == 960 and not cfg['augment'] and not info['code']['dirty']
                and info['code'] == template['code'] and info['environment'] == template['environment']
                and manifest == info['manifest_sha256'] and info['split'] == 'challenge'
                and not info['test_evaluated'] and info['benchmark'] == 'shift120', f'Bad inference record {m}')


def validation(data, models):
    rows = {m:{} for m in MODELS}
    for r in csv.DictReader(io.StringIO(data)):
        page = rows[r['model']]
        for k in ('n', 'matched', 'alert', 'normal', 'hit', 'boxes', 'normal_boxes'):
            r[k] = int(r[k])
        require(r['id'] not in page and 0 <= r['hit'] <= min(1, r['matched']) and r['matched'] <= r['n']
                and r['boxes'] >= r['matched'] and r['normal_boxes'] >= 0
                and r['normal'] == bool(r['normal_boxes']) and r['alert'] == bool(r['boxes'])
                and (not r['hit'] or r['kind']), 'Corrupt validation pair')
        page[r['id']] = r
    output = {}
    for m, group in rows.items():
        pages = group.values()
        require(group.keys() == rows[MODELS[0]].keys() and sum(r['n'] for r in pages) == 259
                and Counter(r['kind'] for r in pages) == {'':112, 'shift':14, 'rotation':20},
                'Wrong val denominator')
        box = models[m]['box']
        output[m] = dict(map50_95=round(box['map50_95'], 6), map50=round(box['map50'], 6),
                         alignment_ap=round(box['per_class']['misalignment'], 6),
                         shifts=sum(r['hit'] for r in pages if r['kind']=='shift'),
                         rotations=sum(r['hit'] for r in pages if r['kind']=='rotation'),
                         targets=sum(r['matched'] for r in pages), alerts=sum(r['alert'] for r in pages),
                         boxes=sum(r['boxes']+r['normal_boxes'] for r in pages),
                         unmatched=sum(r['boxes']+r['normal_boxes']-r['matched'] for r in pages),
                         false_alarms=sum(r['normal'] for r in pages),
                         success=sum(r['matched']>0 and not r['normal'] for r in pages))
    return {'pairs':146, 'confidence':CONF, 'runs':output,
            'mean':{a: {k:round(mean(output[f'{a}_s{s}'][k] for s in SEEDS),6)
                        for k in output[MODELS[0]]} for a in ARMS}}


def outcomes(r, threshold):
    found = int(r['target'] >= threshold)
    alarm = int(r['benign'] >= threshold)
    visible = int(r['visible'] >= threshold)
    return dict(success=found*(1-alarm), hit=found, alarm=alarm, visible_success=visible*(1-alarm),
                visible_hit=visible, any_signal=int(r['any'] >= threshold),
                alignment_alarm=int(r['benign_align'] >= threshold))


def read_scores(data, cases):
    scores = {m:{} for m in MODELS+RULES}
    for r in csv.DictReader(io.StringIO(data)):
        group = scores[r['model']]
        rec = {k: float(r[k]) for k in FIELDS[2:]}
        require(r['id'] not in group and 0 <= rec['benign_align'] <= rec['benign'] <= 1
                and 0 <= rec['reverse_hit'] <= rec['reverse_any'] <= 1
                and 0 <= rec['target'] <= rec['any'] <= 1 and 0 <= rec['visible'] <= rec['any'], 'Bad scores')
        group[r['id']] = rec
    require(all(g.keys() == cases.keys() for g in scores.values()), 'Unbalanced scores')
    return scores


def counts(rows):
    return {k:sum(r[k] for r in rows) for k in rows[0]}


def direction(scores):
    """Supplementary only. The repaired case is never a primary negative."""
    runs = {}
    for model, pages in scores.items():
        rows = []
        for r in pages.values():
            f, b = r['target'] >= CONF, r['reverse_hit'] >= CONF
            rows.append(dict(forward_alert=r['any'] >= CONF, reverse_alert=r['reverse_any'] >= CONF,
                             forward_hit=f, reverse_hit=b, both=f and b, neither=not (f or b),
                             forward_only=f and not b, reverse_only=b and not f))
        runs[model] = counts(rows)
    means = {a:{k:round(mean(runs[f'{a}_s{s}'][k] for s in SEEDS),5)
                for k in runs[MODELS[0]]} for a in ARMS}
    return dict(confidence=CONF, runs=runs, mean_counts=means)


def bootstrap(cells, values, draws=DRAWS):
    """Average over seeds first. Sample whole scenarios within each fixed design cell."""
    rng = random.Random(RNG)
    strata = [[values[i] for i in ids] for ids in cells.values()]
    n = len(values)
    samples = sorted(sum(sum(rng.choices(v, k=len(v))) for v in strata)/n for _ in range(draws))
    return dict(delta=round(mean(values.values()),6),
                ci95=[round(samples[int(draws*.025)-1],6), round(samples[int(draws*.975)-1],6)])


def benchmark(scores, cases):
    cells = defaultdict(list)
    for i, case in sorted(cases.items()):
        cells[(case['axis'], case['px'], case['cue'])].append(i)
    require(len(cells)==12 and {len(v) for v in cells.values()}=={10}, 'Unbalanced design')
    report = dict(scenarios=len(cases), bootstrap_draws=DRAWS, bootstrap_seed=RNG, sensitivity={})
    for threshold in (.01, .03, .15):
        rows = {m:{i:outcomes(r, threshold) for i,r in g.items()} for m,g in scores.items()}
        totals = {m:counts(list(g.values())) for m,g in rows.items()}
        averages = {}
        for arm in ARMS:
            averages[arm] = {i:{k:mean(rows[f'{arm}_s{s}'][i][k] for s in SEEDS)
                                for k in totals[MODELS[0]]} for i in cases}
        report['sensitivity'][str(threshold)] = {
            'mean_counts': {a: {k:round(v,5) for k,v in counts(list(rs.values())).items()}
                            for a,rs in averages.items()}}
        if threshold != CONF:
            continue
        report.update(confidence=threshold, runs=totals, subgroups={}, contrasts={})
        for lhs,rhs in (('pair','single'), ('delta','pair'), ('delta','single')):
            def diff(i, key):
                return averages[lhs][i][key]-averages[rhs][i][key]
            summary = bootstrap(cells, {i:diff(i, 'success') for i in cases})
            summary['per_seed'] = [round((totals[f'{lhs}_s{s}']['success']-
                                          totals[f'{rhs}_s{s}']['success'])/len(cases),6) for s in SEEDS]
            report['contrasts'][lhs+'_minus_'+rhs] = summary
        for key in ('axis', 'px', 'cue', 'role'):
            for value in sorted({r[key] for r in cases.values()}):
                ids = [i for i,r in cases.items() if r[key]==value]
                report['subgroups'][f'{key}_{value}'] = dict(n=len(ids), **{
                    a:{k:round(mean(g[i][k] for i in ids),5) for k in ('hit','alarm','success','visible_hit')}
                    for a,g in {**averages, **{r:rows[r] for r in RULES}}.items()})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extract', action='store_true', help='use local prediction files')
    parser.add_argument('--check', action='store_true', help='verify the frozen report')
    args = parser.parse_args()
    models = training()
    cases = {r['id']:r for r in read(OUT/'benchmark/manifest.json')}
    files = extract(models, cases) if args.extract else {
        k:(OUT/k).read_text() for k in ('inference.json', 'validation.csv', 'challenge.csv')}
    verify_logs(json.loads(files['inference.json']), models)
    scores = read_scores(files['challenge.csv'], cases)
    result = dict(iou=.5, val=validation(files['validation.csv'], models),
                  challenge=benchmark(scores, cases), direction=direction(scores),
                  sources={k:digest(v) for k,v in files.items()},
                  runs={m:sha(OUT/'training'/m/'run.json') for m in MODELS})
    files['eval_reference.json'] = json.dumps(result, indent=2) + '\n'
    if args.check:
        require(all((OUT/k).read_text()==v for k,v in files.items()), 'Reference comparison mismatch')
        print('OK: 9 matched runs, 146 validation pairs, 120 fresh triplets, 2 image comparison rules')
    elif args.extract:
        for k,v in files.items():
            (OUT/k).write_text(v)
    else:
        print(files['eval_reference.json'])


if __name__ == '__main__':
    main()
