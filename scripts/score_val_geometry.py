"""Score paired val predictions. Use --extract for local raw outputs, --check for tracked counts."""
import argparse
import csv
import hashlib
import io
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'reports/val-geometry'
OUT = ROOT / 'results/val-geometry'
COCO = ROOT / 'data/processed/webui-v2.2/annotations/instances_val.json'
SEED = 12122026
BOOT = 10000
CLIP = ('old50', 'new50', 'old75', 'new75')
FIELDS = ('pair', 'version', 'seed', 'targets', 'normal_boxes', 'changed_boxes', 'matched', *CLIP)
VERSIONS = ('v2.1', 'v2.2')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def iou(pred, box):
    """Prediction in continuous xyxy, reference in COCO xywh."""
    x1, y1, x2, y2 = pred
    x, y, w, h = box
    inter = max(0, min(x2, x+w) - max(x1, x)) * max(0, min(y2, y+h) - max(y1, y))
    return inter / ((x2-x1)*(y2-y1) + w*h - inter)


def best_iou(preds, cls, box):
    return max((iou(p[2:], box) for p in preds if p[0] == cls), default=0.0)


def load_targets():
    co = json.loads(COCO.read_text())
    names = {r['id']: r['file_name'] for r in co['images']}
    require(len(names) == len(set(names.values())) == 292, 'Unexpected val size')
    clip_id, = [c['id'] for c in co['categories'] if c['name'] == 'clipped_content']
    targets = defaultdict(dict)
    for a in co['annotations']:
        name = names[a['image_id']]
        cls = a['category_id']
        require(name.endswith('_a.jpg') and cls not in targets[name],
                'This matching rule requires one target per class per changed page')
        targets[name][cls] = a
    require(set(names.values()) == {p[:-5] + suffix for p in targets for suffix in ('a.jpg', 'n.jpg')},
            'Broken page pairs')
    return targets, clip_id, set(names.values())


def page_stats(name, targets, clip_id, pred):
    boxes = pred[name]
    matches = sum(best_iou(boxes, c, a['bbox']) >= .5 for c, a in targets.items())
    row = dict(pair=name[:-6], targets=len(targets), normal_boxes=len(pred[name[:-5]+'n.jpg']),
               changed_boxes=len(boxes), matched=matches)
    if clip_id in targets:
        ann = targets[clip_id]
        for key, rect in [('old', ann['attributes']['bbox_v2_1']), ('new', ann['bbox'])]:
            overlap = best_iou(boxes, clip_id, rect)
            for cut in (50, 75):
                row[key + str(cut)] = int(overlap >= cut / 100)
    return row


def extract():
    from predict_val_geometry import HASHES

    # Only val targets and frozen val predictions are read here.
    journal = RAW / 'run.json'
    run = json.loads(journal.read_text())
    require(run['split'] == 'val' and run['page_threshold'] == .03 and not run['code']['dirty']
            and run['annotations_sha256'] == sha(COCO) and run['checkpoints'] == HASHES, 'Bad provenance')
    targets, clip, names = load_targets()
    overlaps = []
    for annotations in targets.values():
        if clip in annotations:
            ann = annotations[clip]
            x, y, w, h = ann['attributes']['bbox_v2_1']
            overlaps.append(iou([x, y, x+w, y+h], ann['bbox']))
    records = io.StringIO()
    writer = csv.DictWriter(records, fieldnames=FIELDS, lineterminator='\n')
    writer.writeheader()
    logs = {}
    for model, weight in sorted(HASHES.items()):
        file = RAW / f'{model}.json'
        obj = json.loads(file.read_text())
        version = obj['training_dataset'].removeprefix('webui-')
        seed = obj['training_seed']
        pred = obj['predictions']
        require(f'yolo26s_{version}_960_s{seed}' == model and obj['run_sha256'] == sha(journal)
                and obj['weights_sha256'] == weight and pred.keys() == names, f'Wrong input: {model}')
        for boxes in pred.values():
            for b in boxes:
                require(len(b) == 6 and all(math.isfinite(x) for x in b) and b[0] in range(1, 10)
                        and .03 <= b[1] <= 1 and b[4] > b[2] and b[5] > b[3], 'Bad prediction')
        logs[model] = dict(started=obj['started'], finished=obj['finished'], sha256=sha(file))
        for name, t in sorted(targets.items()):
            writer.writerow(dict(version=version, seed=seed, **page_stats(name, t, clip, pred)))
    require(len(overlaps) == 42, 'Wrong number of clipping annotations')
    info = {'prediction_files': logs, 'run_sha256': sha(journal), 'target_iou': {
        'min': min(overlaps), 'median': median(overlaps), 'max': max(overlaps),
        'at_least_50': sum(v >= .50 for v in overlaps), 'at_least_75': sum(v >= .75 for v in overlaps)}}
    return {'pairs.csv': records.getvalue(), 'run.json': journal.read_text(),
            'receipt.json': json.dumps(info, indent=2) + '\n'}


def counts(rows):
    return {
        'flag_normal': sum(r['normal_boxes'] > 0 for r in rows),
        'flag_changed': sum(r['changed_boxes'] > 0 for r in rows),
        'localized_any': sum(r['matched'] > 0 for r in rows),
        'localized_all': sum(r['matched'] == r['targets'] for r in rows),
        'pair_success': sum(r['success'] for r in rows),
        'matched_targets': sum(r['matched'] for r in rows),
        'all_predictions': sum(r['changed_boxes'] + r['normal_boxes'] for r in rows),
        'unmatched_predictions': sum(r['changed_boxes'] + r['normal_boxes'] - r['matched'] for r in rows),
        **{k: sum(r[k] for r in rows if k in r) for k in CLIP},
    }


def bootstrap(values):
    # First average the three paired deltas on EACH page. Resample pages, preserving all six models.
    rng = random.Random(SEED)
    n = len(values)
    draws = sorted(sum(rng.choices(values, k=n)) / n for _ in range(BOOT))
    return {'n': n, 'mean': round(sum(values) / n, 6),
            'p025_p975': [round(draws[i], 6) for i in (249, 9749)]}


def aggregate(pairs):
    runs = {(v, s): {} for v in VERSIONS for s in range(3)}
    for row in csv.DictReader(io.StringIO(pairs)):
        run = runs[row['version'], int(row['seed'])]
        pid = row['pair']
        r = {k: int(row[k]) for k in FIELDS[3:] if row[k] != ''}
        require(pid not in run and 0 <= r['matched'] <= min(r['targets'], r['changed_boxes'])
                and r['normal_boxes'] >= 0 and r['targets'] > 0, 'Invalid pair row')
        require(not (r.keys() & set(CLIP)) or
                all(0 <= r[k+'75'] <= r[k+'50'] <= 1 for k in ('old', 'new')), 'Invalid clipping row')
        r['success'] = int(r['matched'] > 0 and not r['normal_boxes'])
        run[pid] = r
    base = runs[VERSIONS[0], 0]
    shape = lambda rows: {p: (r['targets'], 'old50' in r) for p, r in rows.items()}
    require(all(shape(run) == shape(base) for run in runs.values()), 'Unpaired runs')
    clipped = sorted(p for p, r in base.items() if 'old50' in r)
    require((len(base), len(clipped), sum(r['targets'] for r in base.values())) == (146, 42, 259),
            'Wrong denominators')
    metrics = {f'{v}_s{s}': counts(run.values()) for (v, s), run in runs.items()}
    deltas = {}
    for k in ('success', *CLIP, 'cross75'):
        def outcome(r):
            return r['new75'] - r['old75'] if k == 'cross75' else r[k]
        ids = sorted(base) if k == 'success' else clipped
        ds = [sum(outcome(runs['v2.2', s][p]) - outcome(runs['v2.1', s][p])
                  for s in range(3)) / 3 for p in ids]
        deltas[k] = bootstrap(ds)
    return {'split': 'val', 'pairs': len(base), 'targets': 259, 'clipped_targets': len(clipped),
            'confidence': .03, 'by_model': metrics,
            'exploratory_bootstrap': {'unit': 'pair, averaging fixed seeds before resampling',
                'draws': BOOT, 'seed': SEED, 'direction': 'v2.2 minus v2.1, proportions',
                'cross75': 'training delta at new75 minus training delta at old75',
                'estimates': deltas}, 'pairs_sha256': hashlib.sha256(pairs.encode()).hexdigest()}


def sensitivity(pairs):
    """Post hoc subsets defined only by annotations and the R3 audit, never predictions."""
    records = list(csv.DictReader(io.StringIO(pairs)))
    candidates = {r['pair'] for r in records if r['old50'] != ''}
    source = ROOT / 'docs/research/label_visibility_v2.1.csv'
    with source.open(newline='') as f:
        labels = defaultdict(list)
        for r in csv.DictReader(f):
            if r['split'] == 'val':
                labels[r['file'][:-6]].append(r['cls'])
    single = {p for p in candidates if labels[p] == ['clipped_content']}
    audit = json.loads((ROOT / 'results/audit/eval_splits_r3.json').read_text())['r3']['val']
    unstable = set()
    for trial in audit['sensitivity'].values():
        unstable.update(x['file'][:-6] for x in trial['changed_side'])
        unstable.update(name[:-6] for name in trial['would_drop'])
    require(len(candidates) == 42 and unstable <= candidates, 'R3 scope mismatch')

    def group(page_ids):
        entries = {}
        for v in VERSIONS:
            entries[v] = {}
            for k in ('old75', 'new75'):
                entries[v][k] = [
                    sum(int(r[k]) for r in records if r['pair'] in page_ids
                        and r['version'] == v and int(r['seed']) == seed) for seed in range(3)
                ]
        return dict(n=len(page_ids), hits_by_training_version=entries)

    return {'scope': 'Post hoc, IoU >= 0.75. Subsets may overlap. Seed order 0,1,2.',
            'single_original_target': group(single), 'stable_r3': group(candidates - unstable),
            'r3_excluded_pairs': sorted(unstable)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extract', action='store_true', help='use local prediction outputs')
    parser.add_argument('--check', action='store_true', help='verify committed summary')
    args = parser.parse_args()
    files = extract() if args.extract else {}
    if args.extract:
        pairs = files['pairs.csv']
    else:
        pairs = (OUT / 'pairs.csv').read_text()
    files['eval_geometry.json'] = json.dumps(aggregate(pairs), indent=2) + '\n'
    files['eval_sensitivity.json'] = json.dumps(sensitivity(pairs), indent=2) + '\n'
    if args.check:
        for name, content in files.items():
            require(content == (OUT / name).read_text(), 'Mismatch: ' + name)
        print('OK: 146 pairs, 42 clipped elements, six models')
    elif args.extract:
        OUT.mkdir(exist_ok=True, parents=True)
        for name, content in files.items():
            (OUT / name).write_text(content, encoding='utf-8')
    else:
        print(files['eval_geometry.json'], end='')


if __name__ == '__main__':
    main()
