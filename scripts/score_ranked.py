"""Recompute AP101 from true-positive ranks, or rebuild the ranks from CPU validation outputs."""
import argparse
import json
import math
from statistics import mean

from score_val_geometry import ROOT, COCO, VERSIONS, iou, load_targets, require, sha

OUT = ROOT / 'results/val-ranked'
RAW = ROOT / 'reports/val-ranked'
CUTS = range(50, 100, 5)
KEYS = ('remainder', 'whole')
CLIP = 'clipped_content'
MODELS = [f'{v}_s{s}' for v in VERSIONS for s in range(3)]


def tp_ranks(predictions, targets):
    """One reference per image for this class. Tied scores keep file and output order."""
    ordered = sorted(((name, p) for name in sorted(predictions) for p in predictions[name]),
                     key=lambda item: -item[1][1])
    hits = {cut: {} for cut in CUTS}
    for rank, (name, p) in enumerate(ordered, 1):
        if name in targets:
            overlap = iou(p[2:], targets[name])
            for cut in CUTS:
                if overlap >= cut / 100:
                    hits[cut].setdefault(name, rank)
    return [list(row.values()) for row in hits.values()]


def ap101(ranks, n, total):
    """False positives appear as gaps before true positives. Unattained recall has precision zero."""
    require(0 < n and len(ranks) <= n and ranks == sorted(set(ranks)) and
            all(type(r) is int and 1 <= r <= total for r in ranks), 'Invalid ranks')
    precision = [(i + 1) / r for i, r in enumerate(ranks)]
    for i in range(len(ranks) - 2, -1, -1):
        precision[i] = max(precision[i], precision[i + 1])
    # Smallest k with k/n >= recall/100. At 0 use the first point on the envelope.
    indices = [max(1, (n * recall + 99) // 100) - 1 for recall in range(101)]
    return mean(precision[i] if i < len(ranks) else 0 for i in indices)


def extract():
    from predict_val_geometry import HASHES

    run = RAW / 'run.json'
    journal = json.loads(run.read_text())
    previous = ROOT / 'results/val-geometry'
    reference = json.loads((previous / 'run.json').read_text())
    require(journal['split'] == 'val' and journal['keep_all_returned'] and not journal['code']['dirty']
            and journal['annotations_sha256'] == sha(COCO) == reference['annotations_sha256']
            and journal['manifest_sha256'] == reference['manifest_sha256']
            and journal['settings'] == dict(reference['settings'], conf=.001)
            and journal['page_threshold'] == .03 and journal['checkpoints'] == HASHES, 'Bad journal')
    targets, clip_id, images = load_targets()
    classes = {c['id']: c['name'] for c in json.loads(COCO.read_text())['categories']}
    require(len(classes) == 9 and classes[clip_id] == CLIP, 'Wrong classes')
    receipts = {'journal_sha256': sha(run), 'files': {}}
    data = {}
    for model, weight in sorted(HASHES.items()):
        file = RAW / (model + '.json')
        raw = json.loads(file.read_text())
        version = raw['training_dataset'].removeprefix('webui-')
        seed = raw['training_seed']
        pred = raw['predictions']
        require(f'yolo26s_{version}_960_s{seed}' == model and raw['run_sha256'] == sha(run)
                and raw['weights_sha256'] == weight and pred.keys() == images, f'Wrong file: {model}')
        for boxes in pred.values():
            require(len(boxes) <= 300 and all(len(p) == 6 and all(map(math.isfinite, p)) and
                    p[0] in classes and .001 <= p[1] <= 1 and p[4] >= p[2] and p[5] >= p[3]
                    for p in boxes), 'Bad output')
        receipts['files'][model] = dict(started=raw['started'], finished=raw['finished'], sha256=sha(file))
        # Keep zero-area outputs as false positives. Ground-truth boxes have positive area.
        receipts['files'][model]['zero_area'] = [
            [im, p] for im, ps in pred.items() for p in ps if p[4] == p[2] or p[5] == p[3]]
        row = data[f'{version}_s{seed}'] = {}
        for cid, name in classes.items():
            subset = {im: [p for p in ps if p[0] == cid] for im, ps in pred.items()}
            truth = {im: t[cid] for im, t in targets.items() if cid in t}
            row[name] = dict(n=len(truth), total=sum(map(len, subset.values())),
                             whole=tp_ranks(subset, {im: a['bbox'] for im, a in truth.items()}))
            if cid == clip_id:
                boxes = {im: a['attributes']['bbox_v2_1'] for im, a in truth.items()}
                row[name]['remainder'] = tp_ranks(subset, boxes)
    # One row per class and model keeps the checked-in replay compact and diffable.
    blocks = []
    for model, stats in data.items():
        rows = [f'    "{name}": ' + json.dumps(row, separators=(',', ':')) for name, row in stats.items()]
        blocks.append('  "' + model + '": {\n' + ',\n'.join(rows) + '\n  }')
    return {'run.json': run.read_text(), 'receipt.json': json.dumps(receipts, indent=2) + '\n',
            'tp_ranks.json': '{\n' + ',\n'.join(blocks) + '\n}\n'}


def check_previous():
    """Optional raw comparison. Score-only replay does not require the earlier raw files."""
    receipt = json.loads((ROOT / 'results/val-geometry/receipt.json').read_text())
    previous = RAW.with_name('val-geometry')
    for model, meta in receipt['prediction_files'].items():
        old = previous / (model + '.json')
        require(sha(old) == meta['sha256'], f'Bad original file: {model}')
        new = json.loads((RAW / old.name).read_text())['predictions']
        filtered = {im: [p for p in ps if p[1] >= .03] for im, ps in new.items()}
        require(filtered == json.loads(old.read_text())['predictions'], f'Changed outputs: {model}')
    print('All predictions at 0.03 match the original run')


def aggregate(data):
    require(set(data) == set(MODELS), 'Missing model')
    sizes = {k: v['n'] for k, v in data[MODELS[0]].items()}
    require(sum(sizes.values()) == 259 and len(sizes) == 9 and sizes[CLIP] == 42, 'Wrong denominator')
    by_model = {}
    for model, classes in data.items():
        require({k: v['n'] for k, v in classes.items()} == sizes, 'Unpaired references')
        by_model[model] = {}
        for key in KEYS:
            aps = {}
            for name, row in classes.items():
                ranks = row[key if name == CLIP else 'whole']
                require(len(ranks) == len(CUTS), 'Missing IoU threshold')
                aps[name] = [ap101(r, row['n'], row['total']) for r in ranks]
            by_model[model][key] = dict(clip50=aps[CLIP][0], clip75=aps[CLIP][5],
                                        clip50_95=mean(aps[CLIP]), map50_95=mean(map(mean, aps.values())))
    averages = {v: {k: {m: mean(by_model[f'{v}_s{s}'][k][m] for s in range(3))
                for m in by_model[MODELS[0]][k]} for k in KEYS} for v in VERSIONS}
    delta = {k: {m: averages['v2.2'][k][m] - val for m, val in averages['v2.1'][k].items()} for k in KEYS}
    return dict(split='val', sizes=sizes, iou_percent=list(CUTS), recall_levels=101, floor=.001,
                by_model=by_model, averages=averages, delta=delta)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extract', action='store_true')
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--compare-previous', action='store_true')
    options = parser.parse_args()
    if options.compare_previous:
        check_previous()
    files = extract() if options.extract else {'tp_ranks.json': (OUT / 'tp_ranks.json').read_text()}
    results = aggregate(json.loads(files['tp_ranks.json']))
    files['eval_ranked.json'] = json.dumps(results, indent=2) + '\n'
    for name, content in files.items():
        if options.check:
            require((OUT / name).read_text() == content, f'Mismatch: {name}')
        else:
            OUT.mkdir(exist_ok=True, parents=True)
            (OUT / name).write_text(content)
    print(json.dumps(results['delta'], indent=2))
