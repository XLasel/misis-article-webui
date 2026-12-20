"""Evaluate a trained detector with one protocol for every model.

    # model/threshold selection — val only, as often as needed
    python -m webui_anomaly.evaluate --weights runs/X/weights/best.pt --split val
    # final report — test, once per run; the threshold must come from the val report
    python -m webui_anomaly.evaluate --weights runs/X/weights/best.pt --split test --final \
        --conf-from runs/X/eval_val.json

Reports:
  * mAP50, mAP50-95 and per-class AP with the number of ground-truth boxes (Ultralytics validator);
  * image-level screening: share of normal pages with any detection (false alarm rate) and share of
    anomalous pages with any detection, at a grid of confidence thresholds, with Wilson 95% CIs;
  * on val: the threshold maximising Youden's J (TPR - FPR) at image level, which test must reuse;
  * latency per image on the current device.
"""
import argparse
import json
import math
import os
import time
from collections import Counter
from pathlib import Path

from .provenance import PROJECT, code_identity, dataset_identity, environment, now

# Fine steps at the low end: the Youden optimum of a cautious detector can sit below 0.05.
GRID = [0.01, 0.02, 0.03, 0.04] + [round(0.05 * i, 2) for i in range(1, 20)]


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--weights', required=True, type=Path)
    ap.add_argument('--data', type=Path, help='dataset dir; default: the one recorded in run.json')
    ap.add_argument('--split', choices=['val', 'test'], default='val')
    ap.add_argument('--final', action='store_true', help='required for test')
    ap.add_argument('--conf-from', type=Path, help='val report whose selected threshold is used on test')
    ap.add_argument('--imgsz', type=int, help='default: training imgsz from run.json')
    ap.add_argument('--device', default=None)
    a = ap.parse_args()

    run_dir = a.weights.resolve().parents[1]
    run = json.loads((run_dir / 'run.json').read_text(encoding='utf-8')) if (run_dir / 'run.json').exists() else {}
    data_dir = Path(os.path.abspath(a.data or PROJECT / run.get('dataset', {}).get('path', '')))
    if not (data_dir / 'data.yaml').is_file():
        raise SystemExit(f'No data.yaml in {data_dir}; pass the dataset folder with --data')
    imgsz = a.imgsz or run.get('resolved_train_args', {}).get('imgsz', 960)
    out = run_dir / f'eval_{a.split}.json'
    selected_conf = None
    if a.split == 'test':
        if not a.final or not a.conf_from:
            raise SystemExit('Test is evaluated once, with --final and a threshold from the val report (--conf-from)')
        if out.exists():
            raise SystemExit(f'Test already evaluated for this run: {out}. Do not re-run test after changes.')
        selected_conf = json.loads(a.conf_from.read_text(encoding='utf-8'))['image_level']['selected_conf']

    from ultralytics import YOLO
    model = YOLO(str(a.weights))
    names = model.names
    m = model.val(data=str(data_dir / 'data.yaml'), split=a.split, imgsz=imgsz, device=a.device, plots=True,
                  project=str(run_dir), name=f'val_{a.split}', exist_ok=True)
    gt = Counter()
    for lab in (data_dir / 'labels' / a.split).glob('*.txt'):
        for line in lab.read_text().split('\n'):
            if line.strip():
                gt[int(line.split()[0])] += 1
    per_class = {}
    for i, c in enumerate(m.box.ap_class_index):
        per_class[names[int(c)]] = {'gt_boxes': gt[int(c)], 'AP50': round(float(m.box.ap50[i]), 4),
                                    'AP50-95': round(float(m.box.ap[i]), 4)}

    imgs = sorted((data_dir / 'images' / a.split).glob('*.jpg'))
    max_conf, times = {}, []
    model.predict(str(imgs[0]), imgsz=imgsz, device=a.device, verbose=False)  # warm-up, not timed
    for p in imgs:
        t0 = time.perf_counter()
        r = model.predict(str(p), imgsz=imgsz, conf=min(GRID), device=a.device, verbose=False)[0]
        times.append(time.perf_counter() - t0)
        max_conf[p.name] = float(r.boxes.conf.max()) if len(r.boxes) else 0.0
    normal = [v for k, v in max_conf.items() if k.endswith('_n.jpg')]
    anom = [v for k, v in max_conf.items() if k.endswith('_a.jpg')]
    grid = []
    for t in GRID:
        fa, hit = sum(v >= t for v in normal), sum(v >= t for v in anom)
        grid.append({'conf': t, 'false_alarm_rate': round(fa / len(normal), 4), 'fa_ci95': wilson(fa, len(normal)),
                     'anomalous_detected_rate': round(hit / len(anom), 4), 'det_ci95': wilson(hit, len(anom))})
    if selected_conf is None:
        selected_conf = max(grid, key=lambda g: g['anomalous_detected_rate'] - g['false_alarm_rate'])['conf']
    at_sel = min(grid, key=lambda g: abs(g['conf'] - selected_conf))
    times.sort()
    report = {
        'split': a.split, 'final': a.final, 'evaluated_utc': now(), 'weights': str(a.weights), 'imgsz': imgsz,
        'dataset': dataset_identity(data_dir), 'code': code_identity(), 'environment': environment(),
        'box': {'mAP50': round(float(m.box.map50), 4), 'mAP50-95': round(float(m.box.map), 4),
                'precision': round(float(m.box.mp), 4), 'recall': round(float(m.box.mr), 4), 'per_class': per_class},
        'image_level': {'n_normal': len(normal), 'n_anomalous': len(anom),
                        'selected_conf': selected_conf,
                        'selection': 'Youden J on val' if a.split == 'val' else f'from {a.conf_from}',
                        'at_selected': at_sel, 'grid': grid},
        'latency_ms': {'median': round(1000 * times[len(times) // 2], 1),
                       'p95': round(1000 * times[int(0.95 * (len(times) - 1))], 1),
                       'note': 'batch 1, includes image loading and pre/post-processing, after one warm-up call'},
    }
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    if a.split == 'test' and (run_dir / 'run.json').exists():
        run['test_evaluated'] = now()
        (run_dir / 'run.json').write_text(json.dumps(run, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    print(json.dumps({'out': str(out), 'box': {k: report['box'][k] for k in ('mAP50', 'mAP50-95')},
                      'image_level_at_selected': at_sel}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
