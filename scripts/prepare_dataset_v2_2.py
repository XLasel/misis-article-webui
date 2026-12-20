"""Create webui-v2.2 from v2.1 by the pre-registered rules in docs/DATA_RULES_v2.2.md.

R1  drop a box when < MIN_FRAC of its pixels change by more than PIX_THRESH vs the normal twin
R2  exclude the whole pair when an anomalous image has no box left
R3  clipped_content box := full original element (visible remainder + clipped-off part)

Images are copied unchanged; only labels, COCO, metadata and stats change. v2.1 is verified
against its manifest first and never modified. Requires numpy and Pillow.
"""
import argparse
import csv
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image

from verify_dataset import verify

PROJECT = Path(__file__).resolve().parents[1]
VERSION = 'webui-v2.2'
PIX_THRESH = 24
MIN_FRAC = 0.01
BAND_MAX = 0.05  # boxes with MIN_FRAC <= frac < BAND_MAX go to the human review list


def write_csv(path, rows, fields):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def write_utf8(path, text):
    with path.open('w', encoding='utf-8', newline='\n') as f:
        f.write(text)


def clip_rect(x, y, w, h, W, H):
    x0, y0 = max(0.0, x), max(0.0, y)
    x1, y1 = min(float(W), x + w), min(float(H), y + h)
    return x0, y0, max(0.0, x1 - x0), max(0.0, y1 - y0)


def changed_frac(C, rect):
    x, y, w, h = rect
    reg = C[int(y):int(np.ceil(y + h)), int(x):int(np.ceil(x + w))]
    return float(reg.mean()) if reg.size else 0.0


def process_box(an, cls, C, W, H):
    """Return (new_bbox, frac, note)."""
    x, y, w, h = an['bbox']
    if cls != 'clipped_content':
        rect = (x, y, w, h)
        return rect, changed_frac(C, rect), ''
    f = 1 - an['attributes']['param'] / 100
    cands = {'bottom': clip_rect(x, y, w, h / f, W, H), 'right': clip_rect(x, y, w / f, h, W, H)}
    side, rect = max(cands.items(), key=lambda kv: changed_frac(C, kv[1]))
    return rect, changed_frac(C, rect), f'clip_side={side}'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', type=Path, default=PROJECT / 'data/processed/webui-v2.1')
    ap.add_argument('--source-manifest', type=Path, default=PROJECT / 'data/manifests/webui-v2.1.files.csv')
    ap.add_argument('--out', type=Path, default=PROJECT / 'data/processed/webui-v2.2')
    ap.add_argument('--manifests', type=Path, default=PROJECT / 'data/manifests')
    a = ap.parse_args()
    src, out, man = a.data.resolve(), a.out.resolve(), a.manifests.resolve()
    for name in (f'{VERSION}.files.csv', f'{VERSION}.changes.csv', f'{VERSION}.snapshot.json', f'{VERSION}.review_band.csv'):
        if (man / name).exists():
            raise SystemExit(f'Manifest output exists; choose a new --manifests directory: {name}')
    if out.exists():
        raise SystemExit(f'Output exists; choose a new directory: {out}')
    res = verify(src, a.source_manifest)
    if not res['matches_import']:
        raise SystemExit('Source differs from its manifest: ' + json.dumps(res['errors'][:10]))

    classes = (src / 'classes.txt').read_text(encoding='utf-8').splitlines()
    with (src / 'metadata.csv').open(newline='', encoding='utf-8') as f:
        rd = csv.DictReader(f)
        fields, rows = rd.fieldnames, list(rd)
    meta = {r['file']: r for r in rows}

    cocos, changes, band, excluded_pairs = {}, [], [], {}
    new_anns = {}  # (split, file_name) -> list of (cls_idx, bbox)
    for sp in ('train', 'val', 'test'):
        co = json.loads((src / 'annotations' / f'instances_{sp}.json').read_text(encoding='utf-8'))
        cocos[sp] = co
        images = {im['id']: im for im in co['images']}
        by_img = defaultdict(list)
        for an in co['annotations']:
            by_img[an['image_id']].append(an)
        keep_ids = set()
        for iid, anns in sorted(by_img.items()):
            fa = images[iid]['file_name']
            A = np.asarray(Image.open(src / 'images' / sp / fa).convert('RGB')).astype(np.int16)
            N = np.asarray(Image.open(src / 'images' / sp / fa.replace('_a.', '_n.')).convert('RGB')).astype(np.int16)
            C = np.abs(A - N).max(axis=2) > PIX_THRESH
            H, W = C.shape
            kept = []
            for an in anns:
                cls = classes[an['category_id'] - 1]
                rect, frac, note = process_box(an, cls, C, W, H)
                base = dict(split=sp, file=fa, ann_id=an['id'], cls=cls, role=an['attributes']['element_role'],
                            changed_frac=round(frac, 4), bbox_v2_1=json.dumps(an['bbox']))
                if frac < MIN_FRAC:
                    changes.append({**base, 'action': 'R1_box_removed', 'bbox_v2_2': '', 'note': note})
                    continue
                if cls == 'clipped_content':
                    an['attributes']['bbox_v2_1'] = an['bbox']
                    an['bbox'] = [round(v, 1) for v in rect]
                    an['area'] = round(an['bbox'][2] * an['bbox'][3], 1)
                    changes.append({**base, 'action': 'R3_clipped_box_full_element',
                                    'bbox_v2_2': json.dumps(an['bbox']), 'note': note})
                if frac < BAND_MAX:
                    band.append({**base, 'bbox_v2_2': json.dumps(an['bbox']), 'human_visible': '', 'comment': ''})
                kept.append(an)
                keep_ids.add(an['id'])
            if not kept:
                excluded_pairs[meta[f'images/{sp}/{fa}']['pair_id']] = sp
            new_anns[(sp, fa)] = kept
        co['annotations'] = [an for an in co['annotations'] if an['id'] in keep_ids]

    for pid, sp in sorted(excluded_pairs.items()):
        for lab in ('n', 'a'):
            changes.append(dict(split=sp, file=f'{pid}_{lab}.jpg', ann_id='', cls='', role='', changed_frac='',
                                bbox_v2_1='', action='R2_pair_excluded', bbox_v2_2='', note='no visible box left'))

    kept_rows = [r for r in rows if r['pair_id'] not in excluded_pairs]
    out.mkdir(parents=True)
    (out / 'annotations').mkdir()
    for r in kept_rows:
        rel = Path(r['file'])
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / rel, out / rel)
        lab_rel = Path('labels') / r['split'] / (rel.stem + '.txt')
        (out / lab_rel).parent.mkdir(parents=True, exist_ok=True)
        W, H = int(r['width']), int(r['height'])
        if r['label'] == 'normal':
            shutil.copy2(src / lab_rel, out / lab_rel)
            continue
        anns = new_anns[(r['split'], rel.name)]
        lines = []
        for an in anns:
            x, y, w, h = an['bbox']
            lines.append(f"{an['category_id'] - 1} {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}")
        write_utf8(out / lab_rel, '\n'.join(lines) + '\n')
        names = sorted({classes[an['category_id'] - 1] for an in anns})
        r['n_anomalies'] = str(len(anns))
        r['classes'] = '|'.join(names)

    by_split = defaultdict(Counter)
    for r in kept_rows:
        by_split[r['split']][r['label']] += 1
    boxes = {n: Counter() for n in classes}
    area_pcts = defaultdict(list)
    kept_files = {Path(r['file']).name for r in kept_rows}
    for sp, co in cocos.items():
        co['images'] = [im for im in co['images'] if im['file_name'] in kept_files]
        ids = {im['id']: im for im in co['images']}
        co['annotations'] = [an for an in co['annotations'] if an['image_id'] in ids]
        co['info']['derived_version'] = VERSION
        for an in co['annotations']:
            n = classes[an['category_id'] - 1]
            boxes[n][sp] += 1
            im = ids[an['image_id']]
            area_pcts[n].append(100 * an['bbox'][2] * an['bbox'][3] / (im['width'] * im['height']))
        write_utf8(out / 'annotations' / f'instances_{sp}.json', json.dumps(co, ensure_ascii=False))
    write_csv(out / 'metadata.csv', kept_rows, fields)
    write_utf8(out / 'classes.txt', '\n'.join(classes) + '\n')
    yaml = '# Pass this YAML by absolute filename; paths are relative to its directory.\n'
    yaml += 'train: images/train\nval: images/val\ntest: images/test\nnames:\n'
    yaml += ''.join(f'  {i}: {n}\n' for i, n in enumerate(classes))
    write_utf8(out / 'data.yaml', yaml)
    total = sum(sum(v.values()) for v in boxes.values())
    stats = {'version': VERSION, 'status': 'invisible_boxes_removed_manual_review_pending',
             'rules': 'docs/DATA_RULES_v2.2.md', 'images': len(kept_rows), 'by_split': by_split,
             'boxes_per_class': boxes, 'total_boxes': total,
             'paired_pages': len({r['pair_id'] for r in kept_rows if r['subset'] == 'paired'}),
             'extra_normal_images': sum(r['subset'] == 'extra_normal' for r in kept_rows),
             'anomalies_per_image': Counter(r['n_anomalies'] for r in kept_rows if r['label'] == 'anomalous'),
             'median_box_area_pct_of_image': {n: round(median(v), 2) for n, v in area_pcts.items()},
             'changes': Counter(c['action'] for c in changes), 'review_band_boxes': len(band)}
    for field in ('page_type', 'design_style', 'device', 'language'):
        stats[field] = Counter(r[field] for r in kept_rows)
    write_utf8(out / 'stats.json', json.dumps(stats, ensure_ascii=False, indent=2) + '\n')
    ch_fields = ['split', 'file', 'ann_id', 'cls', 'role', 'changed_frac', 'action', 'bbox_v2_1', 'bbox_v2_2', 'note']
    write_csv(out / 'changes.csv', changes, ch_fields)
    write_utf8(out / 'README.md',
        f'# WebUI v2.2\n\nПроизводная от v2.1 по правилам `docs/DATA_RULES_v2.2.md` (R1–R3). '
        f'{len(kept_rows)} изображений, {total} рамок. Исключено пар по R2: {len(excluded_pairs)}. '
        'Изображения не изменялись; изменены только разметка и метаданные. Журнал — `changes.csv`. '
        'Ручная проверка не завершена. COCO category_id 1..9, YOLO 0..8.\n')
    file_rows = [{'path': p.relative_to(out).as_posix(), 'bytes': p.stat().st_size,
                  'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}
                 for p in sorted(out.rglob('*')) if p.is_file()]
    man.mkdir(parents=True, exist_ok=True)
    fm = man / f'{VERSION}.files.csv'
    write_csv(fm, file_rows, ['path', 'bytes', 'sha256'])
    write_csv(man / f'{VERSION}.changes.csv', changes, ch_fields)
    write_csv(man / f'{VERSION}.review_band.csv', band, list(band[0]) if band else ['file'])
    write_utf8(man / f'{VERSION}.snapshot.json', json.dumps({
        'dataset_id': VERSION, 'parent': 'webui-v2.1',
        'source_manifest_sha256': hashlib.sha256(a.source_manifest.read_bytes()).hexdigest(),
        'manifest_sha256': hashlib.sha256(fm.read_bytes()).hexdigest(), 'files': len(file_rows),
        'rules': {'pix_thresh': PIX_THRESH, 'min_frac': MIN_FRAC, 'doc': 'docs/DATA_RULES_v2.2.md'},
        'excluded_pairs': excluded_pairs, 'images': len(kept_rows), 'boxes': total,
        'changes': stats['changes'], 'status': stats['status'], 'split_counts': by_split},
        ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'images': len(kept_rows), 'boxes': total, 'split_counts': by_split,
                      'excluded_pairs': len(excluded_pairs), 'changes': stats['changes'],
                      'review_band': len(band)}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
