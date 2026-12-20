"""Frozen transfer experiment. No DOM, URLs or labels go into the predictors."""
import json
import subprocess

from run_reference import YOLO, code_identity, environment, now
from reference_input import dump, rgb
from ru_trial import model, pt
from screen_trial import pair
from screen_methods import fuse
from ru_methods import select
from shift_baseline import raw_diff
from natural_score import (OUT, ROOT, INPUTS, FRAMES, PAIRS, read, require, sha,
                           check_manifest, score, summary)

import cv2
import numpy as np
import torch

LOCAL = ROOT/'reports/native/data'


def common(a, b):
    h, w = map(min, zip(a.shape[:2], b.shape[:2]))
    return a[:h, :w].copy(), b[:h, :w].copy()


def padded(a):
    h, w = a.shape[:2]
    return cv2.copyMakeBorder(a, 0, (-h) % 32, 0, (-w) % 32, cv2.BORDER_CONSTANT, value=0)


def one(net, img):
    result = net.predict(img[:, :, ::-1].copy(), imgsz=960, conf=.01, rect=True,
                         device='cpu', verbose=False, save=False)[0]
    require(tuple(result.orig_shape) == img.shape[:2], 'wrong input size')
    return [[int(c), p, x, y, r-x, b-y] for x, y, r, b, p, c in result.boxes.data.cpu().tolist()]


def two(models, a, b):
    a, b = common(a, b)
    h, w = a.shape[:2]
    out, rule, _, _, _ = pair(a, b)
    raw = raw_diff(a, b)
    if raw:
        x, y, r, v = raw[0]
    out.update(diff=[x, y, r-x, v-y] if raw else None)
    inp = pt.input_pair(padded(a), padded(b))
    groups = dict(plain=[], hybrid=[], fusion=[])
    for net, layers, info in models:
        features = pt.extract(net, inp)
        boxes = pt.infer(net.model[-1], layers, features, w, h)[0]
        plain, _, hybrid = select(boxes, info['threshold'], out['geo'])
        groups['plain'].append(plain)
        groups['hybrid'].append(hybrid)
        groups['fusion'].append(fuse((out['screen'], rule), boxes))
    return dict(size=[w, h], rule=rule, pred={**{k:[v] for k, v in out.items()}, **groups})


def trial():
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.use_deterministic_algorithms(True)
    code = code_identity()
    require(code['commit'] and not code['dirty'], 'Freeze code and manifest first')
    manifest = read(INPUTS['manifest'])
    check_manifest(manifest)
    hashes = {k:sha(path) for k,path in INPUTS.items()}
    for target in manifest:
        for key in FRAMES:
            require(sha(LOCAL/f"{target['id']}_{key}.png") == target[key]['sha256'], 'input hash')
    meta = dict(started=now(), code=code, inputs=hashes, environment=environment(),
                settings=dict(device='cpu', threads=4, conf=.01, cutoff=.03, imgsz=960, rect=True,
                              paired=dict(conf=.001, iou=.7, max_det=300, align='top-left',
                                          pad='right/bottom zero to stride 32', low=.03)))
    meta['environment'].update(cpu=subprocess.getoutput('sysctl -n machdep.cpu.brand_string'),
                               numpy=np.__version__, opencv=cv2.__version__)
    selected = read(INPUTS['selection'])['selected']
    checkpoint = ROOT/selected['weights']
    require(sha(checkpoint) == selected['weights_sha256'] and selected['image_level_conf'] == .03,
            'single detector or confidence')
    detector = YOLO(str(checkpoint))
    freeze = read(INPUTS['freeze'])
    models = [model(seed, freeze) for seed in range(3)]
    meta.update(weights=dict(yolo=sha(checkpoint), paired=[x[2] for x in models]),
                classes=list(detector.names.values()))
    print(meta['classes'], flush=True)
    records = []
    for case in manifest:
        name = case['id']
        frames = {k:rgb(LOCAL/f'{name}_{k}.png') for k in FRAMES}
        require(all(a.shape == (case[k]['height'], case[k]['width'], 3)
                    for k,a in frames.items()), 'wrong viewport')
        single = {k:one(detector, a) for k,a in frames.items()}
        paired = {k:two(models, frames[i], frames[j]) for k,(i,j) in PAIRS.items()}
        records.append(dict(id=name, single=single, paired=paired))
        print(name, flush=True)
    controls = []
    data = ROOT/'reports/fresh/data'
    for ref in read(INPUTS['controlled']):
        paths = [data/f"{ref['id']}_{k}.png" for k in ('base', 'shift')]
        require(all(sha(path)==ref[key]['sha256'] for key,path in zip(('base','shift'), paths)),
                'control hash')
        a,b = map(rgb, paths)
        require(a.shape == b.shape == (800,1280,3), 'control pair size')
        changes = raw_diff(a,b)
        controls.append(dict(id=ref['id'], bounds=changes[0] if changes else None))
    dump(OUT/'extent.json', controls)
    meta.update(extent=sha(OUT/'extent.json'))
    scores = summary(score(manifest, records), records, controls)
    (OUT/'rows.json').write_text(json.dumps(records, allow_nan=False, separators=(',',':'))+'\n')
    meta.update(finished=now(), rows=sha(OUT/'rows.json'))
    dump(OUT/'run.json', meta)
    dump(OUT/'scores.json', scores)


if __name__ == '__main__':
    trial()
