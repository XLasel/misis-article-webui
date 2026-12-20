"""Fixed paired predictions. Keep raw proposals and all screenshots local."""
import sys
import subprocess
from time import perf_counter
from statistics import median
import cv2
import numpy as np
import torch

from ru_trial import model, pt, now, environment, code_identity, VIEWS, ROOT
from ru_score import read, sha, require, FIELDS
from ru_methods import motion, geometry, select, transfer
from reference_input import dump, rgb
from screen_methods import edges, compact, region, fuse

OUT = ROOT/'results/screen-only'
PROTOCOL = ROOT/'experiments/screen-only'
FREEZE = ROOT/'results/price288/freeze.json'
SINGLE = ('tight', 'geo', 'revised', 'compact', 'screen', 'dom')
SEEDS = ('plain', 'hybrid', 'fusion')


def images(folder, name):
    frames = [rgb(folder/'data'/f'{name}_{k}.png') for k in ('base',)+VIEWS]
    require(all(x.shape == (800, 1280, 3) for x in frames), 'viewport')
    return frames[0], frames[1:]


def jpeg(frame):
    ok, raw = cv2.imencode('.jpg', cv2.cvtColor(frame, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, 85])
    require(ok, 'compression')
    return cv2.cvtColor(cv2.imdecode(raw, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def pair(before, after):
    previous = motion(before, after)
    ans = dict(geo=geometry(previous), tight=None, revised=None, compact=None, screen=None)
    if previous:
        x,y,r,b = previous[0]
        ans['tight'] = [x,y,r-x,b-y]
    start = perf_counter()
    obs = edges(before, after)
    rule = vector = None
    if obs:
        ans['screen'], rule = region(before, obs)
        ans['compact'] = compact(obs[1])
        vector = obs[2]
        ans['revised'] = geometry((obs[1], vector))
    return ans, rule, vector, previous, perf_counter()-start


def geometry_pass(folder, targets, dev):
    rows, times = [], []
    for r in targets:
        before, frames = images(folder, r['id'])
        pred = {m:[{}] for m in SINGLE}
        pred.update({m:[] for m in SEEDS})
        rule, vector, stress = {}, {}, {}
        if not dev:
            base85 = jpeg(before)
        for k, frame in zip(VIEWS, frames):
            a, rule[k], vector[k], prev, elapsed = pair(before, frame)
            times.append(elapsed)
            for m, box in a.items():
                pred[m][0][k] = box
            pred['dom'][0][k] = transfer(prev, r['base']['block'])
            if not dev:
                alt = pair(base85, jpeg(frame))[0]
                for m in ('compact','geo','screen'):
                    stress.setdefault(m, [{}])[0][k] = alt[m]
        rows.append(dict(id=r['id'], site=r['site'], dx=r['dx'], dy=r['dy'], digits=r['digits'],
                         **{k:{f:r[k][f] for f in FIELDS} for k in ('base',)+VIEWS},
                         rule=rule, vector=vector, pred=pred, jpeg=stress))
    return rows, median(times)*1000


def neural(folder, rows, seed, freeze, meta, dev):
    name = f'B{seed}'
    path = folder/'predictions'/f'{name}.json'
    path.parent.mkdir(exist_ok=True)
    if dev:
        weights = read(ROOT/'results/ru-pages/run.json')['weights'][name]
        require(sha(path)==weights['raw'], 'previous proposals')
        raw = read(path)
    else:
        net, layers, weights = model(seed, freeze)
        raw, times = {}, []
        for j,r in enumerate(rows):
            before, frames = images(folder, r['id'])
            start = perf_counter()
            feats = pt.extract(net, torch.cat([pt.input_pair(before,f) for f in frames]))
            raw[r['id']] = pt.infer(net.model[-1], layers, feats, 1280, 800)
            times.append((perf_counter()-start)/3)
            if (j+1)%40 == 0:
                print(now(), seed, j+1, flush=True)
        dump(path, raw)
        weights.update(raw=sha(path), median_inference_ms_per_pair=median(times)*1000)
    meta['weights'][name] = weights
    for row in rows:
        pred = row['pred']
        for m in SEEDS:
            pred[m].append({})
        for k, boxes in zip(VIEWS, raw[row['id']], strict=True):
            plain, _, hybrid = select(boxes, weights['threshold'], pred['geo'][0][k])
            pred['plain'][-1][k], pred['hybrid'][-1][k] = plain, hybrid
            bound = (pred['screen'][0][k], row['rule'][k])
            pred['fusion'][-1][k] = fuse(bound, boxes)


def run(dev=False):
    code = code_identity()
    require(not code['dirty'], 'Publish local code and manifest commits first')
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.use_deterministic_algorithms(True)
    src = ROOT/'results/ru-pages' if dev else OUT
    folder = ROOT/'reports'/('sites' if dev else 'fresh')
    capture = read(src/'capture.json')
    require(sha(src/'manifest.json') == capture['manifest'], 'manifest')
    targets = read(src/'manifest.json')
    for r in targets:
        for k in ('base',)+VIEWS:
            require(sha(folder/'data'/f"{r['id']}_{k}.png")==r[k]['sha256'], 'input')
    meta = dict(started=now(), code=code, environment=environment(), manifest=capture['manifest'],
        capture=sha(src/'capture.json'), protocol=sha(PROTOCOL/'README.md'), freeze=sha(FREEZE),
        method=sha(ROOT/'scripts/screen_methods.py'), trial=sha(ROOT/'scripts/screen_trial.py'), weights={},
        settings=dict(conf=.001, iou=.7, max_det=300, threads=4, device='cpu', precision='float32',
                      screen=[1280,800], jpeg=None if dev else 85, fusion_cut=.08, dev=dev))
    meta['environment'].update(cpu=subprocess.getoutput('sysctl -n machdep.cpu.brand_string'),
                               numpy=np.__version__, opencv=cv2.__version__)
    rows, ms = geometry_pass(folder, targets, dev)
    meta['median_screen_ms_per_pair'] = ms
    print(now(), 'images', len(rows), flush=True)
    for seed in range(3):
        neural(folder, rows, seed, read(FREEZE), meta, dev)
    if dev:
        for row, base in zip(rows, read(src/'rows.json'), strict=True):
            require(all(row['pred'][m] == base['pred'][m] for m in ('geo','plain','hybrid','dom')), 'old study')
    prefix = 'dev_' if dev else ''
    OUT.mkdir(exist_ok=True)
    dest = OUT/(prefix+'rows.json')
    dump(dest, rows)
    meta.update(finished=now(), rows=sha(dest))
    dump(OUT/(prefix+'run.json'), meta)
    print(now(), 'complete', flush=True)


if __name__ == '__main__':
    require(sys.argv[1:] in (['dev'], ['test']), 'choose dev or test')
    run(sys.argv[1]=='dev')
