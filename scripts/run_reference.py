"""Run a frozen reference comparison or inspect a new registered screenshot pair."""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault('YOLO_OFFLINE', 'true')
os.environ.setdefault('YOLO_AUTOINSTALL', 'false')
import cv2
import numpy as np
import torch
from ultralytics import YOLO

from reference_input import ARMS, ROOT, DIGEST, INIT, dump, pack, require, rgb, sha
sys.path.insert(0, str(ROOT / 'src'))
from webui_anomaly.provenance import code_identity, environment, now

TRAIN_REV = '175c958ab4f88ec823127b10befa9c2049228bc7'
RESULTS = ROOT / 'results/paired'
DEFAULT_DATA = ROOT / 'reports/paired/challenge'
RAW = ROOT / 'reports/paired/predictions'
SETTINGS = dict(imgsz=960, batch=1, rect=True, device='cpu', conf=.001, max_det=300,
                augment=False, save=False, verbose=False)


def read(path):
    return json.loads(path.read_text())


def load(arm, seed):
    name = f'{arm}_s{seed}'
    run = read(RESULTS / 'training' / name / 'run.json')
    weights = ROOT / 'runs/reference' / name / 'weights/best.pt'
    require(run['arm'] == arm and run['seed'] == seed and not run['smoke'] and not run['test_evaluated']
            and run['manifest_sha256'] == DIGEST and run['pretrained_sha256'] == INIT
            and not run['code']['dirty'] and run['code']['commit'] == TRAIN_REV
            and sha(weights) == run['weights_sha256'], f'Bad checkpoint: {name}')
    model = YOLO(str(weights))
    require(model.model.model[0].conv.in_channels == 7 and model.names[2] == 'misalignment',
            'Unexpected model configuration')
    return model, run['weights_sha256']


def detect(model, after, before, arm):
    seven = pack(after, before, arm)
    result = model.predict(seven, **SETTINGS)[0]
    require(tuple(result.orig_shape) == after.shape[:2], 'Bad coordinate transform')
    return [[int(c)+1, s, *xy] for *xy, s, c in result.boxes.data.cpu().tolist()]


def benchmark(data, destination):
    from build_shift_benchmark import verify
    from shift_baseline import detect as movement, raw_diff

    code = code_identity()
    require(code['commit'] and not code['dirty'], 'Need clean code for the challenge')
    verify(data, False)
    manifest = sha(data / 'manifest.json')
    require(manifest == sha(RESULTS / 'benchmark/manifest.json')
            and sha(data / 'generation.json') == sha(RESULTS / 'benchmark/generation.json'),
            'Only the prefrozen challenge may be used')
    ids = sorted(r['id'] for r in read(data / 'manifest.json'))
    env = environment()
    require(env['ultralytics'] == '8.4.207', 'Use the training release')
    env.update(numpy=np.__version__, opencv=cv2.__version__, torch_threads=torch.get_num_threads())
    history = dict(code=code, environment=env, manifest_sha256=manifest, settings=SETTINGS,
                   benchmark='shift120', split='challenge', test_evaluated=False)
    destination.mkdir(parents=True, exist_ok=True)
    for name in ['raw_diff', 'movement'] + [f'{arm}_s{s}' for s in range(3) for arm in ARMS]:
        outfile = destination / (name + '.json')
        receipt = destination / (name + '_receipt.json')
        if name in ('raw_diff', 'movement'):
            fn = raw_diff if name == 'raw_diff' else movement
            digest = sha(ROOT / 'scripts/shift_baseline.py')
        else:
            arm, seed = name.split('_s')
            model, digest = load(arm, int(seed))
        meta = dict(history, name=name, source_sha256=digest)
        if receipt.exists():
            entry = read(receipt)
            require(all(entry[k] == v for k, v in meta.items()) and sha(outfile) == entry['predictions_sha256'],
                    f'Different earlier inference for {name}')
            print('REUSED', name, flush=True)
            continue
        require(not outfile.exists(), f'Unexpected file {outfile}')
        started = now()
        output = {}
        for pid in ids:
            before = rgb(data / f'{pid}_before.jpg')
            output[pid] = {}
            shifted = rgb(data / f'{pid}_after.jpg')
            allowed = rgb(data / f'{pid}_benign.jpg')
            for variant, ref, frame in [('after', before, shifted), ('benign', before, allowed),
                                         ('repaired', shifted, before)]:
                if name in ('raw_diff', 'movement'):
                    # One proposed location. The rule has no calibrated confidence or class vocabulary.
                    boxes = [[3, 1., *map(float, b)] for b in fn(ref, frame)]
                else:
                    boxes = detect(model, frame, ref, arm)
                output[pid][variant] = boxes
        outfile.write_text(json.dumps(output, separators=(',', ':')) + '\n')
        dump(receipt, dict(meta, started=started, finished=now(), predictions_sha256=sha(outfile)))
        print('DONE', name, len(output), sha(outfile), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--benchmark', action='store_true')
    mode.add_argument('--before', type=Path)
    parser.add_argument('--after', type=Path)
    parser.add_argument('--arm', choices=ARMS, default='pair')
    parser.add_argument('--seed', choices=[0, 1, 2], type=int, default=0)
    parser.add_argument('--conf', type=float, default=.03)
    args = parser.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    if args.benchmark:
        benchmark(DEFAULT_DATA, RAW)
        return
    if not args.after or not SETTINGS['conf'] <= args.conf <= 1:
        parser.error('Supply --after and a confidence between 0.001 and 1.')
    model, digest = load(args.arm, args.seed)
    boxes = detect(model, rgb(args.after), rgb(args.before), args.arm)
    print(json.dumps(dict(arm=args.arm, seed=args.seed, checkpoint=digest,
                          detections=[dict(label=model.names[c-1], confidence=p, xyxy=xy)
                                      for c, p, *xy in boxes if p >= args.conf]), indent=2))


if __name__ == '__main__':
    main()
