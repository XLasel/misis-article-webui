"""Paired validation pages at the frozen threshold or a low floor for ranking. Never runs test."""
import argparse
import csv
import hashlib
import json
import platform
import subprocess
from pathlib import Path

from webui_anomaly.provenance import PROJECT, code_identity, environment, now

DATA = PROJECT / 'data/processed/webui-v2.2'
OUT = PROJECT / 'reports/val-geometry'
HASHES = {
    'yolo26s_v2.1_960_s0': 'ad53f48df01b7a4b74e7d0761bfecdca3fdb40955b30c0b882beb76d58c1e8f7',
    'yolo26s_v2.1_960_s1': 'e13342e662aa3024b98389e5e0935076bf68c3c516a459163514ed48dd149315',
    'yolo26s_v2.1_960_s2': '3d258d4937c35c6f739223add9cace1926908ffe0a7bf9fa3faa3a9afa1af909',
    'yolo26s_v2.2_960_s0': '3c404bd3c747cf460e7e1e090b7baa00326c19bc617a4785dd54777007c09832',
    'yolo26s_v2.2_960_s1': '25ca41e1a598bfd582b0b792a20af6c35d5646b742e98f8f4ec8357518c806b4',
    'yolo26s_v2.2_960_s2': '5ded276e441fedea480c3adf663318ffa0b04ef86aa2105fcb572276870d8e48',
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verified_data():
    manifest = PROJECT / 'data/manifests/webui-v2.2.files.csv'
    selection = json.loads((PROJECT / 'results/final/selection.json').read_text())
    if sha(manifest) != selection['held_out_evaluation']['manifest_sha256']:
        raise ValueError('Wrong validation manifest')
    with manifest.open(newline='') as f:
        hashes = {r['path']: r['sha256'] for r in csv.DictReader(f)}
    coco = 'annotations/instances_val.json'
    names = sorted(k for k in hashes if k.startswith('images/val/') and k.endswith('.jpg'))
    if len(names) != 292:
        raise ValueError('Wrong val count')
    for name in [coco, *names]:
        if sha(DATA / name) != hashes[name]:
            raise ValueError(f'Bad file: {name}')
    labels = json.loads((DATA / coco).read_text())
    if sorted(x['file_name'] for x in labels['images']) != [Path(n).name for n in names]:
        raise ValueError('Mismatch between COCO and val manifest')
    return names, labels, sha(manifest), hashes[coco], selection['selected']['image_level_conf']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ranked', action='store_true',
                        help='Keep detections down to the 0.001 inference floor for AP analysis')
    ranked = parser.parse_args().ranked
    output = OUT.with_name('val-ranked') if ranked else OUT
    code = code_identity()
    if not code['commit'] or code['dirty']:
        raise SystemExit('Run from a clean checkout')
    code['tree'] = subprocess.check_output(['git', 'rev-parse', 'HEAD^{tree}'], cwd=PROJECT, text=True).strip()
    names, labels, manifest, annotations, threshold = verified_data()
    if threshold != 0.03:
        raise ValueError('Unexpected operating point')
    for name, digest in HASHES.items():
        if sha(PROJECT / 'runs' / name / 'weights/best.pt') != digest:
            raise ValueError(f'Unexpected checkpoint: {name}')

    import cv2
    import numpy as np
    import torch
    from ultralytics import YOLO

    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    env = dict(environment(), numpy=np.__version__, opencv=cv2.__version__, cpu=platform.processor())
    if platform.system() == 'Darwin':
        cpu = subprocess.run(['sysctl', '-n', 'machdep.cpu.brand_string'], capture_output=True, text=True)
        if cpu.returncode == 0:
            env['cpu'] = cpu.stdout.strip()
    settings = {'imgsz': 960, 'conf': 0.001 if ranked else 0.01, 'device': 'cpu', 'batch': 1, 'rect': True,
                'verbose': False, 'save': False, 'half': False, 'augment': False, 'max_det': 300}
    args = {'code': code, 'environment': env, 'model': 'YOLO26s', 'settings': settings,
            'torch_threads': torch.get_num_threads(), 'split': 'val', 'dataset': 'webui-v2.2',
            'manifest_sha256': manifest, 'annotations_sha256': annotations,
            'page_threshold': threshold, 'checkpoints': HASHES}
    if ranked:
        args['keep_all_returned'] = True
    output.mkdir(parents=True, exist_ok=True)
    journal = output / 'run.json'
    if journal.exists():
        if json.loads(journal.read_text()) != args:
            raise ValueError('Output belongs to a different experiment')
    else:
        journal.write_text(json.dumps(args, indent=2) + '\n')
    expected = {c['id'] - 1: c['name'] for c in labels['categories']}
    for seed in range(3):
        for version in ('v2.1', 'v2.2'):
            name = f'yolo26s_{version}_960_s{seed}'
            path = output / f'{name}.json'
            if path.exists():
                continue
            started = now()
            model = YOLO(PROJECT / 'runs' / name / 'weights/best.pt')
            if model.names != expected:
                raise ValueError(f'Wrong class map: {name}')
            predictions = {}
            for i, file in enumerate(names, 1):
                result = model.predict(str(DATA / file), **settings)[0]
                predictions[Path(file).name] = [
                    [int(cls) + 1, conf, x1, y1, x2, y2]
                    for x1, y1, x2, y2, conf, cls in result.boxes.data.tolist() if ranked or conf >= threshold
                ]
                if i % 50 == 0 or i == len(names):
                    print(now(), name, i, '/', len(names), flush=True)
            out = {'training_seed': seed, 'training_dataset': 'webui-' + version,
                   'started': started, 'finished': now(), 'run_sha256': sha(journal),
                   'weights_sha256': HASHES[name], 'predictions': predictions}
            temp = path.with_suffix('.partial')
            temp.write_text(json.dumps(out, separators=(',', ':')) + '\n')
            temp.replace(path)


if __name__ == '__main__':
    main()
