"""Pack co-registered screenshots for seven-channel YOLO. No labels enter the input."""
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'data/manifests/webui-v2.2.files.csv'
DIGEST = 'b45e9ff6dc110f81ffc62496f42e5ddb19cb42a2908ad10120aaa63edc2bf88c'
INIT = '9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef'
ARMS = ('single', 'pair', 'delta')


def sha(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n')


def rgb(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    require(img is not None, f'Unreadable {path}')
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def pack(after, before, arm):
    require(arm in ARMS and after.ndim == 3 and after.shape[2] == 3
            and after.shape == before.shape and after.dtype == before.dtype == np.uint8, 'Bad inputs')
    ref = after if arm == 'single' else before
    diff = np.zeros(after.shape[:2], dtype=np.uint8)
    if arm == 'delta':
        d = cv2.absdiff(after, before)
        diff = cv2.max(cv2.max(d[:, :, 0], d[:, :, 1]), d[:, :, 2])
    return np.dstack((after, ref, diff))


def from_file(path, arm):
    path = Path(path)
    require(path.name.endswith(('_a.jpg', '_n.jpg')), 'Wrong frame name')
    after = rgb(path)
    before = after if arm == 'single' or path.name.endswith('_n.jpg') else rgb(
        path.with_name(path.name[:-5] + 'n.jpg'))
    return pack(after, before, arm)


def prepare(source, target, smoke=False):
    """Validate and stage only training and validation bytes, leaving original files untouched."""
    require(sha(MANIFEST) == DIGEST, 'Unexpected source manifest')
    with MANIFEST.open(newline='') as f:
        manifest = {r['path']: r['sha256'] for r in csv.DictReader(f)}
    counts = {}
    for split, expected in [('train', (678, 978)), ('val', (146, 146))]:
        images = sorted(Path(k).name for k in manifest if k.startswith(f'images/{split}/') and k.endswith('.jpg'))
        changed = [n for n in images if n.endswith('_a.jpg')]
        normals = {n for n in images if n.endswith('_n.jpg')}
        require((len(changed), len(normals)) == expected and len(images) == sum(expected)
                and all(n[:-5] + 'n.jpg' in normals for n in changed), 'Unpaired images')
        if smoke:
            images = [f[:-5] + suffix for f in changed[:6] for suffix in ('n.jpg', 'a.jpg')]
        counts[split] = len(images)
        for folder in ('images', 'labels'):
            (target / folder / split).mkdir(parents=True, exist_ok=True)
        for name in images:
            image = f'images/{split}/{name}'
            label = f'labels/{split}/{Path(name).stem}.txt'
            for k in (image, label):
                data = (source / k).read_bytes()
                require(hashlib.sha256(data).hexdigest() == manifest[k], f'Wrong file {k}')
                (target / k).write_bytes(data)
            require(bool((target / label).read_bytes().strip()) == name.endswith('_a.jpg'), 'Label mismatch')
    require(sha(source / 'data.yaml') == manifest['data.yaml'], 'Wrong classes')
    names = yaml.safe_load((source / 'data.yaml').read_text())['names']
    for arm in ARMS:
        info = dict(path=str(target.resolve()), train='images/train', val='images/val',
                    names=names, channels=7, reference_arm=arm)
        (target / f'{arm}.yaml').write_text(yaml.safe_dump(info))
    return counts
