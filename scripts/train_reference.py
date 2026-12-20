"""Train one matched reference arm. Standalone process per arm and seed."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

import torch
import yaml
import ultralytics
from ultralytics import YOLO
from ultralytics.data.dataset import YOLODataset
from ultralytics.utils.torch_utils import init_seeds

from reference_input import ARMS, DIGEST, INIT, ROOT, dump, from_file, prepare, require, sha
sys.path.insert(0, str(ROOT / 'src'))
from webui_anomaly.provenance import code_identity, environment, now


class ReferenceDataset(YOLODataset):
    def _load_source(self, i):
        return from_file(self.im_files[i], self.data['reference_arm'])


def digest_model(model):
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def predict(model, data, arm, device, smoke=False):
    settings = dict(imgsz=128 if smoke else 960, batch=1, rect=True, device=device, conf=.001,
                    max_det=300, augment=False, save=False, verbose=False)
    images = sorted((data / 'images/val').glob('*.jpg'))
    output = {}
    for path in images:
        img = from_file(path, arm)
        r = model.predict(img, **settings)[0]
        require(tuple(r.orig_shape) == img.shape[:2], 'Wrong coordinate system')
        output[path.name] = [[int(c)+1, s, *xy] for *xy, s, c in r.boxes.data.cpu().tolist()]
    require(len(output) == (12 if smoke else 292), 'Wrong validation size')
    return settings, output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=ARMS, required=True)
    parser.add_argument('--seed', choices=[0, 1, 2], type=int, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True, help='Validated project-local train/val staging directory')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    a = parser.parse_args()
    require(ultralytics.__version__ == '8.4.207' and sha(a.weights) == INIT, 'Unexpected version or weights')
    env, code = environment(), code_identity()
    if not a.smoke:
        require(not code['dirty'] and code['commit'] and env['gpus'] == ['Tesla T4']
                and env['torch'] == '2.11.0+cu130' and env['albumentations'] is None, 'Wrong runtime')
    device = 'cpu' if a.smoke else '0'
    name = f'{a.arm}_s{a.seed}'
    out = a.output.resolve() / name
    require(not out.exists(), 'Refusing to overwrite an existing run')
    if a.smoke and not a.data.exists():
        prepare(ROOT / 'data/processed/webui-v2.2', a.data, smoke=True)
    cfg = yaml.safe_load((ROOT / 'configs/yolo26n_baseline.yaml').read_text())['train']
    cfg.update(epochs=60, patience=0, batch=16, plots=False, workers=2, cache='ram',
               seed=a.seed, verbose=False, device=device)
    if a.smoke:
        cfg.update(epochs=1, batch=4, imgsz=128, workers=0, cache="ram", amp=False)
        torch.set_num_threads(3)
    record = dict(arm=a.arm, seed=a.seed, code=code, environment=env, settings=cfg,
                  manifest_sha256=DIGEST, pretrained_sha256=INIT, started=now(), smoke=a.smoke,
                  split='val', test_evaluated=False, dataset='webui-v2.2')
    init_seeds(a.seed, deterministic=True)
    model = YOLO(str(a.weights))

    def capture(trainer):
        require(trainer.model.model[0].conv.in_channels == 7, 'Wrong first layer')
        for loader in (trainer.train_loader, trainer.test_loader):
            ds = loader.dataset
            require(isinstance(ds, ReferenceDataset) and ds.data['reference_arm'] == a.arm,
                    'Wrong dataset class')
            if not a.smoke:
                require(len(ds) == (1656 if ds.augment else 292), 'Data dropped by loader')
        record['initial_state_sha256'] = digest_model(trainer.model)
        record['parameters'] = sum(p.numel() for p in trainer.model.parameters())
        print('INITIAL', name, record['initial_state_sha256'], record['parameters'], flush=True)

    def progress(trainer):
        e = trainer.epoch + 1
        if e == 1 or e % 5 == 0:
            print('EPOCH', name, e, trainer.metrics.get('metrics/mAP50-95(B)'), flush=True)

    model.add_callback('on_train_start', capture)
    model.add_callback('on_fit_epoch_end', progress)
    started = time.monotonic()
    with patch('ultralytics.data.build.YOLODataset', ReferenceDataset):
        model.train(data=str((a.data / f'{a.arm}.yaml').resolve()), project=str(out.parent), name=name, **cfg)
    record['training_seconds'] = round(time.monotonic() - started, 1)
    best = out / 'weights/best.pt'
    epochs = (out / 'results.csv').read_text().strip().splitlines()[1:]
    require(len(epochs) == cfg['epochs'] and best.is_file() and 'initial_state_sha256' in record,
            'Incomplete training')
    record['weights_sha256'] = sha(best)
    best_model = YOLO(str(best))
    require(best_model.model.model[0].conv.in_channels == 7, 'Lost reference channels')
    with patch('ultralytics.data.build.YOLODataset', ReferenceDataset):
        val = best_model.val(data=str((a.data / f'{a.arm}.yaml').resolve()), split='val', imgsz=cfg['imgsz'],
                             batch=cfg['batch'], device=device, plots=False, workers=cfg['workers'],
                             project=str(out), name='validation', verbose=False)
    box = val.box
    record['box'] = {'map50_95': float(box.map), 'map50': float(box.map50),
                     'per_class': {best_model.names[int(k)]: float(box.ap[i])
                                   for i, k in enumerate(box.ap_class_index)}}
    settings, boxes = predict(best_model, a.data, a.arm, device, a.smoke)
    path = out / 'predictions.json'
    path.write_text(json.dumps(boxes, separators=(',', ':')) + '\n')
    record.update(predict=settings, finished=now(), predictions_sha256=sha(path),
                  csv_sha256=sha(out / 'results.csv'))
    dump(out / 'run.json', record)
    print('FINISHED', name, record['box'], sha(out / 'run.json'), flush=True)


if __name__ == '__main__':
    main()
