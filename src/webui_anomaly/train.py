"""Train an Ultralytics detector from a config and record provenance. Never touches test.

    python -m webui_anomaly.train --config configs/yolo26s_baseline.yaml [--set epochs=1 fraction=0.05]

Run from the project root with PYTHONPATH=src. Output: runs/<run_name>/ (weights, curves, run.json).
"""
import argparse
import json
import os
import time
from pathlib import Path

import yaml

from .provenance import PROJECT, code_identity, dataset_identity, environment, now


def parse_overrides(items):
    out = {}
    for it in items or []:
        k, v = it.split('=', 1)
        out[k] = yaml.safe_load(v)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', required=True, type=Path)
    ap.add_argument('--set', nargs='*', help='override train.* keys, e.g. epochs=1 batch=4')
    ap.add_argument('--name', help='override run_name')
    ap.add_argument('--seed', type=int, help='override the config seed (repeat runs); requires --name')
    ap.add_argument('--device', default=None, help='cuda index, "cpu" or "mps"; default: Ultralytics auto')
    a = ap.parse_args()

    cfg = yaml.safe_load(a.config.read_text(encoding='utf-8'))
    overrides = parse_overrides(a.set)
    if 'seed' in overrides:
        raise SystemExit('Use --seed, not --set seed=...')
    if a.seed is not None:
        if not a.name:
            raise SystemExit('--seed needs --name so that runs with different seeds do not share a name')
        cfg['seed_from_config'] = cfg['seed']
        cfg['seed'] = a.seed
    train_args = {**cfg['train'], **overrides}
    name = a.name or cfg['run_name']
    data_dir = Path(os.path.abspath(PROJECT / cfg['data']))  # keep symlinks (see provenance.dataset_identity)
    run_dir = PROJECT / 'runs' / name
    if run_dir.exists():
        raise SystemExit(f'Run directory exists, choose another --name: {run_dir}')

    from ultralytics import YOLO
    record = {'run_name': name, 'config_file': str(a.config), 'config': cfg, 'overrides': overrides,
              'resolved_train_args': train_args, 'seed': cfg['seed'], 'model': cfg['model'],
              'dataset': dataset_identity(data_dir), 'code': code_identity(), 'environment': environment(),
              'started_utc': now(), 'test_evaluated': False}
    model = YOLO(cfg['model'])
    t0 = time.time()
    model.train(data=str(data_dir / 'data.yaml'), project=str(PROJECT / 'runs'), name=name, exist_ok=False,
                seed=cfg['seed'], device=a.device, val=True, plots=True, **train_args)
    record['finished_utc'] = now()
    record['wall_time_s'] = round(time.time() - t0, 1)
    trainer = model.trainer
    record['epochs_completed'] = int(getattr(trainer, 'epoch', -1)) + 1
    record['best_fitness_val'] = float(trainer.best_fitness) if trainer.best_fitness is not None else None
    rel = lambda p: Path(p).resolve().relative_to(PROJECT).as_posix()  # no local user paths in records
    record['weights'] = {'best': rel(trainer.best), 'last': rel(trainer.last)}
    record['save_dir'] = rel(trainer.save_dir)
    Path(trainer.save_dir, 'run.json').write_text(json.dumps(record, ensure_ascii=False, indent=2, default=str),
                                                 encoding='utf-8')
    print(json.dumps({k: record[k] for k in ('run_name', 'epochs_completed', 'best_fitness_val', 'save_dir')},
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
