"""Run provenance: everything AGENTS.md requires to be recorded for a run."""
import datetime as dt
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]


def _git(*args):
    try:
        return subprocess.run(['git', *args], cwd=PROJECT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def dataset_identity(data_dir: Path):
    """Identify the dataset by its tracked snapshot (manifest hash), not by its path."""
    # abspath, not resolve(): the dataset may be a symlink into read-only storage (Kaggle);
    # the record must keep the in-project path that later scripts can open.
    data_dir = Path(os.path.abspath(data_dir))
    stats = json.loads((data_dir / 'stats.json').read_text(encoding='utf-8'))
    version = stats.get('version', data_dir.name)
    snap = PROJECT / 'data' / 'manifests' / f'{version}.snapshot.json'
    # Relative path: run records are committed and must not leak local user paths.
    rel = data_dir.relative_to(PROJECT).as_posix() if data_dir.is_relative_to(PROJECT) else data_dir.name
    ident = {'version': version, 'path': rel}
    if snap.exists():
        s = json.loads(snap.read_text(encoding='utf-8'))
        ident['manifest_sha256'] = s.get('manifest_sha256')
        ident['snapshot_sha256'] = hashlib.sha256(snap.read_bytes()).hexdigest()
    else:
        ident['warning'] = f'no tracked snapshot {snap.name}; dataset identity is unverified'
    return ident


def environment():
    env = {'python': sys.version.split()[0], 'platform': platform.platform(), 'machine': platform.machine()}
    try:
        import torch
        env['torch'] = torch.__version__
        env['cuda_available'] = torch.cuda.is_available()
        if torch.cuda.is_available():
            env['cuda_runtime'] = torch.version.cuda
            env['cudnn'] = torch.backends.cudnn.version()
            env['gpus'] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
            env['gpu_capability'] = list(torch.cuda.get_device_capability(0))
        env['mps_available'] = bool(getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available())
    except ImportError:
        env['torch'] = None
    try:
        import ultralytics
        env['ultralytics'] = ultralytics.__version__
    except ImportError:
        pass
    # Ultralytics silently adds Blur/ToGray/CLAHE when albumentations is installed (e.g. on Kaggle);
    # those change colour/contrast, so record whether it was present.
    try:
        import albumentations
        env['albumentations'] = albumentations.__version__
    except ImportError:
        env['albumentations'] = None
    return env


def code_identity():
    return {'commit': _git('rev-parse', 'HEAD'), 'dirty': bool(_git('status', '--porcelain')),
            'branch': _git('rev-parse', '--abbrev-ref', 'HEAD')}


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')
