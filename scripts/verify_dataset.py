"""Verify the imported dataset against its tracked SHA-256 manifest (stdlib only)."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def verify(root, manifest):
    root = root.resolve()
    errors = []
    with manifest.open(newline='', encoding='utf-8') as f:
        entries = list(csv.DictReader(f))
    expected = {item['path'] for item in entries}
    if len(expected) != len(entries):
        errors.append({'path': str(manifest), 'error': 'duplicate_manifest_paths'})
    for item in entries:
        path = (root / item['path']).resolve()
        if not path.is_relative_to(root):
            errors.append({'path': item['path'], 'error': 'path_outside_dataset'})
        elif not path.is_file():
            errors.append({'path': item['path'], 'error': 'missing'})
        elif path.stat().st_size != int(item['bytes']):
            errors.append({'path': item['path'], 'error': 'size_mismatch'})
        elif hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
            errors.append({'path': item['path'], 'error': 'sha256_mismatch'})
    for path in root.rglob('*'):
        # *.cache: label caches written by Ultralytics next to labels/; not part of the dataset.
        if path.is_file() and path.name != '.DS_Store' and '__pycache__' not in path.parts and path.suffix != '.cache':
            relative = path.relative_to(root).as_posix()
            if relative not in expected:
                errors.append({'path': relative, 'error': 'not_in_manifest'})
    return {'files_checked': len(entries), 'matches_import': not errors, 'errors': errors}


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=project/'data/raw/webui-anomaly-synth-v2')
    parser.add_argument('--manifest', type=Path, default=project/'data/manifests/webui-v2.files.csv')
    args = parser.parse_args()
    result = verify(args.data, args.manifest)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result['matches_import'] else 1)


if __name__ == '__main__':
    main()
