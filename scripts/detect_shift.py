"""Find the destination of a single translation in a pair of aligned RGB screenshots."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

if __package__:
    from .shift_baseline import detect
else:
    from shift_baseline import detect


def load(path):
    with Image.open(path) as image:
        return np.array(image.convert('RGB'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('before', type=Path, help='Reference screenshot')
    parser.add_argument('after', type=Path, help='Current screenshot of the same size')
    args = parser.parse_args()
    try:
        found = detect(load(args.before), load(args.after))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps({'xyxy': [int(c) for c in found[0]] if found else None}))


if __name__ == '__main__':
    main()
