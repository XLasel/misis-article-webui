"""Estimate one price displacement from two aligned screenshots, without HTML or weights."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from ru_methods import motion
from screen_methods import compact, edges, region


def read_png(path):
    """Decode pixels only, with the original screen coordinates."""
    data = path.read_bytes()
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError(f"Expected a PNG image: {path}")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f"Cannot decode PNG: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def localize(before, after, *, target="block", agreement=False):
    """Return one destination rectangle in pixel coordinates or abstain."""
    if target not in ("text", "block"):
        raise ValueError("Target must be text or block")
    if before.shape != after.shape:
        raise ValueError("Screenshots must have identical dimensions")
    observed = edges(before, after)
    if observed is None:
        return None
    _, current, (dx, dy) = observed
    if agreement:
        # As in screen_challenge.agree, both estimates are axis-aligned.
        previous = motion(before, after)
        if previous is None or dx * previous[1][0] + dy * previous[1][1] <= 0:
            return None
    if target == "text":
        box, rule = compact(current), "compact"
    else:
        if min(before.shape[:2]) < 2:
            raise ValueError("Block boundary detection requires at least two rows and columns")
        box, rule = region(before, observed)
    return dict(dx=dx, dy=dy, xywh=box, rule=rule)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=("Output is JSON null when no shift is accepted. Otherwise dx, dy are the "
                "estimated displacement (right and down are positive), xywh is the destination "
                "box [left, top, width, height] in pixels and rule is compact, grid, pitch or line."))
    parser.add_argument("before", type=Path, help="Original screenshot (PNG)")
    parser.add_argument("after", type=Path, help="Updated screenshot (PNG, same dimensions)")
    parser.add_argument("--target", choices=("text", "block"), default="block",
                        help="text uses compact bounds, block estimates cell boundaries "
                             "and falls back to a compact line (default: block)")
    parser.add_argument("--agreement", action="store_true",
                        help="Require a second estimate with the same axis and direction")
    args = parser.parse_args(argv)
    cv2.setNumThreads(1)
    try:
        answer = localize(read_png(args.before), read_png(args.after),
                          target=args.target, agreement=args.agreement)
    except (OSError, ValueError, cv2.error) as error:
        parser.error(str(error))
    print(json.dumps(answer, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
