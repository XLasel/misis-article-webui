"""Run frozen localize_price on the private raster archive. No browser required."""

import hashlib
import json
import platform
import subprocess
from datetime import UTC, datetime

import cv2
import numpy as np
from factors_design import (
    ARMS,
    CACHE,
    FILES,
    OUT,
    ROOT,
    geometry,
    offsets,
    require,
    validate,
)
from localize_price import localize, read_png
from ru_score import sha


def source(r):
    path = CACHE / f"{r['site']:02d}" / f"{r['frame']}.png"
    require(sha(path) == r["source"], "wrong PNG")
    image = read_png(path)
    require(image.shape == (960, 1280, 3), "viewport")
    x, y, w, h = r["box"]
    patch = image[y : y + h, x : x + w].copy()
    border = image[y - 1 : y + h + 1, x - 1 : x + w + 1]
    ring = np.concatenate((border[0], border[-1], border[:, 0], border[:, -1]))
    bg = np.median(ring, axis=0).astype(np.uint8)

    def strong(t):
        return np.abs(t.astype(np.int16) - bg).max(-1) > 24

    require(not strong(ring).any(), "nonuniform border")
    require(
        cv2.boundingRect(strong(patch).astype("uint8")) == (0, 0, w, h), "number bounds"
    )
    for axis in ["x", "y"]:
        u, v = (4, 0) if axis == "x" else (0, 4)
        if (
            strong(image[y - v : y + h + v, x - u : x + w + u]).sum()
            == strong(patch).sum()
        ):
            break
    else:
        raise ValueError("insufficient clearance")
    require(axis == r["axis"], "native direction")
    i, j, k = r["cuts"]
    edit = np.concatenate(
        [patch[:, :i], patch[:, j:k], patch[:, i:j], patch[:, k:]], axis=1
    )
    require(not np.array_equal(patch, edit), "identical control")
    return image, bg, patch, edit


def render(r, data, arm, dx=0, dy=0, edit=False):
    image, bg, patch, changed = data
    x, y, w, h = r["box"]
    if arm == "native":
        if not (dx or dy or edit):
            return image
        out = image.copy()
        out[y : y + h, x : x + w] = bg
    else:
        out = np.empty((256, 640, 3), np.uint8)
        out[:] = bg
        l, t, u, v = geometry(r, arm)["block"]
        color = (
            (bg.astype(int) + (64 if bg.mean() < 128 else -64)).clip(0, 255).tolist()
        )
        if arm.startswith("grid"):
            for q in (l, l + u - 1):
                out[:t, q] = out[t + v :, q] = color
            for q in (t, t + v - 1):
                out[q, :l] = out[q, l + u :] = color
        if not arm.startswith("open"):
            a, b = l + dx, t + dy
            out[b : b + v, a : a + u] = bg
            cv2.rectangle(out, (a, b), (a + u - 1, b + v - 1), color, 1)
    left, top, _, _ = geometry(r, arm, dx, dy)["ink"]
    out[top : top + h, left : left + w] = changed if edit else patch
    return out


def evaluate(before, after):
    return [localize(before, after, target=name) for name in ("text", "block")]


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def run():
    cv2.setNumThreads(1)
    require(not git("status", "--porcelain", "--untracked-files=no"), "dirty tree")
    result = {}
    for c in validate():
        data = source(c)
        arms = {}
        for arm in ARMS:
            before = render(c, data, arm)
            edit = render(c, data, arm, edit=True)
            frames = [render(c, data, arm, *d) for d in offsets(c, arm)]
            digest = hashlib.sha256()
            for im in [before, edit, *frames]:
                digest.update(im.tobytes())
            arms[arm] = {
                "pixels": digest.hexdigest(),
                "control": evaluate(before, edit),
                "shifts": [evaluate(before, img) for img in frames],
            }
        require(arms["open_small"] == arms["open_large"], "invisible fields")
        result[str(c["site"])] = arms
    return result


if __name__ == "__main__":
    rows = run()
    path = OUT / "rows.json"
    path.write_text(json.dumps(rows, allow_nan=False, separators=(",", ":")) + "\n")
    record = {
        "commit": git("rev-parse", "HEAD"),
        "utc": datetime.now(UTC).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": platform.machine(),
        "hardware": platform.processor(),
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "threads": 1,
        "weights": None,
        "seed": None,
        "agreement": False,
        "methods": ["text", "block"],
        "offset_order": "factors_design.offsets",
        "sha256": {
            p.relative_to(ROOT).as_posix(): sha(p)
            for p in FILES + [OUT / "manifest.json", OUT / "capture.json", path]
        },
    }
    (OUT / "run.json").write_text(json.dumps(record, indent=2) + "\n")
