"""Проверка сохранённых измерений средствами стандартной библиотеки."""

import hashlib
import json
import math
import re
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
REFERENCE = PACKAGE.parents[1] / "results" / "price-equivalence"
SHIFTS = [(16, 0), (-30, 0), (0, 16), (0, -30)]
KINDS = {"base", "edit", "shift", "both"}


def require(condition, label):
    if not condition:
        raise ValueError(label)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def read_checked(path, expected):
    data = path.read_bytes().replace(b"\r\n", b"\n")
    require(digest(data) == expected, f"SHA-256 mismatch: {path.name}")
    return data


def contains(outer, inner):
    x, y, w, h = outer
    a, b, c, d = inner
    return x <= a and y <= b and a + c <= x + w and b + d <= y + h


def single_box_bound(compact, padded):
    require(all(v > 0 for box in (compact, padded) for v in box[2:]), "empty box")
    require(contains(padded, compact), "expected nested boxes")
    return math.sqrt(math.prod(compact[2:]) / math.prod(padded[2:]))


def check_rows(rows, ref):
    results = ref["results"]
    ids = {f"{family}{i:02d}" for family in ("shop", "plans", "ticket") for i in range(1, 5)}
    require(set(results) == {row["id"] for row in rows} == ids and len(rows) == 12, "pages")
    hashes = {}
    for row in rows:
        sid = row["id"]
        dx, dy = SHIFTS[int(sid[-2:]) - 1]
        require((row["family"], row["dx"], row["dy"]) == (sid[:-2], dx, dy), sid)
        require((row["width"], row["height"]) == (1200, 840), sid)
        require(row["price_before"] != row["price_after"], sid)
        require(set(results[sid]) == set(row["sha256"]) == KINDS, sid)
        slot = row["slot_bbox"]
        require(slot[2:] == [266, 120] and contains([0, 0, 1200, 840], slot), sid)
        for kind, frame in results[sid].items():
            key = f"{sid}_{kind}"
            moved = kind in ("shift", "both")
            x = slot[0] + 48 + (dx if moved else 0)
            y = slot[1] + (dy if moved else 0)
            boxes = frame["boxes"]
            require(boxes == {
                "standard": [x, y + 40, 170, 40],
                "compact": [x, y + 42, 120, 36],
                "padded": [x, y + (32 if dy == -30 else 16), 200, 88],
            }, key)
            prefix = "" if moved else "before_"
            require(boxes["standard"] == row[prefix + "bbox"], key)
            text = row[prefix + "text_bbox"]
            require(text == [x, y + 43, 119.125, 34], key)
            require(all(contains(slot, b) and contains(b, text) for b in boxes.values()), key)
            bound = single_box_bound(boxes["compact"], boxes["padded"])
            require(bound == ref["upper_bound_single_box_iou"] and bound < 0.5, key)
            rgb, jpg = frame["rgb_sha256"], frame["jpeg_sha256"]
            require(jpg == row["sha256"][kind], key)
            require(all(re.fullmatch("[0-9a-f]{64}", s) for s in (rgb, jpg)), key)
            hashes[key] = (rgb, jpg)
    require(len(hashes) == ref["identical_frames"] == 48, "frames")
    require(all(len(set(column)) == 48 for column in zip(*hashes.values())), "duplicate image")
    lines = "".join(f"{key} {rgb} {jpg}\n" for key, (rgb, jpg) in sorted(hashes.items()))
    return digest(lines.encode("ascii"))


def verify(folder=REFERENCE):
    run = json.loads((folder / "run.json").read_bytes())
    for name in ("generate.py", "render.py"):
        read_checked(PACKAGE / name, run["code"][name])
    rows = json.loads(read_checked(folder / "manifest.json", run["manifest_sha256"]))
    ref = json.loads(read_checked(folder / "invisible.json", run["invisible_sha256"]))
    require(run["manifest_sha256"] == ref["manifest_sha256"], "manifest")
    fingerprint = check_rows(rows, ref)
    require(run["fingerprints_sha256"] == dict.fromkeys(
        ("compact", "standard", "padded"), fingerprint
    ), "render fingerprints")
    return ref["upper_bound_single_box_iou"]


if __name__ == "__main__":
    print(f"48 recorded frames, 144 boxes, hashes OK. Single-box min IoU <= {verify():.10f}")
