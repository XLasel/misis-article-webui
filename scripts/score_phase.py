"""Recompute the five Shift120 comparisons from saved boxes (standard library)."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

if __package__:
    from .score_val_geometry import iou, require
else:
    from score_val_geometry import iou, require

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/shift-phase"
VARIANTS = ("contours", "phase", "phase_disambiguate", "contours_no_thresholds",
            "phase_disambiguate_verified")
SOURCES = ("scripts/shift_baseline.py", "scripts/score_val_geometry.py",
           "scripts/score_phase.py", "scripts/run_phase.py", "requirements-phase.txt")
INPUTS = {
    "shift120-v1.zip": "b1842d50549b3cd3dbc0ff27ea041ac0b711dd7d0ca74c9d5eaa4cbea0c70c00",
    "manifest.json": "ebfc811935f92842b5791b1bfd191b8490f3c4b88788bd6e69830f312203c0d1",
    "generation.json": "53dcf1e0dca99b5fad8f77033665ce5c5aeb70cdbf56bed3019b7fafd2d8ece2",
}
IDS = [f"s{i:03d}" for i in range(1, 121)]
ROLES = ("label", "input", "card", "btn", "img")
IOU = 0.50


def sha(data):
    return hashlib.sha256(data).hexdigest()


def text_sha(path):
    # Git on Windows can use CRLF even when the recorded bytes used LF.
    return sha(path.read_bytes().replace(b"\r\n", b"\n"))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def pins():
    spec = (ROOT / "requirements-phase.txt").read_text(encoding="utf-8")
    return dict(line.split("==") for line in spec.splitlines() if "==" in line)


def outcome(case, method):
    """Predictions are half-open xyxy boxes or null. Both targets are xywh."""
    pred = case[method]
    require(set(pred) == {"after", "benign"}, f"{case['id']}: missing view")
    for box in pred.values():
        if box is not None:
            x1, y1, x2, y2 = box
            require(0 <= x1 < x2 <= case["width"] and 0 <= y1 < y2 <= case["height"],
                    f"{case['id']}: invalid {method} prediction")
    box = pred["after"]
    h = int(box is not None and iou(box, case["bbox"]) >= IOU)
    v = int(box is not None and iou(box, case["visible_bbox"]) >= IOU)
    c = int(pred["benign"] is not None)
    return dict(H=h, C=c, J=h*(1-c), V=v, VJ=v*(1-c))


def summarize(cases):
    require([c["id"] for c in cases] == IDS, "Expected s001 through s120, once each")
    scores = []
    for c in cases:
        require(c["role"] in ROLES, f"{c['id']}: unknown role")
        for key in ("bbox", "visible_bbox"):
            x, y, w, h = c[key]
            require(0 <= x < x+w <= c["width"] and 0 <= y < y+h <= c["height"],
                    f"{c['id']}: invalid {key}")
        scores.append({name: outcome(c, name) for name in VARIANTS})
    result = {}
    for group in ("all", *ROLES):
        rows = [r for c, r in zip(cases, scores) if group == "all" or c["role"] == group]
        result[group] = {"n": len(rows)}
        for name in VARIANTS:
            result[group][name] = {
                k: sum(r[name][k] for r in rows) for k in ("H", "C", "J", "V", "VJ")
            }
    for method in VARIANTS[1:]:
        for k in ("H", "C", "J"):
            # First bit: contours. Second bit: the comparator on the same scenario.
            result[f"{method}_{k}"] = dict(Counter(
                str(r["contours"][k]) + str(r[method][k]) for r in scores
            ))
    return result


def verify(folder=OUT):
    run = read(folder / "run.json")
    require(run["input_sha256"] == INPUTS and run["iou"] == IOU, "Changed data or threshold")
    require(run["environment"]["packages"] == pins(), "Dependency versions changed")
    require(run["initial"] + run["follow_up"] == list(VARIANTS), "Changed experiment arms")
    for name in SOURCES:
        require(text_sha(ROOT / name) == run["source_sha256_lf"][name], f"Changed {name}")
    for name in ("cases.json", "summary.json"):
        require(text_sha(folder / name) == run["output_sha256_lf"][name], f"Changed {name}")
    cases = read(folder / "cases.json")
    stats = summarize(cases)
    require(stats == read(folder / "summary.json"), "Summary does not match the saved boxes")

    # Independent check against the published Shift120 trial, never used for inference.
    paired = ROOT / "results/paired"
    design = read(paired / "design.json")
    require([(r["id"], r["role"]) for r in design] ==
            [(r["id"], r["role"]) for r in cases], "Scenario mismatch")
    with (paired / "challenge.csv").open(newline="", encoding="utf-8") as file:
        rows = [r for r in csv.DictReader(file) if r["model"] == "movement"]
    require([r["id"] for r in rows] == IDS, "Missing reference outcomes")
    for c, row in zip(cases, rows):
        s = outcome(c, "contours")
        actual = (s["H"], s["V"], int(c["contours"]["after"] is not None), s["C"])
        require(actual == tuple(float(row[k]) for k in ("target", "visible", "any", "benign")),
                f"{c['id']}: mismatch with the original contour trial")
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", required=True, help="verify the archived run")
    args = parser.parse_args()
    total = verify()["all"]
    print("Shift120: 120 scenarios, 5 variants. H / C / J")
    for variant in VARIANTS:
        print(variant, *(total[variant][k] for k in ("H", "C", "J")))
