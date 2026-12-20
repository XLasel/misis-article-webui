"""Retrospective bounds on Shift120 using fixed predictions, not threshold selection."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "results/paired"
FLOOR = .001
PRIMARY = .03
SEEDS = range(3)
ARMS = ("single", "pair", "delta")
SOURCE_SHA256 = "c006032a422942ce03b327318c4b447a233a54de5556028d7f1df68f84e39da3"


def successes(pairs, threshold):
    """First score is a correct target. The second is the top control alert."""
    return sum(control < threshold <= hit for hit, control in pairs)


def upper_bound(pairs):
    # For any nonempty success set, raising the threshold to its smallest
    # successful hit preserves every success. This also handles tied scores.
    candidates = {hit for hit, _ in pairs if hit >= FLOOR}
    return max((successes(pairs, t) for t in candidates), default=0)


def summarize(pairs):
    return {
        "hits_at_003": sum(hit >= PRIMARY for hit, _ in pairs),
        "alerts_at_003": sum(control >= PRIMARY for _, control in pairs),
        "success_at_003": successes(pairs, PRIMARY),
        "success_at_015": successes(pairs, .15),
        "blocked_hits_at_003": sum(control >= hit >= PRIMARY for hit, control in pairs),
        "max_success": upper_bound(pairs),
    }


def audit():
    source = OUT / "challenge.csv"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != SOURCE_SHA256:
        raise ValueError("Check challenge.csv against the frozen Shift120 inputs")
    with source.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    models = {f"{arm}_s{s}" for arm in ARMS for s in SEEDS} | {"movement", "raw_diff"}
    pages = {f"s{i:03d}" for i in range(1, 121)}
    if (len(rows) != len(models)*len(pages)
            or {(r["model"], r["id"]) for r in rows} != {(m, p) for m in models for p in pages}):
        raise ValueError("Expected 120 matched pages per method and seed")
    result = {"source_sha256": digest, "scenarios": len(pages), "min_confidence": FLOOR,
              "primary_confidence": PRIMARY, "exploratory": True}
    for control in ("benign", "benign_align"):
        per_run = {m: [] for m in sorted(models)}
        for r in rows:
            scores = (float(r["target"]), float(r[control]))
            if not all(x == 0 or FLOOR <= x <= 1 for x in scores):
                raise ValueError("Invalid detection score")
            per_run[r["model"]].append(scores)
        per_arm = {}
        for arm in ARMS:
            joint = [p for seed in SEEDS for p in per_run[f"{arm}_s{seed}"]]
            blocked = {r["id"] for r in rows if r["model"].startswith(arm + "_s")
                       and float(r[control]) >= float(r["target"]) >= PRIMARY}
            per_arm[arm] = {"max_sum_with_one_threshold_across_seeds": upper_bound(joint),
                            "distinct_pages_with_blocked_hits": len(blocked)}
        result[control] = {"per_run": {m: summarize(p) for m, p in per_run.items()},
                           "across_seeds": per_arm}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = audit()
    if args.check:
        if report != json.loads((OUT / "eval_thresholds.json").read_text("utf-8")):
            raise SystemExit("Mismatch in eval_thresholds.json")
        print("OK: fixed Shift120 forecasts, 120 scenarios, 3 seeds, 2 alert definitions")
    else:
        print(json.dumps(report, indent=2))
