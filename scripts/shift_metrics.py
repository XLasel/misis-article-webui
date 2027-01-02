"""Rescore Shift120 localization and replay the fixed contour checks on request."""
import argparse
import csv
import io
import json
import math
import subprocess
from datetime import datetime, timezone
from pathlib import Path

if __package__:
    from . import score_phase as phase
else:
    import score_phase as phase

require = phase.require
OUT = phase.ROOT / "results/shift-metrics"
CHALLENGE = phase.ROOT / "results/paired/challenge.csv"
VIEWS = ("after", "benign")
PEAK, MARGIN = 2 ** -0.5, 0.05
# Vary one threshold at a time. None disables just that check.
SETTINGS = {
    "peak_only": [PEAK, None], "margin_only": [None, MARGIN],
    "peak_060": [0.60, MARGIN], "peak_080": [0.80, MARGIN],
    "margin_025": [PEAK, 0.025], "margin_100": [PEAK, 0.10],
}
FIELDS = ("id", "view", *SETTINGS)


def metrics(rows):
    """Each row gives a hit, a box on the displaced view and a box on its control."""
    tp = fp_shift = fp_control = abstained = joint = 0
    for hit, box, control in rows:
        require(box in (0, 1) and control in (0, 1) and hit in (0, 1) and hit <= box,
                "Expected one box or none per comparison and a box for every hit")
        tp += hit
        fp_shift += box - hit
        fp_control += control
        abstained += 1 - box
        joint += hit * (1 - control)
    fp, fn = fp_shift + fp_control, fp_shift + abstained
    require(tp + fn > 0, "Empty set")
    return dict(tp=tp, fp_shift=fp_shift, fp_control=fp_control, fp=fp, fn=fn,
                abstained_shift=abstained, joint=joint,
                precision=tp / (tp + fp) if tp + fp else None,
                recall=tp / (tp + fn), f1=2 * tp / (2 * tp + fp + fn))


def observation(case, method):
    result = phase.outcome(case, method)
    return result["H"], int(case[method]["after"] is not None), result["C"]


def raw_diff():
    # The unfiltered bounding rectangle also has at most one prediction per view.
    with CHALLENGE.open(encoding="utf-8", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["model"] == "raw_diff"]
    require([r["id"] for r in rows] == phase.IDS, "Incomplete difference baseline")
    fields = ("target", "any", "benign")
    require(all(float(r[k]) in (0, 1) for r in rows for k in fields), "Nonbinary baseline")
    return [tuple(int(float(r[k])) for k in fields) for r in rows]


def expand(cases, decisions):
    """A threshold can only suppress the box already stored for the unchecked method."""
    records = csv.DictReader(io.StringIO(decisions))
    require(tuple(records.fieldnames or ()) == FIELDS, "Unexpected decision columns")
    rows = list(records)
    expected = [(i, v) for i in phase.IDS for v in VIEWS]
    require([(r["id"], r["view"]) for r in rows] == expected, "Missing or reordered decisions")
    for pos, original in enumerate(cases):
        c = dict(original)
        for method in SETTINGS:
            c[method] = {}
        for view, row in zip(VIEWS, rows[2*pos:2*pos+2]):
            candidate = c["contours_no_thresholds"][view]
            require(None not in row and all(row[m] in ("0", "1") for m in SETTINGS),
                    "Expected binary decisions")
            keep = {m: row[m] == "1" for m in SETTINGS}
            require(candidate is not None or not any(keep.values()), "Missing candidate")
            both = keep["peak_only"] and keep["margin_only"]
            require((candidate if both else None) == c["contours"][view],
                    "Two single checks must reproduce the original decision")
            require(keep["peak_080"] <= both <= keep["peak_060"] <= keep["margin_only"]
                    and keep["margin_100"] <= both <= keep["margin_025"] <= keep["peak_only"],
                    "Non-monotone threshold decisions")
            for method in SETTINGS:
                c[method][view] = candidate if keep[method] else None
        yield c


def summarize(decisions):
    phase.verify()
    cases = list(expand(phase.read(phase.OUT / "cases.json"), decisions))
    result = {m: metrics(observation(c, m) for c in cases) for m in (*phase.VARIANTS, *SETTINGS)}
    result["raw_diff"] = metrics(raw_diff())
    return result


def provenance():
    inputs = [Path(__file__), CHALLENGE, phase.OUT / "cases.json", phase.OUT / "run.json"]
    return dict(iou=phase.IOU, input_sha256=phase.INPUTS, thresholds=SETTINGS,
                source_sha256_lf={p.name: phase.text_sha(p) for p in inputs})


def verify(folder=OUT):
    run = phase.read(folder / "run.json")
    require(run["protocol"] == provenance(), "Changed Shift120 inputs, source or thresholds")
    require(run["environment"]["packages"] == phase.pins(), "Changed image libraries")
    for name in ("decisions.csv", "summary.json"):
        require(phase.text_sha(folder / name) == run["output_sha256_lf"][name], f"Changed {name}")
    result = summarize((folder / "decisions.csv").read_text(encoding="utf-8"))
    require(result == phase.read(folder / "summary.json"), "Inconsistent Shift120 metrics")
    return result


def replay(path):
    if __package__:
        from . import run_phase as run
    else:
        import run_phase as run

    env = run.environment()
    base = run.base
    require((PEAK, MARGIN) == (base.MIN_CORRELATION, base.MIN_MARGIN), "Changed baseline")
    methods = {"raw_diff": base.raw_diff}
    for name, (peak, margin) in SETTINGS.items():
        shift = run.bind(base._translation,
                         MIN_CORRELATION=peak if peak is not None else -math.inf,
                         MIN_MARGIN=margin if margin is not None else -math.inf)
        methods[name] = run.bind(base.detect, _translation=shift)
    additional = run.bind(run.predict, METHODS=methods)
    predictions = []

    def collect(before, after):
        # The frozen reader visits both views in order and verifies all 360 JPEGs.
        predictions.append(additional(before, after))
        return run.predict(before, after)

    cases = run.bind(run.infer, predict=collect)(path)
    require(cases == phase.read(phase.OUT / "cases.json"), "Original boxes or labels changed")
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(FIELDS)
    for i, (c, ref) in enumerate(zip(cases, raw_diff(), strict=True)):
        c["raw_diff"] = {}
        for j, view in enumerate(VIEWS):
            boxes = predictions[2*i+j]
            c["raw_diff"][view] = boxes["raw_diff"]
            for name in SETTINGS:
                require(boxes[name] in (None, c["contours_no_thresholds"][view]),
                        f"{c['id']} {view}: {name} changed box geometry")
            writer.writerow([c["id"], view, *(int(boxes[m] is not None) for m in SETTINGS)])
        require(observation(c, "raw_diff") == ref, f"{c['id']}: different raw difference result")
    return env, buf.getvalue()


def save(folder, env, decisions):
    summary = summarize(decisions)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=phase.ROOT, text=True).strip()
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "decisions.csv").write_bytes(decisions.encode())
    (folder / "summary.json").write_bytes((json.dumps(summary, indent=2) + "\n").encode())
    run = dict(experiment="Shift120 localization and post hoc threshold checks",
               recorded_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
               base_commit=head, environment=env, checkpoint=None, random_seed=None,
               protocol=provenance(), output_sha256_lf={
                   f: phase.text_sha(folder / f) for f in ("decisions.csv", "summary.json")})
    (folder / "run.json").write_bytes((json.dumps(run, indent=2) + "\n").encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--check", action="store_true", help="rescore archived decisions offline")
    source.add_argument("--data", type=Path, help="replay shift120-v1.zip or a challenge directory")
    parser.add_argument("--output", type=Path, help="save a replay in a new directory")
    args = parser.parse_args()
    if args.output and not args.data:
        parser.error("--output requires --data")
    if args.data:
        env, decisions = replay(args.data)
        if args.output:
            save(args.output, env, decisions)
        else:
            require(decisions == (OUT / "decisions.csv").read_text(encoding="utf-8"),
                    "Threshold decisions differ from archive")
    scores = verify(args.output or OUT)
    print("method tp fp_shift fp_control fp fn abstained_shift joint precision recall f1")
    for method, row in scores.items():
        print(method, *(round(x, 6) if isinstance(x, float) else x for x in row.values()))


if __name__ == "__main__":
    main()
