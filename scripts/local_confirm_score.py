"""Reproduce the two transfer comparisons without checkpoints or screenshots."""

import json
from statistics import mean

if __package__:
    from . import local_pair_score as base
    from .local_order import order
else:
    import local_pair_score as base
    from local_order import order

ROOT, OUT, read, sha, require = base.ROOT, base.OUT, base.read, base.sha, base.require
DEST = ROOT / "results/local-confirm"
METHODS = (*base.NAMES, "upper", "ordered_light", "ordered")
PAIRS = {**base.PAIRS, "reverse": ("ok", "good")}
LOCK = [
    *base.PINNED,
    "experiments/local-confirm/README.md",
    "experiments/local-pair/diagnostic.md",
    "results/local-pair/manifest.json",
    "scripts/local_pair_score.py",
    "scripts/local_pair_control.py",
    "scripts/local_order.py",
    "scripts/local_confirm_trial.py",
    "scripts/local_confirm_score.py",
]


def check(cases):
    base.check(cases, False)
    old = read(OUT / "manifest.json")
    base.check(old + cases, False)
    for c in cases:
        require(
            c["ok"]
            and (c["bad"]["width"] - c["good"]["width"])
            * (c["good"]["width"] - c["ok"]["width"])
            > 0,
            "wrong direction",
        )


def extend(feats, rows, edge):
    return dict(
        **rows,
        upper=[edge] if edge else [],
        ordered=[b["box"] for b in order(feats)],
        ordered_light=[b["box"] for b in order(feats, "no_yolo")],
    )


def calc(cases, rows, extra=None):
    counts = {}
    sites = {}
    for c, r in zip(cases, rows, strict=True):
        assert c["id"] == r["id"]
        cid = c["id"]
        v = r["views"]
        require(
            set(PAIRS) == set(v) and all(set(x) == set(METHODS) for x in v.values()),
            "methods",
        )
        targets = [c["box"]]
        if extra is not None:
            for t in extra[cid]:
                x, y, w, h = t["box"]
                require(
                    0 <= x < x + w <= c["bad"]["width"]
                    and 0 <= y < y + h <= c["bad"]["height"]
                    and t["note"],
                    "bounds",
                )
                targets.append(t["box"])
        site = sites[cid] = {}
        for m in METHODS:
            outcomes = []
            for j in range(3 if m == "legacy" else 1):

                def chosen(k):
                    b = v[k][m]
                    return b[j] if j < len(b) else None

                box = chosen("first")
                hit = base.iou(box, c["box"]) >= 0.5
                repeat = base.iou(chosen("repeat"), c["repeat_box"]) >= 0.5
                more = any(base.iou(box, b) >= 0.5 for b in targets)
                low, high = base.agreement(
                    box, c["box"], c["bad"]["width"], c["bad"]["height"]
                )
                rev = bool(chosen("reverse"))
                ctrl = bool(chosen("control"))
                top3 = (
                    hit
                    if m == "legacy"
                    else any(base.iou(b, c["box"]) >= 0.5 for b in v["first"][m])
                )
                vals = dict(
                    hit=hit,
                    signal=bool(box),
                    top3=top3,
                    repeat=repeat,
                    both=hit and repeat,
                    control=ctrl,
                    stable=bool(chosen("stable")),
                    reverse=rev,
                    aligned=hit and not rev,
                    neither=hit and not rev and not ctrl,
                    minimum=low,
                    maximum=high,
                    strict=base.iou(box, c["box"]) >= 0.75,
                )
                if extra is not None:
                    vals["additional"] = more
                outcomes.append(vals)
            site[m] = {k: mean(int(v[k]) for v in outcomes) for k in outcomes[0]}
    for m in METHODS:
        counts[m] = {
            k: round(sum(s[m][k] for s in sites.values()), 6)
            for k in next(iter(sites.values()))[m]
        }
    diff = {}
    for m in METHODS:
        x = [round(3 * (s["ordered"]["hit"] - s[m]["hit"])) for s in sites.values()]
        diff[m] = dict(
            won=sum(z > 0 for z in x),
            lost=sum(z < 0 for z in x),
            resampling=base.interval(x, 3),
        )
    return dict(
        sites=len(sites),
        kinds=dict(base.Counter(c["kind"] for c in cases)),
        counts=counts,
        ordered_minus=diff,
        sites_detail=sites,
    )


def diagnostic():
    first = base.verify()
    ctrl = read(OUT / "controls.json")
    require(
        ctrl["run"] == sha(OUT / "run.json")
        and not ctrl["code"]["dirty"]
        and ctrl["source"] == sha(ROOT / "scripts/local_pair_control.py")
        and ctrl["design"] == sha(ROOT / "experiments/local-pair/diagnostic.md"),
        "control provenance",
    )
    cases = read(OUT / "manifest.json")
    rows = read(OUT / "rows.json")
    other = read(OUT / "additional.json")
    require([a["id"] for a in other] == [c["id"] for c in cases], "annotations")
    for r, e, a in zip(rows, read(OUT / "evidence.json"), ctrl["cases"], strict=True):
        require(
            a["id"] == r["id"] and a["reverse"] == base.predictions(**a["raw"]),
            "control results",
        )
        for k, key in [("first", "bad"), ("control", "ok"), ("reverse", "good")]:
            f = a["raw"]["feats"] if k == "reverse" else e["views"][k]["feats"]
            r["views"][k] = extend(
                f, a["reverse"] if k == "reverse" else r["views"][k], a["edge"][key]
            )
        for k in ["repeat", "stable"]:
            r["views"][k] = extend(e["views"][k]["feats"], r["views"][k], None)
    result = calc(cases, rows, {x["id"]: x["more"] for x in other})
    # The single-frame diagnostic was not run on the repeats.
    for d in (result["counts"], *result["sites_detail"].values()):
        for k in ("repeat", "both", "stable"):
            del d["upper"][k]
    for m in base.NAMES:
        for k, val in result["counts"][m].items():
            if k in first["counts"][m]:
                require(val == first["counts"][m][k], "primary outcome")
    return result


def verify():
    require(diagnostic() == read(OUT / "diagnostic.json"), "supplementary outcomes")
    meta = read(DEST / "run.json")
    ref = read(OUT / "run.json")
    require(not meta["code"]["dirty"] and meta["code"]["commit"], "commit")
    require(meta["pinned"] == {f: sha(ROOT / f) for f in LOCK}, "settings")
    for k in ["manifest", "rows", "evidence"]:
        require(meta[k] == sha(DEST / f"{k}.json"), k)
    for k in ["settings", "ocr", "cnn", "legacy", "yolo", "cutoff", "environment"]:
        require(meta[k] == ref[k], k)
    cases = read(DEST / "manifest.json")
    rows = read(DEST / "rows.json")
    check(cases)
    for r, f in zip(rows, read(DEST / "evidence.json"), strict=True):
        require(r["id"] == f["id"] and set(f["views"]) == set(PAIRS), "order")
        for key, z in f["views"].items():
            raw = {k: z[k] for k in ("single", "reference", "feats")}
            require(
                r["views"][key]
                == extend(z["feats"], base.predictions(**raw), z["upper"]),
                "proposal order",
            )
    result = calc(cases, rows)
    require(result == read(DEST / "summary.json"), "totals")
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", required=True, action="store_true")
    parser.parse_args()
    ans = verify()
    print(ans["sites"], ans["counts"]["ordered"])
