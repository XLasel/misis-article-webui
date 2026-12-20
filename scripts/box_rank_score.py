"""Standard-library replay from raw proposal features. No network, screenshots or torch."""

import argparse
from math import comb
from statistics import median

if __package__:
    from . import local_pair_score as base, local_confirm_score as prev
    from .box_rank import (
        ROOT,
        DEST,
        CONF,
        OUT,
        MODES,
        data,
        read,
        sha,
        require,
        iou,
        predict,
        responses,
        heuristic,
        host,
    )
else:
    import local_pair_score as base, local_confirm_score as prev
    from box_rank import (
        ROOT,
        DEST,
        CONF,
        OUT,
        MODES,
        data,
        read,
        sha,
        require,
        iou,
        predict,
        responses,
        heuristic,
        host,
    )

NAMES = (*prev.METHODS, *MODES)
LOCK = [
    *prev.LOCK,
    "scripts/box_rank_score.py",
    "scripts/box_rank_trial.py",
    "scripts/box_rank_manifest.py",
    "results/box-rank/train.json",
    "results/box-rank/model.json",
    "results/box-rank/folds.json",
    "results/local-confirm/manifest.json",
]


def check(cases):
    prev.check(cases)
    prior = {r["site"] for r in data()}
    for c in cases:
        require(host(c["url"]) not in prior, "old host")
        require(
            c["bad"]["width"] + c["ok"]["width"] == 2 * c["good"]["width"],
            "unequal step",
        )
        for k, b in [("good", "good_box"), ("ok", "ok_box")]:
            x, y, w, h = c[b]
            require(
                w > 0
                and h > 0
                and x >= 0
                and y >= 0
                and x + w <= c[k]["width"]
                and y + h <= c[k]["height"],
                "control box",
            )
        require(
            all(
                c[a]["sha256"] != c[b]["sha256"]
                for a, b in [("bad", "good"), ("bad2", "good2"), ("ok", "good")]
            ),
            "duplicate states",
        )


def verify_train():
    tr = read(DEST / "train.json")
    require(not tr["code"]["dirty"] and tr["code"]["commit"], "fit code")
    require(
        all(sha(ROOT / k) == v for k, v in tr["sources"].items()), "training inputs"
    )
    for k in ("model", "folds"):
        require(tr[k] == sha(DEST / f"{k}.json"), k)
    models = read(DEST / "model.json")
    samples = data()
    for m, cv in read(DEST / "folds.json").items():
        if m != "retuned":
            expected = dict(sites=0, proposals=0, matches=0, alternatives=0, controls=0)
            for s in samples:
                overlaps = [iou(f["box"], s["target"]) for f in s["positive"][0]]
                pos = sum(a >= 0.50 for a in overlaps)
                expected["proposals"] += len(overlaps)
                if pos:
                    expected["sites"] += 1
                    expected["matches"] += pos
                    expected["alternatives"] += sum(a < 0.30 for a in overlaps)
                    expected["controls"] += len(s["negative"][0])
            require(expected == cv["counts"], "training counts")
        else:
            require(not models[m]["params"], "threshold only")
        checked = []
        for run in cv["search"]:
            rows = run["rows"]
            require(
                [v["id"] for v in rows] == [x["id"] for x in samples],
                "fold completeness",
            )
            scores = {
                r[key]
                for r in rows
                for key in ("positive", "negative")
                if r[key] is not None
            }
            possibilities = []
            for cut in scores:
                signal = control = hits = joint = 0
                for r in rows:
                    above = r["positive"] is not None and r["positive"] >= cut
                    alert = r["negative"] is not None and r["negative"] >= cut
                    hit = above and r["correct"]
                    signal += above
                    control += alert
                    hits += hit
                    joint += hit and not alert
                possibilities.append((joint, hits, -control, -signal, cut))
            choice = max(possibilities)
            require(
                choice
                == (
                    run["aligned"],
                    run["hit"],
                    -run["control"],
                    -run["signal"],
                    run["threshold"],
                ),
                "threshold selection",
            )
            checked.append((*choice[:4], run["reg"] or 0, choice[4]))
        require(
            max(checked)[-2:] == (models[m]["reg"] or 0, models[m]["threshold"]),
            "parameter selection",
        )
    return models


def all_boxes(raw, size, models):
    previous = prev.extend(
        raw["feats"],
        base.predictions(**{k: raw[k] for k in ["feats", "reference", "single"]}),
        raw["upper"],
    )
    for m in MODES:
        previous[m] = [o["box"] for o in predict(raw["feats"], size, models[m], m)]
    return previous


def breakdown(c, r, z, models, mode):
    feats = z["views"]["first"]["feats"]
    size = [c["bad"]["width"], c["bad"]["height"]]
    scores = responses(feats, size, models[mode]["params"], mode)
    threshold = models[mode]["threshold"]
    order = sorted(range(len(feats)), key=lambda i: -scores[i])
    matches = [
        j for j, i in enumerate(order, 1) if iou(feats[i]["box"], c["box"]) >= 0.50
    ]
    first = matches[0] if matches else None
    rank = 0 if not matches else first
    survived = bool(matches and scores[order[first - 1]] >= threshold)
    chosen = r["views"]["first"][mode]
    found = [i for i, b in enumerate(chosen, 1) if iou(b, c["box"]) >= 0.50]
    stage = (
        "missing"
        if not matches
        else "cut"
        if not survived
        else "discarded"
        if not found
        else "hit"
        if found[0] == 1
        else "lower"
    )
    require(not found or survived, "threshold")
    return dict(raw_rank=rank, stage=stage)


def summary(cases, rows, evidence, models):
    sites = {}
    losses = {}
    for c, r, z in zip(cases, rows, evidence, strict=True):
        cid = c["id"]
        require(cid == r["id"] == z["id"], "order")
        require(set(z["views"]) == set(r["views"]) == set(prev.PAIRS), "views")
        for view, (_, to) in prev.PAIRS.items():
            size = [c[to]["width"], c[to]["height"]]
            require(
                r["views"][view] == all_boxes(z["views"][view], size, models),
                "prediction",
            )

        def projected(names):
            # Reuse the locked site estimator. Each new single-run method occupies
            # one existing single-run slot. Legacy remains averaged over seeds.
            return dict(
                id=cid,
                views={
                    key: {m: v[names.get(m, m)] for m in prev.METHODS}
                    for key, v in r["views"].items()
                },
            )

        site = prev.calc([c], [projected({})])["sites_detail"][cid]
        slots = dict(zip(("match", "no_yolo", "full"), MODES, strict=True))
        new = prev.calc([c], [projected(slots)])["sites_detail"][cid]
        site.update({name: new[k] for k, name in slots.items()})
        sites[cid] = site
        losses[cid] = {m: breakdown(c, r, z, models, m) for m in MODES}
    counts = {
        m: {
            k: round(sum(s[m][k] for s in sites.values()), 6)
            for k in next(iter(sites.values()))[m]
        }
        for m in NAMES
    }
    comparisons = {}
    for m in NAMES[:-3] + ("retuned", "light"):
        delta = [round(3 * (s["learned"]["hit"] - s[m]["hit"])) for s in sites.values()]
        win = sum(d > 0 for d in delta)
        lose = sum(d < 0 for d in delta)
        n = win + lose
        comparisons[m] = dict(
            won=win,
            lost=lose,
            tied=len(cases) - n,
            sign=min(
                1.0, 2 * sum(comb(n, i) for i in range(min(win, lose) + 1)) / 2**n
            ),
            resampling=base.interval(delta, 3),
        )
    return dict(
        sites=len(cases),
        kinds=dict(base.Counter(c["kind"] for c in cases)),
        counts=counts,
        sites_detail=sites,
        learned_minus=comparisons,
        losses=losses,
        coverage={
            m: dict(
                stages=dict(base.Counter(l[m]["stage"] for l in losses.values())),
                unfiltered=sum(l[m]["raw_rank"] == 1 for l in losses.values()),
            )
            for m in MODES
        },
        median_boxes=median(
            len(set(tuple(f["box"]) for f in z["views"]["first"]["feats"]))
            for z in evidence
        ),
    )


def verify():
    models = verify_train()
    meta = read(DEST / "run.json")
    require(meta["code"]["commit"] and not meta["code"]["dirty"], "trial code")
    require(meta["pinned"] == {f: sha(ROOT / f) for f in LOCK}, "pinned")
    for k in ["manifest", "rows", "evidence"]:
        require(meta[k] == sha(DEST / f"{k}.json"), k)
    require(meta["ranker"] == sha(DEST / "model.json"), "model")
    ref = read(CONF / "run.json")
    for k in ["settings", "ocr", "cnn", "legacy", "yolo", "cutoff", "environment"]:
        require(meta[k] == ref[k], k)
    cases = read(DEST / "manifest.json")
    check(cases)
    total = summary(
        cases, read(DEST / "rows.json"), read(DEST / "evidence.json"), models
    )
    require(total == read(DEST / "summary.json"), "totals")
    return total


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true", required=True)
    p.parse_args()
    ans = verify()
    print(ans["sites"], ans["counts"]["learned"])
