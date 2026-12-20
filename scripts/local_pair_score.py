"""Rescore locked proposals and both negative-control protocols, stdlib only."""

from collections import Counter
import argparse
from itertools import product
from statistics import mean
from urllib.parse import urlsplit
from math import comb

if __package__:
    from .ru_score import ROOT, sha, read, require, iou
    from .local_pair_rank import rank, MODES, CUTOFF
    from .screen_pairs import interval
else:
    from ru_score import ROOT, sha, read, require, iou
    from local_pair_rank import rank, MODES, CUTOFF
    from screen_pairs import interval

OUT = ROOT / "results/local-pair"
PAIRS = dict(
    first=("good", "bad"),
    repeat=("good2", "bad2"),
    control=("good", "ok"),
    stable=("good", "good2"),
)
NAMES = ("legacy", "yolo", *MODES)
PINNED = [
    "experiments/local-pair/README.md",
    "experiments/local-pair/freeze.md",
    "experiments/ru-pages/sites.json",
    "experiments/screen-only/sites.json",
    "results/natural-layout/manifest.json",
    "results/line-net/run.json",
    "results/final/selection.json",
    "results/price288/freeze.json",
    *[
        "scripts/" + f + ".py"
        for f in (
            "local_pair",
            "local_pair_trial",
            "local_pair_rank",
            "line_net",
            "natural_trial",
            "screen_methods",
            "screen_trial",
            "ru_trial",
            "ru_methods",
            "price_trial",
            "run_reference",
            "shift_baseline",
            "reference_input",
        )
    ],
]


def host(url):
    return urlsplit(url).hostname.lower().removeprefix("www.")


def prior():
    old = {host(r["url"]) for r in read(ROOT / "results/natural-layout/manifest.json")}
    for experiment in ("ru-pages", "screen-only"):
        old.update(host(v[0]) for v in read(ROOT / f"experiments/{experiment}/sites.json").values())
    return old


def check(cases, dev):
    import re

    known = prior()
    seen = set()
    require(cases and len(cases) == len({c["id"] for c in cases}), "duplicate id")
    for c in cases:
        site = host(c["url"])
        require(
            re.fullmatch("[a-z0-9_-]+", c["id"])
            and site not in seen
            and (dev or site not in known),
            "site split or id",
        )
        seen.add(site)
        require(c["kind"] in ("clip", "overlap") and c["note"], "label")
        for k in ("good", "bad"):
            require(
                all(c[k][a] == c[k + "2"][a] for a in ("width", "height", "scroll_y")), "repeat"
            )
        keys = ["bad", "good"] + (["ok"] if c.get("ok") else [])
        require(len(set(c[k]["width"] for k in keys)) == len(keys), "width contrast")
        for a in ("height", "scroll_y"):
            require(len(set(c[k][a] for k in keys)) == 1, "scroll or height changed")
        for key, view in [("box", "bad"), ("repeat_box", "bad2")]:
            x, y, w, h = c[key]
            require(
                0 <= x < x + w <= c[view]["width"] and 0 <= y < y + h <= c[view]["height"], "bounds"
            )


def predictions(feats, reference, single):
    # Previous method has one response per seed. Its class, if present, is ignored.
    require(len(reference) == 3, "need three fixed reference runs")
    y = [b[2:] for b in sorted(single, key=lambda b: -b[1]) if b[1] >= 0.03][:3]
    return dict(
        legacy=[b[:4] if b else None for b in reference],
        yolo=y,
        **{m: [item["box"] for item in rank(feats, m)] for m in MODES},
    )


def agreement(box, truth, w, h):
    x, y, a, b = truth
    vals = []
    for l, t, r, d in product((-2, 0, 2), repeat=4):
        left, top = max(0, x + l), max(0, y + t)
        right, bot = min(w, x + a + r), min(h, y + b + d)
        require(left < right and top < bot, "degenerate perturbation")
        vals.append(iou(box, [left, top, right - left, bot - top]))
    return min(vals) >= 0.5, max(vals) >= 0.5


def measure(cases, rows):
    data = {}
    for c, r in zip(cases, rows, strict=True):
        require(c["id"] == r["id"], "order")
        item = data[c["id"]] = {}
        has = bool(c.get("ok"))
        require(set(r["views"]) == {k for k in PAIRS if has or k != "control"}, "missing pair")
        for m in NAMES:
            vals = []
            for j in range(3 if m == "legacy" else 1):

                def chosen(key):
                    group = r["views"][key][m]
                    return group[j] if j < len(group) else None

                box = chosen("first")
                first = iou(box, c["box"])
                second = iou(chosen("repeat"), c["repeat_box"])
                top = (
                    first
                    if m == "legacy"
                    else max((iou(b, c["box"]) for b in r["views"]["first"][m]), default=0)
                )
                lo, hi = agreement(box, c["box"], c["bad"]["width"], c["bad"]["height"])
                val = dict(
                    signal=bool(box),
                    hit=first >= 0.5,
                    relaxed=first >= 0.25,
                    strict=first >= 0.75,
                    top3=top >= 0.5,
                    repeat=second >= 0.5,
                    both=first >= 0.5 and second >= 0.5,
                    stable=bool(chosen("stable")),
                    minimum=lo,
                    maximum=hi,
                )
                if has:
                    val.update(
                        control=bool(chosen("control")),
                        joint=first >= 0.5 and not chosen("control"),
                    )
                vals.append(val)
            item[m] = {k: sum(int(v[k]) for v in vals) / len(vals) for k in vals[0]}
    return data


def summary(cases, rows):
    data = measure(cases, rows)
    counts = {}
    for m in NAMES:
        outcomes = [r[m] for r in data.values()]
        counts[m] = {
            k: round(sum(r.get(k, 0) for r in outcomes), 6)
            for k in sorted(set.union(*(set(r) for r in outcomes)))
        }
    diffs = {}
    for m in NAMES[:-1]:
        delta = [round(3 * (r["full"]["hit"] - r[m]["hit"])) for r in data.values()]
        won = sum(d > 0 for d in delta)
        lost = sum(d < 0 for d in delta)
        n = won + lost
        # Exact two-sided sign test conditional on the number of discordant sites.
        sign = min(1.0, 2 * sum(comb(n, k) for k in range(min(won, lost) + 1)) / 2**n)
        diffs[m] = dict(
            won=won,
            lost=lost,
            tied=len(data) - n,
            points=round(100 * mean(delta) / 3, 6),
            resampling=interval(delta, 3),
            sign=sign,
        )
    return dict(
        sites=len(data),
        kinds=dict(Counter(c["kind"] for c in cases)),
        controls=sum(bool(c.get("ok")) for c in cases),
        counts=counts,
        full_minus=diffs,
        sites_detail=data,
    )


def verify(prefix=""):
    files = {
        k: OUT / f"{prefix}{k}.json" for k in ["manifest", "run", "rows", "evidence", "summary"]
    }
    meta = read(files["run"])
    require(meta["code"]["commit"] and not meta["code"]["dirty"], "code")
    require(meta["pinned"] == {f: sha(ROOT / f) for f in PINNED}, "source or protocol")
    require(
        meta["cnn"] == read(ROOT / "results/line-net/run.json")["checkpoint_sha256"]
        and meta["yolo"]
        == read(ROOT / "results/final/selection.json")["selected"]["weights_sha256"]
        and meta["cutoff"] == CUTOFF == 0.8,
        "settings",
    )
    freeze = read(ROOT / "results/price288/freeze.json")
    for j in range(3):
        model = freeze["models"][f"pair_s{j}"]
        require(
            meta["legacy"][j]
            == dict(
                seed=j,
                projection=model["B"]["checkpoint_sha256"],
                threshold=freeze["thresholds"][f"B{j}"],
                reference=model["pretrained_sha256"],
            ),
            "fixed weights",
        )
    for k in ("manifest", "rows", "evidence"):
        require(meta[k] == sha(files[k]), k + " hash")
    cases = read(files["manifest"])
    check(cases, prefix == "dev_")
    rows = read(files["rows"])
    for c, row, r in zip(cases, rows, read(files["evidence"]), strict=True):
        require(
            row["id"] == r["id"] == c["id"] and set(r["views"]) == set(row["views"]),
            "linked evidence",
        )
        for k, v in r["views"].items():
            require(row["views"][k] == predictions(**v), "ranking or baseline changed")
    totals = summary(cases, rows)
    require(totals == read(files["summary"]), "recomputed counts")
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", required=True)
    parser.parse_args()
    for prefix in ["dev_", ""]:
        s = verify(prefix)
        print(prefix or "test", s["sites"], s["controls"], s["counts"]["full"])
