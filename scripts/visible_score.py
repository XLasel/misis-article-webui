"""Audit the two frozen methods and the human-readable scroll strata offline."""

import json
import re
from collections import Counter
from urllib.parse import urlsplit

if __package__:
    from . import guard_score as guard
else:
    import guard_score as guard

ROOT, read, require, sha = guard.ROOT, guard.read, guard.require, guard.sha
OUT = ROOT / "results/visible"
DATA = ROOT / "reports/visible/data"
STATES = ("readable", "hidden", "uncertain")
ACTIONS = ("near", "far", "back", "keys")
SCREENS = ("good", "bad", *ACTIONS)
REMOVED = {"margin", "reflow", "bright_wrap", "inner_wrap"}
LOCK = [
    "experiments/visible/README.md",
    "results/visible/manifest.json",
    "results/guard/extra_run.json",
    "scripts/visible_capture.py",
    "scripts/visible_score.py",
    "scripts/visible_trial.py",
    "scripts/guard_score.py",
    "scripts/overlap_score.py",
]


def cluster(name):
    parts = (
        3
        if name.endswith(
            (".spb.ru", ".msk.ru", ".edu.ru", ".ac.ru", ".org.ru", ".net.ru")
        )
        else 2
    )
    return ".".join(name.split(".")[-parts:])


def previous():
    seen = guard.known()
    for path in (
        "text-overlap/manifest",
        "local-pair/dev_manifest",
        "freshnat/manifest",
        "glyphs/manifest",
        "guard/manifest",
        "guard/extra",
    ):
        seen.update(guard.host(r) for r in read(ROOT / f"results/{path}.json"))
    return seen


def size(c, key):
    extra = 2 if key == "ok" else int(key.startswith("good"))
    return {"width": c["width"] + extra * c["step"], "height": c["height"]}


def validate(cases, excluded=()):
    seen = previous() | set(excluded)
    groups = set(map(cluster, seen))
    require(
        0 < len(cases) <= 24 and len({c["id"] for c in cases}) == len(cases), "sample"
    )
    for c in cases:
        site = guard.host(c)
        require(
            not guard.duplicate(site, seen) and cluster(site) not in groups,
            "repeat domain " + site,
        )
        groups.add(cluster(site))
        seen.add(site)
        u = urlsplit(c["url"])
        require(
            u.scheme == "https"
            and site.endswith((".ru", ".xn--p1ai"))
            and not (u.username or u.password or u.query or u.fragment),
            "address",
        )
        require(
            re.fullmatch(r"[a-z][0-9]+", c["id"])
            and c["height"] == 910
            and c["step"] > 0
            and c["width"] > 78,
            "geometry",
        )
        require(
            len(c["loads"]) == 2
            and all(r["status"] == 200 and r["utc"] for r in c["loads"])
            and c["loads"][0]["utc"] < c["loads"][1]["utc"],
            "reload",
        )
        require(
            set(c["frames"]) == {"ok", *SCREENS, *(s + "2" for s in SCREENS)}
            and all(re.fullmatch("[a-f0-9]{64}", v) for v in c["frames"].values()),
            "screenshots",
        )
        for key, b in [
            ("ok", "ok_box"),
            ("good", "good_box"),
            ("bad", "box"),
            ("good2", "repeat_good"),
            ("bad2", "repeat_box"),
        ]:
            require(guard.inside(c[b], size(c, key)), key + " label")
            if key.startswith("bad"):
                x, y, w, h = c[b]
                require(
                    y <= c["y"] < y + h
                    and x <= c["width"] - (78 if key == "bad2" else 32) < x + w,
                    "pointer " + c["id"],
                )
        require(c["access"] in STATES and c["text"] and c["note"], "annotation")
        require(len(c["proof"]) == 2, "evidence")
        for i, proof in enumerate(c["proof"]):
            require(
                len(proof) == len(set(proof)) and set(proof) <= set(ACTIONS), "action"
            )
            for tag in proof:
                suffix = "2" if i else ""
                require(
                    c["frames"][tag + suffix] != c["frames"]["bad" + suffix],
                    "no change",
                )
        require((c["access"] == "readable") == any(c["proof"]), "access label")


def summarize(pairs):
    if not pairs:
        return {"n": 0}
    result = guard.summarize(pairs, ("pixel", "plus"))
    result["removed"] = [
        {"id": c["id"], "view": tag, "rank": k, "reason": e["reason"]}
        for c, r in pairs
        for tag, events in r["views"].items()
        for k, e in enumerate(events, 1)
        if e["reason"] in REMOVED
    ]
    result["actions"] = dict(
        Counter(
            tag
            for c, _ in pairs
            for tag in ACTIONS
            if all(tag in view for view in c["proof"])
        )
    )
    return result


def annotated():
    # The legacy scorer distinguishes wrapped controls from single-line targets.
    cases = read(OUT / "manifest.json")
    validate(cases)
    return [{**c, "kind": "cut"} for c in cases]


def calculate():
    run = read(OUT / "run.json")
    require(not run["code"]["dirty"] and run["code"]["commit"], "trial")
    require(
        sha(OUT / "rows.json") == run["rows"] and set(run["files"]) == set(LOCK),
        "trial files",
    )
    # Score the immutable inference output with the corrected schema adapter.
    scoring = read(OUT / "scoring.json")
    require(sha(OUT / "run.json") == scoring["run"], "run hash")
    require("scripts/visible_score.py" in scoring["files"], "scorer")
    for p, v in scoring["files"].items():
        require(sha(ROOT / p) == v, "scoring input " + p)
    for meta in (
        run,
        read(ROOT / "results/guard/extra_run.json"),
        read(ROOT / "results/guard/run.json"),
    ):
        require(
            all(
                sha(ROOT / k) == v
                for k, v in meta["files"].items()
                if k != "scripts/visible_score.py"
            ),
            "changed input",
        )
        for k in ("models", "seed", "settings"):
            require(meta[k] == run[k], k)
    cases = annotated()
    pairs = list(zip(cases, read(OUT / "rows.json"), strict=True))
    for c, r in pairs:
        require(
            c["id"] == r["id"]
            and set(r["views"]) == set(guard.VIEWS) == set(r["pixel"]),
            "pair",
        )
        for view, events in r["views"].items():
            require(
                r["pixel"][view] == guard.boxes(events, "pixel") and len(events) <= 3,
                "proposals",
            )
            for e in events:
                require(
                    e["reason"] in REMOVED | {"alert", "prior_edge", "dots"}
                    and guard.inside(e["box"], size(c, guard.VIEWS[view][1])),
                    "prediction",
                )
    return {
        "all": summarize(pairs),
        **{
            s: summarize([(c, r) for c, r in pairs if c["access"] == s]) for s in STATES
        },
    }


if __name__ == "__main__":
    print(json.dumps(calculate(), indent=2, ensure_ascii=False))
