"""Recompute the overlap transfer study from saved proposals, using only Python."""

import argparse
from collections import Counter
from urllib.parse import urlsplit

if __package__:
    from . import box_rank_score as rank
else:
    import box_rank_score as rank

ROOT, read, require, sha = rank.ROOT, rank.read, rank.require, rank.sha
DEST = ROOT / "results/text-overlap"
LOCK = [
    *rank.LOCK,
    "experiments/text-overlap/README.md",
    "results/box-rank/manifest.json",
    "results/box-rank/run.json",
    "scripts/overlap_manifest.py",
    "scripts/overlap_trial.py",
    "scripts/overlap_score.py",
]
PRIMARY = "ordered_light"
FRAMES = ("good", "bad", "good2", "bad2", "ok")
STAGES = ("missing", "cut", "discarded", "lower", "hit")


def key(url):
    return rank.host(url).rstrip(".").encode("idna").decode("ascii")


def known():
    previous = rank.base.prior() | {s["site"] for s in rank.data()}
    previous.update(key(c["url"]) for c in read(rank.DEST / "manifest.json"))
    return {key("https://" + name) for name in previous}


def duplicate(name, seen):
    return any(
        name == h or name.endswith("." + h) or h.endswith("." + name) for h in seen
    )


def check(cases):
    rank.check(cases)
    seen = known()
    groups = Counter()
    for c in cases:
        host = key(c["url"])
        require(not duplicate(host, seen), "repeated domain: " + host)
        seen.add(host)
        url = urlsplit(c["url"])
        require(
            url.scheme in ("https", "http")
            and not (url.username or url.password or url.query or url.fragment),
            "public address",
        )
        require(c["kind"] == "overlap", "not a text overlap")
        group = c["id"].partition("_")[0]
        groups[group] += 1
        require(group in ("oa", "ob", "oc") and groups[group] <= 6, "group allocation")
        require(c["dpr"] == 1 and c["locale"] == "ru-RU", "capture settings")
        for frame in FRAMES:
            require(
                len(c[frame]["sha256"]) == 64 and c[frame]["utc"],
                "missing snapshot identity",
            )


def stages(case, answers, proposals, name):
    """Trace the last eligible box for each of the two frozen order rules."""
    valid = [f for f in proposals if rank.iou(f["box"], case["box"]) >= 0.5]

    def passes(f):
        mute = name == PRIMARY or f["local"][1] < f["prior"][1]
        return rank.heuristic(f, "no_yolo" if mute else "full") >= rank.base.CUTOFF

    passed = sum(map(passes, valid))
    where = next(
        (i for i, b in enumerate(answers[name], 1) if rank.iou(b, case["box"]) >= 0.5),
        None,
    )
    require(where is None or passed, "unqualified output")
    stage = (
        "missing"
        if not valid
        else "cut"
        if not passed
        else "discarded"
        if not where
        else "hit"
        if where == 1
        else "lower"
    )
    return {"valid": len(valid), "passed": passed, "stage": stage}


def paired(sites, field):
    left, right = PRIMARY, "ordered"
    diffs = {k: r[left][field] - r[right][field] for k, r in sites.items()}
    return {
        "only_without": [k for k, d in diffs.items() if d > 0],
        "only_with": [k for k, d in diffs.items() if d < 0],
        "tied": sum(d == 0 for d in diffs.values()),
    }


def summary(cases, rows, evidence, models):
    total = rank.summary(cases, rows, evidence, models)
    for name in (PRIMARY, "ordered"):
        counts = Counter()
        for c, r, z in zip(cases, rows, evidence, strict=True):
            cid = c["id"]
            loss = stages(c, r["views"]["first"], z["views"]["first"]["feats"], name)
            total["losses"][cid][name] = loss
            counts[loss["stage"]] += 1
        require(
            counts["hit"] == total["counts"][name]["hit"]
            and counts["hit"] + counts["lower"] == total["counts"][name]["top3"],
            "selection stages",
        )
        total["coverage"][name] = {"stages": {k: counts[k] for k in STAGES}}
    total["without_minus_with"] = {
        k: paired(total["sites_detail"], k) for k in ("hit", "aligned", "reverse")
    }
    total["identical_repeats"] = sum(
        all(c[k]["sha256"] == c[k + "2"]["sha256"] for k in ("good", "bad"))
        for c in cases
    )
    return total


def verify():
    models = rank.verify_train()
    meta = read(DEST / "run.json")
    require(meta["code"]["commit"] and not meta["code"]["dirty"], "trial code")
    require(
        meta["pinned"] == {k: sha(ROOT / k) for k in LOCK},
        "protocol or implementation changed",
    )
    for name in ("manifest", "rows", "evidence"):
        require(meta[name] == sha(DEST / (name + ".json")), name)
    ref = read(rank.DEST / "run.json")
    for k in (
        "ranker",
        "settings",
        "ocr",
        "cnn",
        "legacy",
        "yolo",
        "cutoff",
        "environment",
    ):
        require(meta[k] == ref[k], k)
    require(meta["ranker"] == sha(rank.DEST / "model.json"), "ranker")
    cases = read(DEST / "manifest.json")
    check(cases)
    report = summary(
        cases, read(DEST / "rows.json"), read(DEST / "evidence.json"), models
    )
    require(report == read(DEST / "summary.json"), "totals")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true", required=True)
    p.parse_args()
    report = verify()
    print(report["sites"], report["counts"][PRIMARY], report["coverage"][PRIMARY])
