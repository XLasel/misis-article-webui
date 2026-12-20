"""Recompute the image-only comparison from saved boxes with standard Python."""

import argparse
from collections import Counter
from urllib.parse import urlsplit

if __package__:
    from .ru_score import ROOT, iou, read, require, sha
else:
    from ru_score import ROOT, iou, read, require, sha

OUT = ROOT / "results/ink"
METHODS = ("v2", "pixel", "ocr")
SETS = ("box-rank", "text-overlap", "freshnat", "glyphs")
VIEWS = {
    "first": ("good", "bad"),
    "control": ("ok", "good"),
    "repeat": ("good2", "bad2"),
}
CONTROLS = ("clean", "shift")


def pairs(group):
    if group == "glyphs":
        return {"first": ("before", "after")}
    if group == "text-overlap":
        return {**VIEWS, "persistent": ("bad", "bad2")}
    return VIEWS


def host(row):
    return (
        urlsplit(row["url"])
        .hostname.lower()
        .removeprefix("www.")
        .encode("idna")
        .decode("ascii")
    )


def validate(cases):
    seen = set()
    for group in ("ru-pages", "screen-only"):
        seen.update(
            host({"url": v[0]})
            for v in read(ROOT / f"experiments/{group}/sites.json").values()
        )
    for path in [
        "local-pair/dev_manifest",
        "local-pair/manifest",
        "local-confirm/manifest",
        "box-rank/manifest",
        "text-overlap/manifest",
    ]:
        seen.update(host(c) for c in read(ROOT / f"results/{path}.json"))
    for name in ("freshnat", "glyphs"):
        sites = {host(row) for row in cases[name]}
        require(
            sites
            and all(
                not (a == b or a.endswith("." + b) or b.endswith("." + a))
                for a in sites
                for b in seen
            ),
            "domains overlap",
        )
        seen.update(sites)
        if name == "freshnat":
            require(len(sites) == len(cases[name]), "Repeated site")
        else:
            for site in sites:
                block = {c["kind"]: c for c in cases[name] if host(c) == site}
                for k in ("clean", "partial", "shift"):
                    require(
                        block[k]["before"] == block["whole"]["before"],
                        "different reference",
                    )
                require(
                    all(
                        block["shift"]["after"][k] == block["whole"]["after"][k]
                        for k in ("width", "height")
                    ),
                    "unmatched shift control",
                )
            variants = Counter((host(r), r["kind"]) for r in cases[name])
            for site in sites:
                for kind in (*CONTROLS, "whole", "partial"):
                    require(variants[site, kind] == 1, "incomplete controlled block")
                require(variants[site, "word"] <= 1, "repeated word")
            require(
                all(k in (*CONTROLS, "whole", "partial", "word") for _, k in variants),
                "unknown case",
            )


def verify_rows(group, cases, rows):
    require(len({c["id"] for c in cases}) == len(cases) > 0, "IDs")
    for c, r in zip(cases, rows, strict=True):
        require(r["id"] == c["id"] and set(r["views"]) == set(pairs(group)), "identity")
        for key, (a, b) in pairs(group).items():
            require(set(r["views"][key]) == set(METHODS), "missing predictions")
            W, H = c[b]["width"], c[b]["height"]
            for boxes in r["views"][key].values():
                require(len(boxes) <= 3, "answer budget")
                for x, y, w, h in boxes:
                    require(
                        x >= 0
                        and y >= 0
                        and w > 0
                        and h > 0
                        and x + w <= W
                        and y + h <= H,
                        "coordinates",
                    )
    if group in ("box-rank", "text-overlap"):
        old = read(ROOT / f"results/{group}/rows.json")
        for row, ref in zip(rows, old, strict=True):
            require(
                row["id"] == ref["id"]
                and all(
                    row["views"][k]["v2"]
                    == ref["views"]["reverse" if k == "control" else k]["ordered_light"]
                    for k in VIEWS
                ),
                "baseline differs from archive",
            )


def measures(c, r, method):
    v = r["views"]

    def hit(key, box):
        return bool(v[key][method]) and iou(v[key][method][0], box) >= 0.5

    main = hit("first", c["box"])
    counts = {
        "signal": bool(v["first"][method]),
        "hit": main,
        "top3": any(iou(b, c["box"]) >= 0.5 for b in v["first"][method]),
    }
    if "control" in v:
        alert = bool(v["control"][method])
        counts.update(
            control=alert,
            joint=main and not alert,
            same_line=hit("control", c["good_box"]),
            repeat=hit("repeat", c["repeat_box"]),
        )
    if "persistent" in v:
        counts.update(
            persistent_signal=bool(v["persistent"][method]),
            persistent_hit=hit("persistent", c["repeat_box"]),
        )
    return counts


def summarize(items):
    counts = {m: [measures(c, r, m) for c, r in items] for m in METHODS}
    out = {"n": len(items)}
    if not items:
        return out
    for m, rows in counts.items():
        out[m] = {k: sum(r[k] for r in rows) for k in rows[0]}
        if m != "v2":
            out[m]["changed"] = {
                k: {
                    "gained": sum(
                        r[k] and not b[k] for r, b in zip(rows, counts["v2"])
                    ),
                    "lost": sum(b[k] and not r[k] for r, b in zip(rows, counts["v2"])),
                }
                for k in rows[0]
            }
    return out


def calculate(cases, rows, access):
    validate(cases)
    report = {}
    for group in SETS:
        verify_rows(group, cases[group], rows[group])
        items = list(zip(cases[group], rows[group], strict=True))
        if group == "glyphs":
            for kind in (*CONTROLS, "whole", "partial", "word"):
                subset = [(c, r) for c, r in items if c["kind"] == kind]
                stats = summarize(subset)
                if subset:
                    stats["reading"] = {
                        k: sum(r["reading"][k] for c, r in subset)
                        for k in subset[0][1]["reading"]
                    }
                    if kind in CONTROLS:
                        for m in METHODS:
                            stats[m] = {"signal": stats[m]["signal"]}
                if kind == "whole":
                    controls = {host(c): r for c, r in items if c["kind"] == "shift"}
                    for m in METHODS:
                        stats[m]["joint"] = sum(
                            measures(c, r, m)["hit"]
                            and not controls[host(c)]["views"]["first"][m]
                            for c, r in subset
                        )
                report[kind] = stats
            continue
        report[group] = summarize(items)
        if group == "freshnat":
            require(set(access) == {c["id"] for c, r in items}, "access coverage")
            for key in ("accessible", "whole"):
                require(
                    all(
                        access[c["id"]][key] is None
                        or isinstance(access[c["id"]][key], bool)
                        for c, r in items
                    ),
                    "subgroup labels",
                )
                for value in (True, False, None):
                    report[f"{key}_{value}"] = summarize(
                        [(c, r) for c, r in items if access[c["id"]][key] is value]
                    )
    return report


def check():
    run = read(OUT / "run.json")
    require(run["code"]["commit"] and not run["code"]["dirty"], "trial code")
    for k, v in run["files"].items():
        require(sha(ROOT / k) == v, "hash mismatch " + k)
    require(sha(OUT / "rows.json") == run["rows"], "predictions changed")
    cases = {g: read(ROOT / f"results/{g}/manifest.json") for g in SETS}
    summary = calculate(
        cases, read(OUT / "rows.json"), read(ROOT / "results/freshnat/access.json")
    )
    require(summary == read(OUT / "summary.json"), "summary mismatch")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", required=True, action="store_true")
    p.parse_args()
    for label, group in check().items():
        print(
            label,
            group["n"],
            *[group[m].get("hit", group[m]["signal"]) for m in METHODS if group["n"]],
        )
