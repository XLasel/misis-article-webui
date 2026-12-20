"""Recompute the control audit from pinned boxes. Inference is not required."""

import argparse
import json
from collections import Counter

if __package__:
    from .ink_score import ROOT, VIEWS, host, iou, read, require, sha
    from .overlap_score import duplicate, known
else:
    from ink_score import ROOT, VIEWS, host, iou, read, require, sha
    from overlap_score import duplicate, known

OUT = ROOT / "results/guard"
PREVIOUS = ("freshnat", "box-rank", "text-overlap")
MODES = ("pixel", "guard", "priority")


def inside(box, frame):
    x, y, w, h = box
    return (
        all(type(v) is int for v in box)
        and 0 <= x < x + w <= frame["width"]
        and 0 <= y < y + h <= frame["height"]
    )


def validate(cases, archives, extra_ids=frozenset()):
    seen = known()
    seen.update(host(c) for c in read(ROOT / "results/local-pair/dev_manifest.json"))
    for name in ("freshnat", "text-overlap", "glyphs"):
        seen.update(host(c) for c in archives[name])
    require(len({c["id"] for c in cases}) == len(cases), "identifiers")
    for c in cases:
        site = host(c)
        require(not duplicate(site, seen), "domain overlap: " + site)
        seen.add(site)
        a, b = c["ok"], c["good"]
        require(inside(c["ok_box"], a) and inside(c["good_box"], b), "label")
        require(
            a["height"] == b["height"] == 900 and a["scroll_y"] == b["scroll_y"],
            "viewport",
        )
        if c["kind"] == "edge":
            d = c["bad"]
            require(
                a["width"] - b["width"] == b["width"] - d["width"] == 40, "width step"
            )
            require(inside(c["box"], d) and sum(c["box"][::2]) == d["width"], "cut")
            require(
                d["height"] == 900 and d["scroll_y"] == b["scroll_y"], "vertical shift"
            )
            for tag in ("bad", "good"):
                require(
                    all(
                        c[tag][k] == c[tag + "2"][k]
                        for k in ("width", "height", "scroll_y")
                    ),
                    "repeat",
                )
        else:
            require(
                c["kind"] == "flow"
                and (a["width"], b["width"])
                == ((420, 320) if c["id"] in extra_ids else (445, 355)),
                "flow",
            )
            require(
                inside(c["below"], b) and c["below"][1] > c["good_box"][1],
                "second line",
            )


def boxes(events, mode):
    require(mode in (*MODES, "plus"), "mode")
    return [
        e["box"]
        for e in events
        if mode == "pixel"
        or e["reason"] == "alert"
        or (mode == "plus" and e["reason"] in ("dots", "prior_edge"))
        or (mode == "guard" and e["reason"] != "reflow")
    ]


def outcome(c, r, mode):
    views = {label: boxes(items, mode) for label, items in r["views"].items()}
    ctrl = views["control"]
    targets = [c["good_box"]]
    if c["kind"] == "flow":
        targets.append(c["below"])
    out = {
        "control": bool(ctrl),
        "control_boxes": len(ctrl),
        "same_line": any(iou(b, c["good_box"]) >= 0.5 for b in ctrl),
        "either_line": any(iou(b, t) >= 0.5 for b in ctrl for t in targets),
    }
    if "first" in views:
        main, rep = views["first"], views["repeat"]
        hit = bool(main) and iou(main[0], c["box"]) >= 0.5
        out.update(
            hit=hit,
            top3=any(iou(b, c["box"]) >= 0.5 for b in main),
            repeat=bool(rep) and iou(rep[0], c.get("repeat_box", c["box"])) >= 0.5,
            joint=hit and not ctrl,
        )
    return out


def summarize(pairs, modes=MODES):
    report = {"n": len(pairs)}
    for mode in modes:
        mapped = {c["id"]: outcome(c, r, mode) for c, r in pairs}
        report[mode] = {
            k: sum(item[k] for item in mapped.values())
            for k in next(iter(mapped.values()))
        }
        if mode == "pixel":
            base = mapped
        else:
            changes = {}
            for metric in base[next(iter(base))]:
                if metric == "control_boxes":
                    continue
                lost = [k for k in base if base[k][metric] and not mapped[k][metric]]
                gained = [k for k in base if not base[k][metric] and mapped[k][metric]]
                if lost or gained:
                    changes[metric] = {"lost": lost, "gained": gained}
            report[mode]["changes"] = changes
    report["reasons"] = dict(
        Counter(e["reason"] for _, r in pairs for e in r["views"]["control"])
    )
    return report


def calculate():
    run = read(OUT / "run.json")
    require(run["code"]["commit"] and not run["code"]["dirty"], "trial")
    for p, digest in run["files"].items():
        require(sha(ROOT / p) == digest, "changed dependency " + p)
    require(sha(OUT / "rows.json") == run["rows"], "changed results")
    cases = {
        g: read(ROOT / f"results/{g}/manifest.json")
        for g in ("guard", *PREVIOUS, "glyphs")
    }
    validate(cases["guard"], cases)
    rows = read(OUT / "rows.json")
    archive = read(ROOT / "results/ink/rows.json")
    reports = {}
    for name in ("guard", *PREVIOUS):
        pairs = list(zip(cases[name], rows[name], strict=True))
        for index, (c, r) in enumerate(pairs):
            require(r["id"] == c["id"], "case order")
            require(
                set(r["views"]) == ({"control"} if c["kind"] == "flow" else set(VIEWS)),
                "views",
            )
            for label, events in r["views"].items():
                left, right = VIEWS[label]
                require(len(events) <= 3, "answer budget")
                for e in events:
                    require(inside(e["box"], c[right]), "coordinates")
                    require(
                        e["reason"] in ("alert", "prior_edge", "reflow", "dots"),
                        "class",
                    )
                    if e["reason"] != "alert":
                        require(
                            inside(e["reference"], c[left])
                            and sum(e["box"][::2]) == c[right]["width"],
                            "edge",
                        )
                    if e["reason"] == "reflow":
                        require(
                            inside(e["below"], c[right])
                            and e["box"][1] < e["below"][1],
                            "displacement",
                        )
                        require(
                            e["split"] + e["below"][2] == e["reference"][2],
                            "full suffix",
                        )
                        require(
                            min(e["prefix"], e["suffix"]) >= 0.90
                            and max(e["prefix"], e["suffix"]) >= 0.95,
                            "correlation",
                        )
                if name in PREVIOUS:
                    prev = archive[name][index]
                    require(
                        prev["id"] == c["id"]
                        and boxes(events, "pixel") == prev["views"][label]["pixel"],
                        "archived baseline",
                    )
        if name == "guard":
            for kind in ("edge", "flow"):
                reports[kind] = summarize(
                    [(c, r) for c, r in pairs if c["kind"] == kind]
                )
        else:
            reports[name] = summarize(pairs)
    return reports


def check():
    reports = calculate()
    require(reports == read(OUT / "summary.json"), "summary mismatch")
    return reports


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--write", action="store_true")
    args = p.parse_args()
    if args.write:
        stats = calculate()
        with (OUT / "summary.json").open("x", encoding="utf-8") as f:
            json.dump(stats, f, indent=2)
            f.write("\n")
    else:
        stats = check()
    print("group n mode hits top3 repeat control boxes same-line joint")
    for key, group in stats.items():
        for m in MODES:
            print(
                key,
                group["n"],
                m,
                *[
                    group[m].get(t, "-")
                    for t in (
                        "hit",
                        "top3",
                        "repeat",
                        "control",
                        "control_boxes",
                        "same_line",
                        "joint",
                    )
                ],
            )
