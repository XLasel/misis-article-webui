"""Replay paired site-level contrasts from saved predictions. Standard library only."""

import json
from collections import Counter
from fractions import Fraction
from statistics import mean

if __package__:
    from .factors_design import (
        ARMS,
        FILES,
        KINDS,
        OUT,
        PLAN,
        ROOT,
        geometry,
        offsets,
        read,
        require,
        validate,
    )
    from .ru_score import iou, sha
    from .screen_compat import certificate
    from .screen_pairs import interval
else:
    from factors_design import (
        ARMS,
        FILES,
        KINDS,
        OUT,
        PLAN,
        ROOT,
        geometry,
        offsets,
        read,
        require,
        validate,
    )
    from ru_score import iou, sha
    from screen_compat import certificate
    from screen_pairs import interval


def estimate(values, unit):
    n = len(values)
    scale = 100 / unit
    out = {
        "n": n,
        "pp": round(mean(values) * scale, 6),
        "positive": sum(v > 0 for v in values),
        "zero": values.count(0),
        "negative": sum(v < 0 for v in values),
    }
    if n > 1:
        loo = [(sum(values) - x) * scale / (n - 1) for x in values]
        out.update(
            interval=interval(values, unit), loo=[round(f(loo), 6) for f in (min, max)]
        )
    return out


def evaluate(case, arm, data, threshold):
    moves = offsets(case, arm)
    require(
        len(data["shifts"]) == len(moves) and len(data["control"]) == 2, "missing pairs"
    )
    summary = Counter(n=len(moves), same=0, exact=0, control=0)
    refs = ("line",) if arm == "native" else ("line", "block")
    if arm != "native":
        shape = geometry(case, arm)
        status = certificate([shape[t] for t in refs], Fraction(threshold, 100))[
            "result"
        ]
        summary[status] = 1
    quiet = data["control"] == [None, None]
    require(quiet or all(data["control"]), "control disagreement")
    summary["control"] = int(not quiet)
    for (dx, dy), (left, right) in zip(moves, data["shifts"], strict=True):
        target = geometry(case, arm, dx, dy)
        require(bool(left) == bool(right), "motion disagreement")
        if left:
            require(
                (left["dx"], left["dy"]) == (right["dx"], right["dy"]),
                "vector mismatch",
            )
            summary["exact"] += int((left["dx"], left["dy"]) == (dx, dy))
            summary[right["rule"]] += 1
        else:
            summary["abstain"] += 1
        summary["same"] += int(not left or left["xywh"] == right["xywh"])
        for key, p in [("K", left), ("A", right)]:
            for t in refs:
                hit = bool(p) and iou(p["xywh"], target[t]) >= threshold / 100
                summary[key + "_" + t] += int(hit and quiet)
                summary[key + "_" + t + "_raw"] += int(hit)
    for t in refs:
        summary[t + "_gap"] = summary["K_" + t] - summary["A_" + t]
    if "block" in refs:
        a, b = summary["line_gap"], summary["block_gap"]
        summary["D"] = a - b
        summary["flip"] = int(a * b < 0)
        summary["both_tied"] = int(a == b == 0)
        summary["any_tie"] = int(a * b == 0)
    return dict(summary)


def paired(groups):
    by_arm = {}
    for arm in ARMS:
        rows = [g[arm] for g in groups]
        keys = sorted(set().union(*rows))
        totals = {k: sum(r.get(k, 0) for r in rows) for k in keys}
        by_arm[arm] = {
            "totals": totals,
            "estimates": {
                k: estimate([r[k] for r in rows], rows[0]["n"])
                for k in ("line_gap", "block_gap", "D")
                if k in totals
            },
        }
    values = []
    for g in groups:
        d = {a: v["D"] for a, v in g.items() if a != "native"}
        fields = {k: d[k + "_large"] - d[k + "_small"] for k in KINDS}
        v = {"fields": sum(fields.values())}
        for k in KINDS:
            v["fields_" + k] = fields[k]
        for x, y in [("grid", "frame"), ("frame", "open"), ("grid", "open")]:
            for size in ("small", "large"):
                v[f"{x}_{y}_{size}"] = d[x + "_" + size] - d[y + "_" + size]
            v[f"{x}_{y}_interaction"] = fields[x] - fields[y]
        values.append(v)
    contrasts = {
        k: estimate([v[k] for v in values], 24 if k == "fields" else 8)
        for k in values[0]
    }
    return {"arms": by_arm, "contrasts": contrasts}


def compute():
    cases = validate()
    run = read(OUT / "run.json")
    paths = FILES + [OUT / "manifest.json", OUT / "capture.json", OUT / "rows.json"]
    require(
        run["sha256"] == {p.relative_to(ROOT).as_posix(): sha(p) for p in paths},
        "provenance",
    )
    rows = read(OUT / "rows.json")
    require(list(rows) == [str(c["site"]) for c in cases], "site order")
    result = {}
    first = len(read(PLAN / "sites.json"))
    for t in (50, 75):
        sites = {}
        for case in cases:
            i = str(case["site"])
            record = rows[i]
            require(
                list(record) == ARMS and record["open_small"] == record["open_large"],
                "conditions",
            )
            require(
                len({v["pixels"] for v in record.values()}) == 6, "unexpected duplicate"
            )
            sites[i] = {arm: evaluate(case, arm, record[arm], t) for arm in ARMS}
        tables = paired(list(sites.values()))
        subsets = {}
        for label, fn in [
            ("first", lambda r: r["site"] <= first),
            ("reserve", lambda r: r["site"] > first),
            ("no_leading_zero", lambda r: r["digits"][1] != "0"),
            ("native_grid", lambda r: r["native"] == "grid"),
            ("native_free", lambda r: r["native"] == "free"),
        ]:
            group = [sites[str(c["site"])] for c in cases if fn(c)]
            if group:
                sub = paired(group)
                subsets[label] = {
                    "fields": sub["contrasts"]["fields"],
                    "native": sub["arms"]["native"]["totals"],
                }
        tables.update(subsets=subsets, sites=sites)
        result[str(t)] = tables
    return result


if __name__ == "__main__":
    import sys

    result = compute()
    path = OUT / "summary.json"
    if "--check" in sys.argv:
        require(result == read(path), "report")
    else:
        path.write_text(json.dumps(result, indent=2) + "\n")
    for threshold, stats in result.items():
        print(threshold, stats["contrasts"]["fields"])
