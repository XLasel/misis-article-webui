"""Geometry and split checks for the preregistered RGB-only comparison."""

from math import ceil
from urllib.parse import urlsplit

if __package__:
    from .ru_score import ROOT, read, require
    from .visible_score import cluster, previous
else:
    from ru_score import ROOT, read, require
    from visible_score import cluster, previous

PLAN = ROOT / "experiments/price-factors"
OUT = ROOT / "results/price-factors"
CACHE = ROOT / "reports/price-factors"
KINDS = ("grid", "frame", "open")
SIZES = ("small", "large")
ARMS = ["native"] + [f"{k}_{s}" for k in KINDS for s in SIZES]
FILES = [PLAN / f for f in ("README.md", "sites.json", "reserve.json")] + [
    ROOT / "scripts" / f"{s}.py"
    for s in (
        "localize_price",
        "screen_methods",
        "ru_methods",
        "shift_baseline",
        "factors_design",
        "factors_capture",
        "factors_retry",
        "factors_trial",
        "factors_score",
        "screen_compat",
        "ru_score",
        "screen_pairs",
    )
]


def offsets(row, arm):
    if arm == "native":
        return [(d, 0) if row["axis"] == "x" else (0, d) for d in (-4, 4)]
    return [(x * d, y * d) for x, y in [(1, 0), (0, 1)] for d in (-12, -4, 4, 12)]


def geometry(row, arm, dx=0, dy=0):
    x, y, w, h = row["box"]
    block = None
    if arm != "native":
        a, b = (130, 155) if arm.endswith("_small") else (280, 260)
        u, v = ceil(w * a / 100), ceil(h * b / 100)
        x, y = 320 - w // 2, 128 - h // 2
        block = [x - (u - w) // 2 + dx, y - (v - h) // 2 + dy, u, v]
    line_h = ceil(130 * h / 100)
    return {
        "ink": [x + dx, y + dy, w, h],
        "line": [x + dx, y + dy - (line_h - h) / 2, w, line_h],
        "block": block,
    }


def group(url):
    return cluster(urlsplit(url).hostname.lower().encode("idna").decode())


def validate():
    urls = read(PLAN / "sites.json") + read(PLAN / "reserve.json")
    meta = read(OUT / "capture.json")
    require([m["url"] for m in meta] == urls, "source order")
    archive = read(ROOT / "results/suffix/manifest.json")
    seen = {cluster(h) for h in previous()}
    for rows in [*archive.values(), read(ROOT / "results/visible/manifest.json")]:
        seen.update(group(c["url"]) for c in rows)
    sites = [group(url) for url in urls]
    require(
        len(set(sites)) == len(sites) and not seen.intersection(sites), "domain overlap"
    )
    cases = read(OUT / "manifest.json")
    chosen = [i for i, r in enumerate(meta, 1) if r["review"] == "included"]
    require(0 < len(cases) <= 24 and [r["site"] for r in cases] == chosen, "inclusion")
    hashes = set()
    for c in cases:
        m = meta[c["site"] - 1]
        x, y, w, h = c["box"]
        require(
            m["status"] == 200
            and m["frames"][c["frame"]] == c["source"]
            and c["source"] not in hashes,
            "source",
        )
        hashes.add(c["source"])
        require(
            15 <= w <= 140
            and 9 <= h <= 35
            and 4 <= x <= 1276 - w
            and 4 <= y <= 956 - h,
            "box",
        )
        a, b, d = c["cuts"]
        require(
            0 <= a < b < d <= w
            and c["axis"] in ("x", "y")
            and c["native"] in ("grid", "free"),
            "edit",
        )
        require(c["digits"].isdigit() and len(set(c["digits"])) >= 2, "amount")
    return cases
