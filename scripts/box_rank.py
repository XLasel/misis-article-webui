"""Linear selection and abstention on frozen image proposals. Portable Python inference."""

from math import log, fsum

if __package__:
    from .local_pair_rank import score as heuristic
    from .local_pair_score import OUT, ROOT, read, sha, require, iou, host
else:
    from local_pair_rank import score as heuristic
    from local_pair_score import OUT, ROOT, read, sha, require, iou, host
DEST = OUT.with_name("box-rank")
CONF = OUT.with_name("local-confirm")
MODES = ("learned", "light", "retuned")
KINDS = ("edge", "inner", "cross", "merge", "cover", "piece", "text")


def encode(f, group, size, mode):
    """No URL, reference label or direction of the viewport change."""
    require(mode in ("learned", "light"), "feature mode")
    W, H = size
    x, y, w, h = f["box"]
    k = f["k"]
    edge = f["edge"]
    a, b = f["local"]
    u, v = f["prior"]
    right = W - x - w
    right_edge = float(right <= 3)
    near = float(right <= max(14, h))
    geom = k in ("edge", "inner")
    raw = f["s"]
    others = [r for r in group if r["k"] != k and iou(f["box"], r["box"]) >= 0.45]
    corroboration = max((r["s"] for r in others), default=0.0)
    is_line = float(k == "text")
    values = {name: float(name == k) for name in KINDS}
    values.update(
        confidence=raw,
        edge_damage=edge,
        cut=a,
        overlap=b,
        delta_edge=edge - u,
        delta_overlap=b - v,
        strong_overlap=max(0.0, b - 0.90) * 10,
        near=near,
        right=right_edge,
        left=float(x <= 3),
        right_damage=near * edge,
        cut_support=float(geom) * raw,
        overlap_support=float(not geom) * b,
        corroboration=corroboration,
        corroborated=float(bool(others)),
        supported_damage=corroboration * max(edge, b),
        width=min(1.0, log(1 + w / 16) / 4),
        height=min(1.0, log(1 + h / 8) / 2),
        span=w / W,
        aspect=min(1.0, log(1 + w / h) / 3),
        row=(y + h / 2) / H,
        small=float(h < 14 or w < 24),
        near_top=float(y < h),
        near_bottom=float(y + h >= H - h),
        text_match=is_line * raw,
        hard_text=is_line * (1.0 - raw) * max(b, edge),
        narrow=float(w < 3 * h),
    )
    if mode == "learned":
        values["yolo"] = f["y"]
        values["combined"] = f["y"] * max(edge, b)
    return values


def responses(feats, size, params, mode):
    if mode == "retuned":
        return [heuristic(f, "full") for f in feats]
    scores = []
    for f in feats:
        vec = encode(f, feats, size, mode)
        require(vec.keys() == params.keys(), "incomplete coefficients")
        scores.append(round(fsum(params[name] * val for name, val in vec.items()), 8))
    return scores


def keep(feats, values, threshold):
    ranked = sorted(zip(feats, values, strict=True), key=lambda p: -p[1])
    selected = []
    for f, s in ranked:
        if s < threshold:
            break
        if not any(iou(f["box"], v["box"]) >= 0.45 for v in selected):
            selected.append(dict(box=f["box"], rule=f["k"], score=round(s, 6)))
            if len(selected) == 3:
                break
    return selected


def predict(feats, size, model, mode="learned"):
    return keep(
        feats, responses(feats, size, model["params"], mode), model["threshold"]
    )


def data():
    ten = read(DEST / "development.json")
    require(
        ten["run"] == sha(OUT / "dev_run.json")
        and not ten["code"]["dirty"]
        and ten["source"] == sha(ROOT / "scripts/box_rank_dev.py"),
        "control",
    )
    sites = []
    for directory, prefix, opp in [
        (OUT, "dev_", ten["cases"]),
        (OUT, "", read(OUT / "controls.json")["cases"]),
        (CONF, "", None),
    ]:
        cases = read(directory / (prefix + "manifest.json"))
        rows = read(directory / (prefix + "evidence.json"))
        for i, (c, r) in enumerate(zip(cases, rows, strict=True)):
            require(c["id"] == r["id"], "order")
            v = r["views"]
            if opp is not None:
                require(opp[i]["id"] == c["id"], "control order")
                reverse = opp[i].get("raw", opp[i])["feats"]
            else:
                reverse = v["reverse"]["feats"]
            size = lambda k: [c[k]["width"], c[k]["height"]]
            sites.append(
                dict(
                    id=c["id"],
                    site=host(c["url"]),
                    target=c["box"],
                    positive=(v["first"]["feats"], size("bad")),
                    negative=(reverse, size("good")),
                )
            )
    require(len({x["site"] for x in sites}) == len(sites) == 33, "site isolation")
    return sites


if __name__ == "__main__":
    from argparse import ArgumentParser
    from pathlib import Path
    from local_pair import LocalPair
    from reference_input import rgb
    import json

    p = ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("current", type=Path)
    p.add_argument("--mode", choices=MODES, default="learned")
    args = p.parse_args()
    detector = LocalPair("no_yolo" if args.mode == "light" else "full")
    image = rgb(args.current)
    feats = detector.features(
        detector.extract(rgb(args.reference)), detector.extract(image)
    )
    checkpoint = DEST / "model.json"
    require(sha(checkpoint) == read(DEST / "train.json")["model"], "unexpected ranker")
    print(
        json.dumps(
            predict(feats, image.shape[1::-1], read(checkpoint)[args.mode], args.mode),
            indent=2,
        )
    )
