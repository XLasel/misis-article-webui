"""Replay the three ranking rules on saved image features, without torch."""

if __package__:
    from .ru_score import iou
else:
    from ru_score import iou

MODES = ("match", "no_yolo", "full")
CUTOFF = 0.80


def score(f, mode):
    k = f["k"]
    s = f["s"]
    edge = f["edge"]
    _, o = f["local"]
    a, b = f["prior"]
    border = f["border"]
    y = f["y"] if mode == "full" else 0
    if mode == "match":
        return 0 if k == "text" else s
    if k == "edge":
        return 0.72 * s + 0.28 * edge
    if k == "inner":
        return 0.4 * s + 0.6 * edge - 0.10 * (edge < 0.91)
    if k in ("cross", "piece", "cover", "merge"):
        return 0.91 * s + 0.09 * o + 0.08 * (o >= 0.97 and o - b > 0.05) + 0.30 * y
    if k == "text":
        return max(
            0.7 * edge + 0.1 * (s > 0.5) + 0.1 * (edge - a) if border else 0,
            0.60 * o + 0.1 * max(0, o - b) + 0.55 * y if o >= 0.85 else 0,
        )
    return 0


def rank(features, mode="full", cut=CUTOFF):
    if mode not in MODES:
        raise ValueError(mode)
    scored = sorted(((score(f, mode), f["box"], f["k"]) for f in features), key=lambda p: -p[0])
    selected = []
    for strength, box, source in scored:
        if strength < cut:
            break
        if any(iou(box, b["box"]) >= 0.45 for b in selected):
            continue
        selected.append(dict(box=box, score=round(strength, 6), rule=source))
        if len(selected) == 3:
            break
    return selected
