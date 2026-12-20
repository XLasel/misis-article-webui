"""Prioritize an earlier well-matched clipped line and gate detector support."""

if __package__:
    from .local_pair_rank import score, CUTOFF, iou
else:
    from local_pair_rank import score, CUTOFF, iou


def order(feats, mode="full"):
    if mode not in ("full", "no_yolo"):
        raise ValueError(mode)
    proposals = []
    for f in feats:
        # A YOLO vote cannot override a decrease in the local overlap response.
        current = "no_yolo" if f["local"][1] < f["prior"][1] else mode
        s = score(f, current)
        if s < CUTOFF:
            continue
        # Same admissible edge rule. Among strong geometric matches use reading
        # order before minor differences in heatmap magnitude.
        early = f["k"] == "edge" and f["s"] >= 0.95
        key = (not early, f["box"][1] if early else 0, -s)
        proposals.append((key, dict(box=f["box"], rule=f["k"], score=round(s, 6))))
    kept = []
    for _, obj in sorted(proposals, key=lambda x: x[0]):
        if not any(iou(k["box"], obj["box"]) >= 0.45 for k in kept):
            kept.append(obj)
        if len(kept) == 3:
            break
    return kept


if __name__ == "__main__":
    from pathlib import Path
    from local_pair import LocalPair
    from reference_input import rgb
    import argparse, json

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("current", type=Path)
    p.add_argument("--mode", choices=("full", "no_yolo"), default="full")
    args = p.parse_args()
    detector = LocalPair(args.mode)
    feats = detector.features(
        detector.extract(rgb(args.reference)), detector.extract(rgb(args.current))
    )
    print(json.dumps(order(feats, args.mode), indent=2))
