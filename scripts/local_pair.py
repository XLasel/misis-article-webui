"""Locate damaged text in a new screenshot relative to a readable reference.
Only the two unscaled arrays are consumed. Coordinates are in the second image.
"""

import cv2 as cv
import numpy as np
from math import sqrt
from ru_score import iou, require, sha, read, ROOT
from local_pair_rank import rank
from pathlib import Path
from importlib.metadata import distribution
import onnxruntime as rt


def fit(rect, w, h):
    x, y, a, b = map(round, rect)
    x1, y1, x2, y2 = max(x, 0), max(y, 0), min(x + a, w), min(y + b, h)
    if x1 >= x2 or y1 >= y2:
        return
    return [x1, y1, x2 - x1, y2 - y1]


def signal(frame):
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY).astype(np.float32)
    return np.tanh((gray - cv.GaussianBlur(gray, (9, 9), 1.6)) * 0.033)


def getlines(im, prob):
    """Expand shrunken text pixels, split unusually large gaps between columns."""
    H, W = im.shape
    _, _, stats, _ = cv.connectedComponentsWithStats((prob > 0.32).astype("uint8"), 8)
    regions = []
    for u, v, r, b, _ in stats[1:].tolist():
        if r < 12 or b < 4 or r < 1.6 * b or b > 65:
            continue
        x, y, w, h = fit([u - 0.56 * b, v - 0.65 * b, r + 1.12 * b, b * 2.3], W, H)
        part = im[v : v + b, x : x + w]
        thresh = max(0.13, np.abs(part).max() * 0.17)
        hot = np.max(np.abs(part), axis=0) > thresh
        indexes = np.where(hot)[0]
        if len(indexes) < 6:
            continue
        chunks = np.split(indexes, np.where(np.diff(indexes) > max(6, b * 0.93))[0] + 1)
        for seg in chunks:
            if len(seg) < 5 or len(seg) < 0.7 * b:
                continue
            l, r = x + int(seg[0]), x + int(seg[-1]) + 1
            if r - l < 10:
                continue
            regions.append([l, y, r - l, h])
    return regions


def ncc(a, b):
    return float((a * b).sum() / max(1, sqrt(float((a * a).sum()) * float((b * b).sum()))))


def locate(a, canvas, rect, gap, pad):
    """Translation hypotheses from both ends of a line and from the entire line."""
    H, W = [s - 2 * pad for s in canvas.shape]
    x, y, w, h = rect
    xmargin = min(350, gap + 125)
    ymargin = min(330, 106 + gap * 2)
    if w < 22:
        ymargin = min(ymargin, 140)
    if w < 7 or h < 7:
        return
    left, right = max(-pad, x - xmargin), min(W + pad, x + w + xmargin)
    top, bottom = max(0, y - ymargin), min(H, y + h + ymargin)
    template = a[y : y + h, x : x + w]
    roi = canvas[top + pad : bottom + pad, left + pad : right + pad]
    spans = [(0, w)]
    if w >= 32:
        step = min(w // 2, max(36, 2 * h))
        spans += [(0, step), (w - step, w)]
    matches = {}
    for i, j in spans:
        area = template[:, i:j]
        if roi.shape[1] < j - i or roi.shape[0] < h or np.abs(area).max() < 0.12:
            continue
        resp = cv.matchTemplate(roi, area, cv.TM_CCORR_NORMED)
        _, score, _, (u, v) = cv.minMaxLoc(resp)
        if score < 0.36:
            continue
        if abs(left + u - i - x) + abs(top + v - y) > 22:
            # Favour a local copy when the best correlation also occurs farther away.
            scoremap = (
                resp
                - 0.00092 * np.abs(np.arange(resp.shape[0]) + top - y).astype("float32")[:, None]
            )
            scoremap -= (
                0.00072 * np.abs(np.arange(resp.shape[1]) + left - i - x).astype("float32")[None, :]
            )
            _, _, _, (u, v) = cv.minMaxLoc(scoremap)
        p, q = left + u - i, top + v
        if p < -pad or p + w > W + pad or (p, q) in matches:
            continue
        patch = canvas[q + pad : q + h + pad, p + pad : p + w + pad]
        sim = ncc(template, patch)
        matches[p, q] = (sim, patch)
    if not matches:
        return
    (p, q), (sim, patch) = max(matches.items(), key=lambda m: m[1][0])
    if sim < 0.37:
        return
    return [p, q, w, h], sim, template, patch


def check(frames, masks, trace):
    a, b = map(signal, frames)
    H, W = b.shape
    gap = abs(a.shape[1] - W)
    pad = min(550, max(160, gap + 100))
    canvas = cv.copyMakeBorder(b, pad, pad, pad, pad, cv.BORDER_CONSTANT, value=0)
    src = getlines(a, masks[0])
    dst = getlines(b, masks[1])
    votes = []
    align = []

    def add(score, name, box):
        out = fit(box, W, H)
        if out and min(out[2:]) >= 7:
            votes.append((float(score), name, out))

    search = []
    for srcbox in src:
        m = locate(a, canvas, srcbox, gap, pad)
        if m is None:
            continue
        (x, y, w, h), sim, t, f = m
        search.append((srcbox, [x, y, w, h], sim, t, f))
    for srcbox, box, sim, t, f in search:
        x, y, w, h = box
        nearby = []
        for origin, target, score, _, _ in search:
            if origin == srcbox or score < 0.68:
                continue
            u, v, l, m = origin
            dist = abs(srcbox[1] - v) + abs((srcbox[0] + w / 2) - (u + l / 2)) * 0.3
            if dist < 180:
                nearby.append((dist, target[0] - u, target[1] - v))
        # Test translations supported by surrounding lines too.
        best = sim
        for distance, dx, dy in sorted(nearby)[:6]:
            p, q = srcbox[0] + dx, srcbox[1] + dy
            if (p, q) == (x, y) or p < -pad or p + w > W + pad or q < 0 or q + h > H:
                continue
            new = canvas[q + pad : q + h + pad, p + pad : p + w + pad]
            alt = ncc(t, new)
            if alt >= 0.56 and alt + 0.065 > best:
                best = alt + 0.065
                sim, x, y, f = alt, p, q, new
        align.append((srcbox, [x, y, w, h], sim))
        trace.append((srcbox, [x, y, w, h], round(sim, 3)))
        u = max(0, -x)
        v = min(w, W - x)
        if v - u < 8:
            continue
        if u > 0 or v < w:
            # Surviving fragment and continuation in the reference image.
            edge = t[:, v:] if v < w else t[:, :u]
            if edge.size and edge.shape[1] >= 2 and np.abs(edge).max() > 0.22:
                visible = ncc(t[:, u:v], f[:, u:v])
                if visible > 0.64 and v - u >= 0.22 * w:
                    edgeink = max(
                        np.abs(f[:, v - 1]).max() if v < w else 0, np.abs(f[:, u]).max() if u else 0
                    )
                    target = [x, y, w, h]
                    val = 0.80 * visible + 0.12 * min(1, edge.shape[1] / 6) + 0.08 * edgeink
                    add(val, "edge", target)
            continue
        if sim > 0.998 or w < 26:
            continue
        for z in dst:
            l, r, g, j = z
            if (
                j > 1.41 * h
                and 0.76 * w <= g <= 1.72 * w
                and iou([x, y, w, h], z) > 0.33
                and 0.38 <= sim <= 0.81
            ):
                add(0.78 + 0.14 * min(1, j / h - 1), "merge", z)
                break
        if sim < 0.83 and w > 40:
            horiz = np.array_split(np.arange(h), 3)
            vals = [ncc(t[part], f[part]) for part in horiz]
            if max(vals) > 0.74 and min(vals) < 0.20:
                add(0.68 + 0.14 * max(vals), "cover", [x, y, w, h])
            vert = np.array_split(np.arange(w), 5)
            vals = [ncc(t[:, part], f[:, part]) for part in vert]
            if max(vals) > 0.80 and min(vals) < 0.22:
                add(0.59 + 0.15 * max(vals), "piece", [x, y, w, h])
        # Visible prefix adjoining an interrupted word inside the viewport.
        xs = np.abs(t).max(axis=0)
        z = np.abs(f).max(axis=0)
        for direction in (1, -1):
            base, obs = t[:, ::direction], f[:, ::direction]
            ink = np.where(z[::direction] > 0.20)[0]
            if len(ink) < 4:
                continue
            cut = int(ink[-1]) + 1
            if cut < 0.27 * w or cut > w - 3:
                continue
            visible = ncc(base[:, :cut], obs[:, :cut])
            if visible < 0.73 or xs[::direction][cut:].max() < 0.25:
                continue
            # A natural word break is weak evidence of clipping.
            near = xs[::direction][max(0, cut - 1) : min(w, cut + 2)]
            cutink = float(near.min())
            val = (
                0.52 * visible
                + 0.18 * min(1, cutink / 0.6)
                + 0.07 * min(1, (w - cut) / 7)
                + 0.095 * (visible > 0.975)
            )
            add(val, "inner", [x if direction == 1 else x + w - cut, y, cut, h])
    # Intersections of separately tracked lines.
    for i, (orig, box, s) in enumerate(align):
        x, y, w, h = box
        for other, second, r in align[:i]:
            u, v, a, d = second
            dx, dy = min(x + w, u + a) - max(x, u), min(y + h, v + d) - max(y, v)
            if (
                dx < 3
                or dy < min(h, d) * 0.38
                or iou(orig, other) > 0.02
                or iou(box, second) > 0.89
            ):
                continue
            if abs(orig[0] - x - other[0] + u) + abs(orig[1] - y - other[1] + v) < 4:
                continue
            if abs(w - a) < 4 and abs(x - u) < 4 and abs(y - v) < 3:
                continue
            if min(s, r) > 0.974 or min(s, r) < 0.48:
                continue
            if dx > 0.75 * min(a, w) and dy > 0.76 * min(h, d) and min(s, r) > 0.8:
                continue
            l, t = min(x, u), min(y, v)
            add(
                0.34 + 0.23 * min(s, r) + 0.13 * min(1, dx / 8) + 0.08 * min(1, dy / min(h, d)),
                "cross",
                [l, t, max(x + w, u + a) - l, max(y + h, v + d) - t],
            )
    # For repeated manifestations in the same column, keep the first line.
    for i, (score, k, o) in enumerate(votes):
        if k not in ("edge", "inner"):
            continue
        x, y, w, h = o
        group = [
            b
            for a, j, b in votes
            if j == k
            and abs(b[0] - x) < max(12, w * 0.15)
            and abs(b[2] - w) < max(12, w * 0.15)
            and 4 < abs(b[1] - y) < 8 * h
            and a > 0.57
        ]
        if group:
            votes[i] = (score + (0.12 if y < min(b[1] for b in group) else 0), k, o)
    return sorted(votes, reverse=True)


DB_SHA = "d2a7720d45a54257208b1e13e36a8479894cb74155a5efe29462512d42f49da9"


def net():
    p = Path(
        distribution("rapidocr-onnxruntime").locate_file(
            "rapidocr_onnxruntime/models/ch_PP-OCRv4_det_infer.onnx"
        )
    )
    require(sha(p) == DB_SHA, "Unknown text detection model")
    opt = rt.SessionOptions()
    opt.intra_op_num_threads = 3
    opt.inter_op_num_threads = 1
    return rt.InferenceSession(str(p), sess_options=opt, providers=["CPUExecutionProvider"])


def getmap(net, img):
    h, w = img.shape[:2]
    tgt = img
    u, v = tgt.shape[:2]
    a = cv.copyMakeBorder(
        tgt, 32, 32 + (-u) % 32, 32, 32 + (-v) % 32, cv.BORDER_CONSTANT, value=(255, 255, 255)
    )
    tensor = (
        ((a / 255.0 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225])
        .transpose(2, 0, 1)[None]
        .astype("float32")
    )
    out = net.run(None, {"x": tensor})[0][0, 0, 32 : 32 + u, 32 : 32 + v]
    return cv.resize(out, (w, h))


def peak(heat, o, sub=False):
    x, y, w, h = o
    a = heat[:, y : y + h, x : x + w]
    if sub:
        wide = max(4, round(h * 0.56))
        a = np.concatenate([a[:, :, :wide], a[:, :, -wide:]], axis=2)
    return [float(v) for v in a.max((1, 2))]


def votes(g, d, a, b, z, yy):
    out = []
    H, W = b.shape[1:]

    def vote(o, typ, conf, ref=None):
        x, y, w, h = o
        if w < 8 or h < 7:
            return
        overlaps = [(iou(o, t), t) for t in g]
        src = ref or max((item for item in overlaps if item[0] > 0), default=(0, None))[1]
        prev = peak(a, src) if src else (0.0, 0.0)
        local = peak(b, o)
        edges = peak(b, o, True)
        yscore = max(
            (min(0.9, p * 5) * iou(t, o) ** 0.5 for c, p, *t in yy if c in [0, 1, 7] and p >= 0.03),
            default=0.0,
        )
        border = min(x, W - x - w) <= 3
        out.append(
            dict(
                box=o,
                k=typ,
                s=round(float(conf), 5),
                edge=edges[0],
                local=local,
                prior=prev,
                y=yscore,
                border=border,
            )
        )

    for score, k, box in z["results"]:
        vote(box, k, score)
    for box in d:
        l, t, w, h = box
        if h < 11 or w < 17:
            continue
        obs = peak(b, box)
        near = [
            (iou(region, box), u, quality)
            for u, region, quality in z["trace"]
            if iou(region, box) > 0.21
        ]
        if near:
            ov, ref, similarity = max(near)
            if similarity > 0.96:
                continue
        else:
            ref = None
            similarity = 0.0
        vote(box, "text", similarity, ref)
    return out


class LocalPair:
    """Compare two RGB images. Never pass any target annotations or DOM."""

    def __init__(self, mode="full"):
        import torch
        import line_net
        from run_reference import YOLO

        cv.setNumThreads(1)
        torch.set_num_threads(3)
        self.mode = mode
        self.text = net()
        self.cnn = None if mode == "match" else line_net.load_model()
        self.detector = None
        if mode == "full":
            sel = read(ROOT / "results/final/selection.json")["selected"]
            path = ROOT / sel["weights"]
            require(sha(path) == sel["weights_sha256"], "Wrong YOLO26s checkpoint")
            self.detector = YOLO(str(path))

    def extract(self, rgb):
        import line_net
        from natural_trial import one

        require(
            rgb.dtype == np.uint8
            and rgb.ndim == 3
            and rgb.shape[2] == 3
            and min(rgb.shape[:2]) >= 32,
            "Need RGB uint8",
        )
        frame = cv.cvtColor(rgb, cv.COLOR_RGB2BGR)
        mask = getmap(self.text, frame)
        heat = (
            line_net.maps(self.cnn, rgb)
            if self.cnn is not None
            else np.zeros((2, *mask.shape), "float32")
        )
        yolo = one(self.detector, rgb) if self.detector else []
        return frame, mask, heat, yolo

    @staticmethod
    def features(first, second):
        a, p, u, _ = first
        b, q, v, yy = second
        if np.array_equal(a, b):
            return []
        trace = []
        matches = check((a, b), (p, q), trace)
        return votes(
            getlines(signal(a), p),
            getlines(signal(b), q),
            u,
            v,
            {"trace": trace, "results": matches},
            yy,
        )

    def predict(self, ref, frame):
        return rank(self.features(self.extract(ref), self.extract(frame)), self.mode)


if __name__ == "__main__":
    import argparse, json
    from reference_input import rgb
    from local_pair_rank import MODES

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("current", type=Path)
    parser.add_argument("--mode", choices=MODES, default="full")
    args = parser.parse_args()
    output = LocalPair(args.mode).predict(rgb(args.reference), rgb(args.current))
    print(json.dumps(output, indent=2))
