"""Plot the two validation pairs and the paired ranking experiment for the article.

No model inference. The manuscript embeds only the rendered plates. The
page-level annotation files and the original JPEGs stay in the local dataset.
"""
from __future__ import annotations

import base64
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper/figures"
INK, MUTED, ACCENT, RULE, PAPER = "#242321", "#5e5a56", "#792f3d", "#d2cfcb", "#ffffff"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checked(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected digest for {path.name}")
    return data


# MISIS uses an 8 pt caption on A4 with 15.7 mm margins. All three
# figures have a 1008-unit viewBox and are printed at 0.95 of the text width.
LABEL_SIZE = round(8 * 1008 / (0.95 * (210 - 2 * 15.7) * 72.27 / 25.4), 3)


def label(x, y, text, anchor="start", colour=INK):
    return (f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="Times New Roman" '
            f'font-size="{LABEL_SIZE}" font-weight="normal" fill="{colour}">{text}</text>')


def svg(w, h, parts):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
            f'width="{w}" height="{h}" viewBox="0 0 {w} {h}">\n'
            f'<rect width="100%" height="100%" fill="{PAPER}"/>\n' + "\n".join(parts) + "\n</svg>\n")


def boundary(x, y, w, h, *, prediction=False):
    """Keep the original coordinates and separate coincident strokes in print."""
    box = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="none"'
    if not prediction:
        return (f'{box} stroke="{PAPER}" stroke-width="5"/>\n'
                f'{box} stroke="{INK}" stroke-width="2.25"/>')
    # Each dark dash has a white margin on all four sides. The reference
    # remains visible through the gaps even when the outlines almost coincide.
    return (f'{box} stroke="{PAPER}" stroke-width="8" stroke-dasharray="12 10" stroke-dashoffset="2"/>\n'
            f'{box} stroke="{ACCENT}" stroke-width="4.5" stroke-dasharray="8 14"/>')


def examples():
    root = ROOT / "data/processed/webui-v2.2"
    source = ROOT / "reports/val-geometry"
    receipt = read(ROOT / "results/val-geometry/receipt.json")
    model = read(ROOT / "results/final/selection.json")["selected"]
    run = json.loads(checked(source / "run.json", receipt["run_sha256"]))
    prediction = json.loads(checked(source / (model["run"] + ".json"),
                                    receipt["prediction_files"][model["run"]]["sha256"]))
    if (run["split"] != "val" or prediction["run_sha256"] != receipt["run_sha256"]
            or prediction["weights_sha256"] != model["weights_sha256"] or run["page_threshold"] != .03):
        raise ValueError("Check selection and validation run")
    manifest = ROOT / "data/manifests/webui-v2.2.files.csv"
    checked(manifest, run["manifest_sha256"])
    with manifest.open(encoding="utf-8") as file:
        hashes = {r["path"]: r["sha256"] for r in csv.DictReader(file)}
    ann = json.loads(checked(root / "annotations/instances_val.json", run["annotations_sha256"]))
    images = {r["file_name"]: r for r in ann["images"]}
    layers = [label(402, 25, "Исходный фрагмент", "middle"),
              label(808, 25, "После изменения", "middle")]
    for i, (pair, kind, title, scale) in enumerate((
        ("p0098", 4, ("Изображение", "не загрузилось"), .65),
        ("p0045", 7, ("Искажены", "пропорции"), 1.24),
    )):
        name = pair + "_a.jpg"
        target = images[name]
        obj, = [a for a in ann["annotations"] if a["image_id"] == target["id"]]
        if obj["category_id"] != kind:
            raise ValueError(pair)
        x, y, w, h = obj["bbox"]
        top = 40 + i * 233
        cx, cy = x + w / 2, y + h / 2 - (11 if i else 0)
        for j, state in enumerate(("n", "a")):
            file = f"images/val/{pair}_{state}.jpg"
            img = base64.b64encode(checked(root / file, hashes[file])).decode("ascii")
            left = 207 + 406 * j
            ox, oy = left + 195 - cx * scale, top + 110 - cy * scale
            layers.extend([
                f'<clipPath id="crop{i}{j}"><rect x="{left}" y="{top}" width="390" height="220"/></clipPath>',
                f'<g clip-path="url(#crop{i}{j})"><image xlink:href="data:image/jpeg;base64,{img}" '
                f'x="{ox}" y="{oy}" width="{target["width"]*scale}" height="{target["height"]*scale}"/></g>',
                f'<rect x="{left}" y="{top}" width="390" height="220" stroke="{RULE}" fill="none"/>'
            ])
        layers.extend([label(7, top + 69, title[0]),
                       label(7, top + 95, title[1]),
                       f'<path d="M7 {top+113}h168" stroke="{RULE}" stroke-width="1.5"/>'])
        tx, ty = ox + scale*x, oy + scale*y
        layers.append(boundary(tx, ty, scale*w, scale*h))
        candidates = [p for p in prediction["predictions"][name] if p[0] == kind]
        if i == 0:
            (_, score, x1, y1, x2, y2), = candidates
            inter = max(0, min(x+w, x2)-max(x, x1)) * max(0, min(y+h, y2)-max(y, y1))
            iou = inter / (w*h + (x2-x1)*(y2-y1) - inter)
            if score < .03 or round(iou, 3) != .986:
                raise ValueError("Check prediction")
            layers.extend([boundary(ox+scale*x1, oy+scale*y1, (x2-x1)*scale, (y2-y1)*scale,
                                    prediction=True),
                           label(7, top + 145, "Попадание"),
                           label(7, top + 173, f"Перекрытие {100*iou:.1f} %".replace(".", ","),
                                 colour=MUTED)])
        else:
            if candidates:
                raise ValueError("Expected no distortion detection")
            layers.append(label(7, top + 145, "Пропуск"))
    return svg(1008, 498, layers)


def ranking():
    values = read(ROOT / "results/val-ranked/eval_ranked.json")["by_model"]

    def circle(x, y):
        return f'<circle cx="{x}" cy="{y}" r="7" stroke="{INK}" stroke-width="3" fill="{PAPER}"/>'

    def square(x, y):
        return f'<rect x="{x-8}" y="{y-8}" width="16" height="16" fill="{ACCENT}"/>'

    parts = []
    for k, (ref, title) in enumerate((("remainder", "Видимая часть элемента"), ("whole", "Расширенная рамка"))):
        a = 125 + 495*k
        parts.append(label(a+175, 27, title, "middle"))
        for tick in range(38, 49, 2):
            x = a + (tick - 38)*35
            parts.extend([f'<path d="M{x} 47v151" stroke="{RULE}" stroke-width="1.5"/>',
                          label(x, 224, f"0,{tick}", "middle", colour=MUTED)])
        for seed in range(3):
            y = 71 + 54*seed
            parts.append(label(a-22, y+6, f"Запуск {seed}", "end"))
            u, v = [a+(values[f"v2.{version}_s{seed}"][ref]["map50_95"] - .38)*3500 for version in [1, 2]]
            parts.extend([f'<path d="M{u} {y}H{v}" stroke="{MUTED}" stroke-width="2"/>',
                          circle(u, y), square(v, y)])
    parts.extend([label(14, 270, "Средняя точность"),
                  circle(253, 263), label(275, 270, "Обучение на версии 2.1"),
                  square(574, 263), label(596, 270, "Обучение на версии 2.2")])
    return svg(1008, 284, parts)


if __name__ == "__main__":
    from resvg_py import svg_to_bytes
    (OUT / "webui-examples.png").write_bytes(svg_to_bytes(svg_string=examples(), zoom=2))
    (OUT / "webui-ranking.svg").write_text(ranking(), encoding="utf-8")
