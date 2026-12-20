"""Reproduce the Shift120 triptych with python -m scripts.misis_shift.

Use the original, hash-checked JPEGs and saved pair_s2 outputs, without
inference. Only the rendered crop is part of the article.
"""
import base64
import csv
import json

from scripts.misis_examples import ACCENT, INK, OUT, ROOT, RULE, boundary, checked, label, read, svg
from scripts.score_val_geometry import iou, require

SCENE, MODEL = "s020", "pair_s2"
DATA = ROOT / "results/paired"
LOCAL = ROOT / "reports/paired"
TOP, BOTTOM = 70, 374


def example():
    receipt = read(DATA / "inference.json")[MODEL]
    primary = read(DATA / "eval_reference.json")
    confidence = primary["challenge"]["confidence"]
    require(receipt["benchmark"] == "shift120" and receipt["split"] == "challenge"
            and confidence == 0.03 and primary["iou"] == 0.5, "Check the Shift120 protocol")
    manifest = json.loads(checked(DATA / "benchmark/manifest.json", receipt["manifest_sha256"]))
    scene, = (m for m in manifest if m["id"] == SCENE)
    forecast = LOCAL / "predictions" / f"{MODEL}.json"
    outputs = json.loads(checked(forecast, receipt["predictions_sha256"]))[SCENE]
    table = checked(DATA / "challenge.csv", primary["sources"]["challenge.csv"])
    row, = (r for r in csv.DictReader(table.decode().splitlines())
            if (r["id"], r["model"]) == (SCENE, MODEL))
    require(scene["role"] == "btn" and scene["axis"] == "y" and scene["sign"] == 1
            and scene["px"] == 30 and scene["benign"]["role"] == "title",
            "Check the shifted button and the allowed title change")
    boxes = {}
    for state, field in (("after", "target"), ("benign", "benign")):
        # There is exactly one retained prediction on each of the two comparisons.
        (category, score, *coords), = (p for p in outputs[state] if p[1] >= confidence)
        require(category == 3 and score == float(row[field]), f"Check {state} prediction")
        boxes[state] = coords
    overlap = iou(boxes["after"], scene["bbox"])
    require(round(overlap, 3) == 0.939 and iou(boxes["benign"], scene["benign"]["bbox"]) >= 0.5,
            "Check prediction locations against the manifest")
    return scene, boxes, overlap


def triptych():
    scene, boxes, overlap = example()
    width = 324
    scale = width / scene["width"]
    height = (BOTTOM - TOP) * scale
    top = 38
    parts = []
    for i, (state, title) in enumerate((
        ("before", "Исходный фрагмент"),
        ("after", "Сдвиг кнопки на 30 пикселей"),
        ("benign", "Допустимая правка"),
    )):
        file = LOCAL / "challenge" / f"{SCENE}_{state}.jpg"
        data = base64.b64encode(checked(file, scene["sha256"][state])).decode("ascii")
        left, offset = 2 + i * 340, top - TOP * scale
        # All three panels show the same viewport and scale. The JPEG itself
        # is never annotated in place. The first photograph starts below y=374.
        parts.extend([
            label(left + width / 2, 25, title, 22, "middle", True),
            f'<clipPath id="{state}"><rect x="{left}" y="{top}" width="{width}" height="{height}"/></clipPath>',
            f'<g clip-path="url(#{state})"><image xlink:href="data:image/jpeg;base64,{data}" '
            f'x="{left}" y="{offset}" width="{width}" height="{scene["height"]*scale}"/></g>',
            f'<rect x="{left}" y="{top}" width="{width}" height="{height}" stroke="{RULE}" fill="none"/>',
        ])
        if state == "after":
            x, y, w, h = scene["bbox"]
            parts.append(boundary(left+x*scale, offset+y*scale, w*scale, h*scale))
        if state in boxes:
            x1, y1, x2, y2 = boxes[state]
            parts.append(boundary(left+x1*scale, offset+y1*scale, (x2-x1)*scale, (y2-y1)*scale,
                                  prediction=True))
    y = top + height + 28
    parts.extend([
        f'<path d="M12 {y-6}h52" stroke="{INK}" stroke-width="2.25"/>',
        label(74, y, "Эталон"),
        f'<path d="M165 {y-6}h52" stroke="{ACCENT}" stroke-width="4.5" stroke-dasharray="8 14"/>',
        label(227, y, "Прогноз"),
        label(504, y, f"Попадание, IoU = {overlap:.3f}".replace(".", ","), 21, "middle"),
        label(844, y, "Ложная тревога", 21, "middle"),
    ])
    return svg(1008, round(y + 9), parts)


if __name__ == "__main__":
    from resvg_py import svg_to_bytes

    (OUT / "webui-shift.png").write_bytes(svg_to_bytes(svg_string=triptych(), zoom=2))
