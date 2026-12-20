"""Локальный повтор с записью новых снимков только в reports/price-equivalence/."""

import hashlib
import json
import platform
import tempfile
from importlib.metadata import version
from pathlib import Path

from playwright.sync_api import sync_playwright

from . import generate as g

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports" / "price-equivalence"
REFERENCE = ROOT / "results" / "price-equivalence"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check(page, row, i, folder):
    family = row["family"]
    page.set_content(g.markup(family, i, *g.EXAMPLES[family][i][:3]))
    # При сдвиге вверх на 30 px верхняя граница должна остаться в слоте.
    top = 32 if row["dy"] == -30 else 16
    styles = {
        "standard": "",
        "compact": "top:42px;width:120px;height:36px;line-height:36px",
        "padded": f"top:{top}px;width:200px;height:88px;padding-top:{40-top}px",
    }
    item = {}
    for kind in g.KINDS:
        move = kind in ("shift", "both")
        value = row["price_after"] if kind in ("edit", "both") else row["price_before"]
        dx, dy = (row["dx"], row["dy"]) if move else (0, 0)
        boxes = {}
        for name, style in styles.items():
            page.eval_on_selector("#price", "(p,style)=>{p.style.cssText=style}", style)
            m = page.evaluate(g.MEASURE, [value, dx, dy])
            assert m["lines"] == 1 and m["window"] == [1200, 840, 1200, 840]
            assert m["slot"] == row["slot_bbox"]
            assert m["text"] == row["text_bbox" if move else "before_text_bbox"]
            assert g.contains(m["slot"], m["bbox"]) and g.contains(m["bbox"], m["text"])
            assert all(g.separate(m["bbox"], n) for n in m["neighbors"])
            if name == "standard":
                assert m["bbox"] == row["bbox" if move else "before_bbox"]
                neighbors = m["all"]
            assert neighbors == m["all"]
            boxes[name] = m["bbox"]
            png = page.screenshot(type="png")
            jpeg = page.screenshot(type="jpeg", quality=94)
            stem = f"{row['id']}_{kind}"
            (folder / name / f"{stem}.png").write_bytes(png)
            (folder / name / f"{stem}.jpg").write_bytes(jpeg)
            rgb = g.pixels(png, "PNG").tobytes()
            if name == "standard":
                original = rgb
            assert rgb == original, (stem, name, "RGB")
            assert jpeg == (folder / "data" / f"{stem}.jpg").read_bytes(), (stem, name, "JPEG")
        assert g.contains(boxes["padded"], boxes["compact"])
        if kind != "base":
            for name in boxes:
                assert boxes[name] == g.xy_shift(item["base"]["boxes"][name], dx, dy)
        item[kind] = dict(rgb_sha256=sha(original), jpeg_sha256=sha(jpeg), boxes=boxes)
    return item


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    REPORTS.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(dir=REPORTS, prefix="repeat-"))
    print(folder.relative_to(ROOT), flush=True)
    for name in ("data", "standard", "compact", "padded"):
        (folder / name).mkdir()
    with sync_playwright() as pw:
        opts = {} if Path(pw.chromium.executable_path).exists() else {"channel": "chrome"}
        browser = pw.chromium.launch(
            headless=True, args=["--disable-background-networking", "--disable-sync"], **opts
        )
        ctx = browser.new_context(
            viewport=g.SIZE, device_scale_factor=1, locale="ru-RU", offline=True,
            service_workers="block",
        )
        page = ctx.new_page()
        requests = []
        page.on("request", lambda req: requests.append(req.url))
        rows = [g.generate(page, f, i, row, folder / "data")
                for f, examples in g.EXAMPLES.items() for i, row in enumerate(examples)]
        raw = (json.dumps(rows, indent=2, ensure_ascii=False) + "\n").encode()
        (folder / "data" / "manifest.json").write_bytes(raw)
        results = {r["id"]: check(page, r, int(r["id"][-2:]) - 1, folder) for r in rows}
        assert not requests
        record = dict(
            manifest_sha256=sha(raw), python=platform.python_version(), platform=platform.platform(),
            browser=browser.version, channel=opts.get("channel", "chromium"),
            dependencies={k: version(k) for k in ("playwright", "numpy", "pillow")},
            code={p.name: sha(p.read_bytes()) for p in (Path(__file__), Path(g.__file__))},
            results=results,
        )
        browser.close()
    (folder / "repeat.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print("Within-frame RGB and JPEG match across all three sizes.", flush=True)
    assert raw == (REFERENCE / "manifest.json").read_bytes(), "Reference manifest differs"
    ref = json.loads((REFERENCE / "invisible.json").read_bytes())
    assert results == ref["results"], "Reference RGB, JPEG or geometry differs"
    print("Reference manifest, 48 RGB hashes, JPEG hashes and all 144 boxes match.")


if __name__ == "__main__":
    main()
