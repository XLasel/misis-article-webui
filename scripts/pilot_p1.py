#!/usr/bin/env python3
"""
Pilot p1: when can a human notice `misalignment` and `distorted_image` on a SINGLE screenshot?

Builds a small controlled stimulus set from the project generator (upstream/kseniia_v2, unchanged):
  * translate (misalignment, mode a): shift 10/16/24/36 px  x  reference cue high (>=2 aligned neighbours) / low (0)
  * rotate    (misalignment, mode b): 1.5/3/5/8 deg  x  text-like / box-like element
  * distort   (distorted_image):      stretch factor ~1.4/1.6/2.0  x  recognisable object / texture picture
  * normal controls (no defect)
Pages that already contain "natural" defects (overlaps, text overflow, broken images) are rejected, so the
injected defect is the only one.

Outputs (in --out):
  pilot-p1-human/            blind kit (index.html + img/qNNN.jpg + README.txt)  -> zipped as pilot-p1-human.zip
  private/pilot-p1.key.csv   ground truth for every item (DO NOT give to reviewers)
  private/clean/qNNN.jpg     clean twin of every altered item (for figures, never shown to reviewers)
  private/preview_*.jpg      annotated contact sheets for QA

Run:  python scripts/pilot_p1.py --upstream upstream/kseniia_v2 --out reports/pilot-p1
Needs: playwright + chromium, pillow, numpy, scikit-image, scikit-learn (same as the generator).
"""
import argparse
import csv
import hashlib
import json
import random
import shutil
import sys
import time
from pathlib import Path

SEED0 = 7_100_000          # page seeds are disjoint from the dataset (2026000.., 2526000..)
KIT_SEED = 20261202

# ---- design (fixed before any human answer is collected) -------------------------------------------------
T_LEVELS = [10, 16, 24, 36]                    # px
T_CELLS = {("high", 3), ("low", 2)}            # (reference class, items per level)
R_LEVELS = [1.5, 3, 5, 8]                      # degrees
R_GROUPS = {"textlike": 2, "boxlike": 1}       # items per level
D_BINS = {"1.4": (1.3, 1.5), "1.6": (1.5, 1.8), "2.0": (1.8, 2.7)}
D_GROUPS = {"object": 4, "texture": 2}         # items per factor bin
N_NORMAL = 28

TEXTLIKE = {"title", "text", "label", "nav", "btn"}
BOXLIKE = {"img", "card", "input", "stat"}
T_ROLES = {"card", "btn", "input", "nav", "stat", "img", "title", "label", "text"}   # no full-width rows / charts

SCAN_JS = r"""
() => {
  const VW=innerWidth, VH=innerHeight;
  const R=e=>{const b=e.getBoundingClientRect();return {x:b.left,y:b.top,w:b.width,h:b.height};};
  const IA=(a,b)=>{const w=Math.min(a.x+a.w,b.x+b.w)-Math.max(a.x,b.x),h=Math.min(a.y+a.h,b.y+b.h)-Math.max(a.y,b.y);return (w>0&&h>0)?w*h:0;};
  const TR=e=>{const g=document.createRange();g.selectNodeContents(e);const b=g.getBoundingClientRect();return {x:b.left,y:b.top,w:b.width,h:b.height};};
  const els=[...document.querySelectorAll('[data-r]')];
  const info=els.map(e=>({e:e,r:R(e),eid:+e.dataset.eid,role:e.dataset.r,fixed:!!e.closest('.cookie,.chatb'),bg:e.classList.contains('bgimg')}));
  const vis=info.filter(o=>o.r.w>2&&o.r.h>2&&getComputedStyle(o.e).visibility!=='hidden');
  const nd=[];
  for(let i=0;i<vis.length;i++)for(let j=i+1;j<vis.length;j++){
    const a=vis[i],b=vis[j];
    if(a.e.contains(b.e)||b.e.contains(a.e)||a.fixed||b.fixed||a.bg||b.bg)continue;
    const ia=IA(a.r,b.r);
    if(ia>20&&ia>0.03*Math.min(a.r.w*a.r.h,b.r.w*b.r.h))nd.push(['overlap',a.eid,b.eid]);
  }
  for(const o of vis){
    if(o.e.children.length===0&&['title','text','label','nav','btn','stat-val'].includes(o.role)&&o.e.textContent.trim()){
      const t=TR(o.e);if(t.w>o.r.w+2)nd.push(['text_overflow',o.eid]);
    }
    if(o.e.tagName==='IMG'&&!o.e.naturalWidth&&o.r.w>0)nd.push(['broken_image',o.eid]);
  }
  const items=info.map(o=>{
    let refX=0,refY=0;
    for(const p of info){
      if(p===o||p.e.contains(o.e)||o.e.contains(p.e)||p.r.w<8||p.r.h<8||p.fixed||p.bg)continue;
      const a=p.r,b=o.r;
      if(Math.hypot(a.x+a.w/2-b.x-b.w/2,a.y+a.h/2-b.y-b.h/2)>700)continue;
      const hD=a.x+a.w<=b.x+1||b.x+b.w<=a.x+1, vD=a.y+a.h<=b.y+1||b.y+b.h<=a.y+1;
      if(hD&&(Math.abs(a.y-b.y)<3||Math.abs(a.y+a.h-b.y-b.h)<3||Math.abs(a.y+a.h/2-b.y-b.h/2)<3))refY++;
      if(vD&&(Math.abs(a.x-b.x)<3||Math.abs(a.x+a.w-b.x-b.w)<3||Math.abs(a.x+a.w/2-b.x-b.w/2)<3))refX++;
    }
    const img=o.e.tagName==='IMG'?{src:o.e.getAttribute('src'),nw:o.e.naturalWidth,nh:o.e.naturalHeight}:null;
    return {eid:o.eid,role:o.role,x:o.r.x,y:o.r.y,w:o.r.w,h:o.r.h,refX:refX,refY:refY,fixed:o.fixed,bg:o.bg,img:img};
  });
  return {vw:VW,vh:VH,nd:nd,banners:[...document.querySelectorAll('.cookie,.chatb')].map(R),items:items};
}
"""

OVERLAP_AFTER_JS = r"""
(eid) => {
  const el=document.querySelector('[data-eid="'+eid+'"]');
  const R=e=>{const b=e.getBoundingClientRect();return {x:b.left,y:b.top,w:b.width,h:b.height};};
  const IA=(a,b)=>{const w=Math.min(a.x+a.w,b.x+b.w)-Math.max(a.x,b.x),h=Math.min(a.y+a.h,b.y+b.h)-Math.max(a.y,b.y);return (w>0&&h>0)?w*h:0;};
  const a=R(el);let worst=0;
  for(const o of document.querySelectorAll('[data-r]')){
    if(o===el||o.contains(el)||el.contains(o)||o.closest('.cookie,.chatb')||o.classList.contains('bgimg'))continue;
    const b=R(o);if(b.w<8||b.h<8)continue;
    worst=Math.max(worst,IA(a,b)/Math.min(a.w*a.h,b.w*b.h));
  }
  return worst;
}
"""


def rect_hit(b, r):
    return not (b[0] + b[2] <= r["x"] or r["x"] + r["w"] <= b[0] or b[1] + b[3] <= r["y"] or r["y"] + r["h"] <= b[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--max-pages", type=int, default=2500)
    ap.add_argument("--quick", action="store_true", help="tiny set for debugging")
    a = ap.parse_args()
    sys.path.insert(0, str(a.upstream.resolve()))
    import io
    import numpy as np
    from PIL import Image
    from playwright.sync_api import sync_playwright
    import assets_pool
    import generate_dataset as gd
    import pages

    out = a.out
    priv = out / "private"
    (priv / "clean").mkdir(parents=True, exist_ok=True)
    kit_dir = out / "pilot-p1-human"
    if kit_dir.exists():
        shutil.rmtree(kit_dir)
    (kit_dir / "img").mkdir(parents=True)

    pool = assets_pool.build_pool(2026)            # same seed as the dataset builder (--seed 2026)
    by_id = {p["id"]: p["data"] for p in pool}
    src_names = [n for n, _ in assets_pool._real_sources()]
    sub = {}
    for p in pool:
        if p["kind"] == "photo":
            nm = src_names[p["id"] // 9] if p["id"] // 9 < len(src_names) else "photo"
            sub[p["id"]] = ("object" if nm in ("coffee", "chelsea", "rocket", "sk0", "sk1") else "texture", nm)
        elif p["kind"] == "product":
            sub[p["id"]] = ("object", "product")
        elif p["kind"] == "avatar":
            sub[p["id"]] = ("avatar", "avatar")
        else:
            sub[p["id"]] = ("texture", p["kind"])

    # ---- quotas ----------------------------------------------------------------------------------------
    quota = {}
    for lv in T_LEVELS:
        for ref, n in T_CELLS:
            quota[("T", lv, ref)] = n
    for lv in R_LEVELS:
        for g, n in R_GROUPS.items():
            quota[("R", lv, g)] = n
    for b, _ in D_BINS.items():
        for g, n in D_GROUPS.items():
            quota[("D", b, g)] = n
    need_normal = N_NORMAL
    if a.quick:
        quota = {k: 1 for k in list(quota)[:6]}
        need_normal = 3
    remaining = dict(quota)

    def handler(route):
        u = route.request.url
        if "/img/" in u:
            try:
                return route.fulfill(status=200, content_type="image/jpeg", body=by_id[int(u.rsplit("/", 1)[1].split(".")[0])])
            except Exception:
                pass
        return route.fulfill(status=404, body="")

    def shot_png(page):
        gd.settle(page)
        return Image.open(io.BytesIO(page.screenshot(type="png"))).convert("RGB")

    items, rng = [], random.Random(KIT_SEED)
    stats = dict(pages=0, rejected_natural=0, no_option=0, failed_apply=0)
    t0 = time.time()
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        ctx = browser.new_context(viewport=dict(width=1280, height=720), device_scale_factor=1)
        ctx.route("https://pool.test/**", handler)
        page = ctx.new_page()
        for i in range(a.max_pages):
            if not any(remaining.values()) and need_normal <= 0:
                break
            seed = SEED0 + i
            html, meta, c = pages.build_page(seed, pool, gd.HELPERS)
            W, H = meta["vw"], meta["vh"]
            page.set_viewport_size(dict(width=W, height=H))
            page.set_content(html, wait_until="load")
            gd.settle(page)
            sc = page.evaluate(SCAN_JS)
            stats["pages"] += 1
            if sc["nd"]:
                stats["rejected_natural"] += 1
                continue
            r = random.Random(seed * 31 + 7)
            options = []
            for it in sc["items"]:
                if it["fixed"] or it["bg"] or it["w"] < 24 or it["h"] < 14:
                    continue
                box = dict(x=it["x"], y=it["y"], w=it["w"], h=it["h"])
                if not gd.valid_box(box, W, H):
                    continue
                role = it["role"]
                if role in T_ROLES:
                    for axis in "xy":
                        rn = it["refY"] if axis == "y" else it["refX"]
                        cls = "high" if rn >= 2 else ("low" if rn == 0 else None)
                        if cls is None:
                            continue
                        for lv in T_LEVELS:
                            if remaining.get(("T", lv, cls), 0) > 0:
                                options.append(("T", lv, cls, it, dict(axis=axis, mag=r.choice([-1, 1]) * lv, ref_n=rn)))
                if role in TEXTLIKE | BOXLIKE and it["w"] <= 0.6 * W:
                    g = "textlike" if role in TEXTLIKE else "boxlike"
                    for lv in R_LEVELS:
                        if remaining.get(("R", lv, g), 0) > 0:
                            options.append(("R", lv, g, it, dict(rot=r.choice([-1, 1]) * lv)))
                if role == "img" and it["img"] and it["img"]["nw"] and it["w"] >= 90 and it["h"] >= 60:
                    pid = int(it["img"]["src"].rsplit("/", 1)[1].split(".")[0])
                    grp, srcname = sub[pid]
                    if grp != "avatar":
                        q, nat = it["w"] / it["h"], it["img"]["nw"] / it["img"]["nh"]
                        f = max(q / nat, nat / q)
                        for b, (lo, hi) in D_BINS.items():
                            if lo <= f < hi and remaining.get(("D", b, grp), 0) > 0:
                                options.append(("D", b, grp, it, dict(factor=f, pool_id=pid, src=srcname)))
            if options:
                # prefer cells with the largest remaining quota
                weights = [remaining[(o[0], o[1], o[2])] for o in options]
                tries = 0
                chosen = None
                while options and tries < 6:
                    k = r.choices(range(len(options)), weights)[0]
                    kind_, lv, grp, it, extra = options.pop(k)
                    weights.pop(k)
                    tries += 1
                    page.set_content(html, wait_until="load")
                    gd.settle(page)
                    if kind_ == "D":
                        res = page.evaluate("([k,e,p])=>window.__apply(k,e,p)", ["distorted_image", it["eid"], {}])
                        cls_name = "distorted_image"
                    else:
                        p = dict(u1=0.5, u2=0.5, axis=extra.get("axis", "x"), mag=extra.get("mag", 0), mode="a" if kind_ == "T" else "b",
                                 rot=extra.get("rot", 0))
                        res = page.evaluate("([k,e,p])=>window.__apply(k,e,p)", ["misalignment", it["eid"], p])
                        cls_name = "misalignment"
                    if not res:
                        stats["failed_apply"] += 1
                        continue
                    gd.settle(page)
                    bb = page.evaluate("items=>window.__final(items)", [[cls_name, it["eid"]]])[0]
                    if not gd.valid_box(bb, W, H):
                        continue
                    if kind_ != "D" and page.evaluate(OVERLAP_AFTER_JS, it["eid"]) > 0.04:
                        continue
                    cb = gd.clip_box(bb, W, H)
                    if any(rect_hit(cb, bn) for bn in sc["banners"]):
                        continue
                    alt = shot_png(page)
                    page.set_content(html, wait_until="load")
                    clean = shot_png(page)
                    diff = (np.abs(np.asarray(alt, np.int16) - np.asarray(clean, np.int16)).max(2) > 24)
                    x, y, w, h = [int(round(v)) for v in cb]
                    changed = float(diff[y:y + h, x:x + w].mean()) if w * h else 0.0
                    changed_all = float(diff.mean())
                    chosen = dict(kind=kind_, lv=lv, grp=grp, it=it, extra=extra, bbox=cb, alt=alt, clean=clean,
                                  changed=changed, changed_all=changed_all, res=res)
                    break
                if chosen:
                    remaining[(chosen["kind"], chosen["lv"], chosen["grp"])] -= 1
                    items.append(dict(chosen, meta=meta, seed=seed, W=W, H=H))
                    continue
                stats["no_option"] += 1
            if need_normal > 0 and not options:
                page.set_content(html, wait_until="load")
                clean = shot_png(page)
                items.append(dict(kind="N", meta=meta, seed=seed, W=W, H=H, clean=clean, alt=clean, bbox=None))
                need_normal -= 1
        browser.close()
    print(f"pages scanned {stats['pages']} ({stats}); items {len(items)}; unfilled {sum(max(0, v) for v in remaining.values())} "
          f"normal_missing {max(0, need_normal)}; {time.time() - t0:.0f}s", file=sys.stderr)
    unfilled = {str(k): v for k, v in remaining.items() if v > 0}
    if unfilled:
        print("UNFILLED CELLS:", unfilled, file=sys.stderr)

    # ---- assemble blind kit + private key ------------------------------------------------------------------
    rng.shuffle(items)
    key_rows, kit_items = [], []
    for n, it in enumerate(items, 1):
        qid = f"q{n:03d}"
        it["alt"].save(kit_dir / "img" / f"{qid}.jpg", "JPEG", quality=88)
        W, H = it["W"], it["H"]
        row = dict(item_id=qid, seed=it["seed"], device=it["meta"]["device"], vw=W, vh=H, page_type=it["meta"]["template"],
                   style=it["meta"]["style"], lang=it["meta"]["lang"], dark=int(it["meta"]["dark"]))
        if it["kind"] == "N":
            row.update(condition="normal", level="", group="", role="", ref_n="", axis="", param="", bbox="", changed_frac="", pic_src="")
        else:
            it["clean"].save(priv / "clean" / f"{qid}.jpg", "JPEG", quality=88)
            x, y, w, h = it["bbox"]
            e = it["extra"]
            cond = {"T": "translate", "R": "rotate", "D": "distort"}[it["kind"]]
            param = {"T": e.get("mag"), "R": e.get("rot"), "D": round(e.get("factor", 0), 2)}[it["kind"]]
            row.update(condition=cond, level=it["lv"], group=it["grp"], role=it["it"]["role"], ref_n=e.get("ref_n", ""),
                       axis=e.get("axis", ""), param=param, bbox=json.dumps([round(x, 1), round(y, 1), round(w, 1), round(h, 1)]),
                       changed_frac=round(it["changed"], 3), pic_src=e.get("src", ""))
        key_rows.append(row)
        kit_items.append(dict(id=qid, img=f"img/{qid}.jpg", w=W, h=H))
    keyp = priv / "pilot-p1.key.csv"
    with keyp.open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(key_rows[0].keys()))
        wr.writeheader()
        wr.writerows(key_rows)
    tpl = (Path(__file__).resolve().parent / "pilot_p1_template.html").read_text(encoding="utf-8")
    (kit_dir / "index.html").write_text(tpl.replace("/*ITEMS*/[]", json.dumps(kit_items)).replace("__KIT__", "pilot-p1-human"), encoding="utf-8")
    (kit_dir / "README.txt").write_text("Открыть index.html в Chrome или Safari. Инструкция внутри страницы.\n", encoding="utf-8")
    shutil.make_archive(str(out / "pilot-p1-human"), "zip", root_dir=out, base_dir="pilot-p1-human")
    sha = hashlib.sha256(keyp.read_bytes()).hexdigest()
    (priv / "pilot-p1.key.sha256").write_text(sha + "\n")
    print(json.dumps(dict(items=len(kit_items), key_sha256=sha, stats=stats, unfilled=unfilled), ensure_ascii=False))


if __name__ == "__main__":
    main()
