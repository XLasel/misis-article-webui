"""Generate held-out, registered shift triplets from the unchanged UI generator.

Run: python scripts/build_shift_benchmark.py --out reports/paired/challenge
Needs Playwright Chromium, numpy, Pillow, scikit-image, scikit-learn and scipy.
The browser renders original pages, allowed text updates and isolated CSS shifts.
No model predictions or detector labels enter page selection.
Archive the triplets with their SHA-256 manifest. Chromium can resample
photographs slightly differently across separate runs.
"""
import argparse
import csv
import hashlib
import io
import itertools
import json
import platform
import random
import subprocess
import sys
from collections import Counter
from importlib.metadata import version
from pathlib import Path

from pilot_p1 import SCAN_JS

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / 'upstream/kseniia_v2'
BASE_SEED = 8_200_000
POOL_SEED = 2026  # shared source images and page templates, independent scenarios
LEVELS = (16, 30, 36)
ROLES = ('btn', 'label', 'card', 'input', 'img')
QUALITY = 88

# Require fully onscreen targets and peers. Offscreen elements cannot provide
# a visible alignment cue. Never count descendants of the target as peers.
PROBE = r"""
([roles,levels]) => {
  const elements = [...document.querySelectorAll('[data-eid]')];
  const rect = e => {
    const b = e.getBoundingClientRect();
    return [b.x, b.y, b.width, b.height];
  };
  const onscreen = ([x,y,w,h]) => (x>=0 && y>=0 && x+w<=innerWidth && y+h<=innerHeight && w>=8 && h>=8);
  const items = elements.map(e => ({e, b:rect(e), role:e.dataset.r, eid:+e.dataset.eid}))
    .filter(i => !i.e.closest('.cookie,.chatb,.bgimg') && getComputedStyle(i.e).visibility === 'visible');
  const visible = items.filter(i => onscreen(i.b));
  // Include untagged headings and logos in collision detection.
  const text = [...document.querySelectorAll('body *')].filter(e => !e.dataset.r &&
    e.childElementCount===0 && e.textContent.trim()).map(e=>({e,b:rect(e)}));
  const blockers = [...items,...text];
  const leaf = visible.filter(a => !visible.some(b => a!==b && a.e.contains(b.e)));
  const other = (a,b) => !a.e.contains(b.e) && !b.e.contains(a.e);
  const intersect = ([x,y,w,h],[u,v,p,q]) => Math.max(0, Math.min(x+w,u+p)-Math.max(x,u))
                                            * Math.max(0, Math.min(y+h,v+q)-Math.max(y,v));
  const nref = (a,axis) => {
    const [x,y,w,h]=a.b;
    return leaf.filter(b => {
      if (!other(a,b)) return false;
      const [u,v,p,q]=b.b;
      if (Math.hypot(u+p/2-x-w/2, v+q/2-y-h/2)>700) return false;
      const aligned = (d,l,k) => [0,.5,1].some(t => Math.abs(d+t*(l-k))<3);
      return axis==='x' ? (v+q<=y+1||y+h<=v+1)&&aligned(x-u,w,p)
                        : (u+p<=x+1||x+w<=u+1)&&aligned(y-v,h,q);
    }).length;
  };
  const valid = (a,b) => {
    if (!onscreen(b)||blockers.some(j => other(a,j) && intersect(b,j.b)>0)) return false;
    const [x,y,w,h]=b;
    for (let e=a.e.parentElement;e;e=e.parentElement) {
      const css=getComputedStyle(e), [u,v,p,q]=rect(e);
      if (css.overflowX!=='visible' && (x<u || x+w>u+p)) return false;
      if (css.overflowY!=='visible' && (y<v || y+h>v+q)) return false;
    }
    return true;
  };
  const opts=[];
  for (const a of visible) {
    const [x,y,w,h]=a.b;
    if (!roles.includes(a.role)||w<24||h<14||w*h>.25*innerWidth*innerHeight||!valid(a,a.b)) continue;
    const style = getComputedStyle(a.e);
    if (style.display==='inline'||style.transform!=='none') continue;
    for (const axis of ['x','y']) {
      const n=nref(a,axis);
      if (n===1) continue;
      for (const sign of [-1,1]) {
        const allowed=levels.filter(v => valid(a,[x+(axis==='x'?v*sign:0),y+(axis==='y'?v*sign:0),w,h]));
        if (allowed.length) opts.push({eid:a.eid,role:a.role,axis,ref_n:n,cue:n?'high':'low',sign,levels:allowed});
      }
    }
  }
  return opts;
}
"""

# Change only the text of one onscreen node. Require every layout box on
# the page to remain fixed. A changed glyph run may have a different width.
BENIGN = r"""
(groups) => {
  const nodes=[...document.querySelectorAll('body *')];
  const rects = () => nodes.map(e=>{
    const b=e.getBoundingClientRect();
    return [b.x,b.y,b.width,b.height].join(',');
  }).join('|');
  const initial=rects();
  for (const e of document.querySelectorAll('[data-eid]')) {
    if (e.children.length || e.childNodes.length!==1 || e.firstChild.nodeType!==3) continue;
    const b=e.getBoundingClientRect();
    if (b.width<20||b.height<10||b.x<0||b.y<0||b.right>innerWidth||b.bottom>innerHeight) continue;
    const old=e.textContent, g=groups.find(g=>g.includes(old));
    const used=new Set([...e.parentElement.children].map(c=>c.textContent));
    let choices = g ? g.filter(x => x!==old && !used.has(x)) : [];
    if (/\d/.test(old)) choices.push(old.replace(/\d(?=\D*$)/,s=>s==='9'?'8':String(+s+1)));
    for (const text of choices) {
      e.textContent=text;
      if (rects()===initial && e.scrollWidth<=e.clientWidth+1 && e.scrollHeight<=e.clientHeight+1) {
        return {eid:+e.dataset.eid,role:e.dataset.r,old,text,bbox:[b.x,b.y,b.width,b.height]};
      }
    }
    e.textContent=old;
  }
  return null;
}
"""


def render(page, pool, seed):
    import pages
    import generate_dataset as gd

    html, meta, ctx = pages.build_page(seed, pool, gd.HELPERS)
    viewport = dict(width=meta['vw'], height=meta['vh'])
    if page.viewport_size != viewport:
        page.set_viewport_size(viewport)
    page.set_content(html, wait_until='load')
    return meta, ctx


def groups(ctx):
    return [v for k, v in ctx.L.items() if isinstance(v, list) and k != 'extra']


def scan(page, pool, seed):
    _, ctx = render(page, pool, seed)
    sc = page.evaluate(SCAN_JS)
    if sc['nd'] or sc['banners']:
        return []
    opts = page.evaluate(PROBE, [ROLES, LEVELS])
    if not opts or not page.evaluate(BENIGN, groups(ctx)):
        return []
    return opts


def setup(browser, pool, viewport=None):
    by_id = {f"https://pool.test/img/{it['id']}.jpg": it['data'] for it in pool}

    def serve(route):
        if route.request.url in by_id:
            route.fulfill(status=200, content_type='image/jpeg', body=by_id[route.request.url])
        else:
            route.abort()

    ctx = browser.new_context(viewport=viewport, device_scale_factor=1, locale='en-US', timezone_id='UTC')
    ctx.route('**/*', serve)
    return ctx.new_page()

# A Range is a layout estimate of a text run, not a mask of the ink. For
# cards, buttons, images and fields the whole component is visually relevant.
MEASURE = r"""
id => {
  const e=document.querySelector('[data-eid="'+id+'"]');
  const box=b=>[b.x,b.y,b.width,b.height];
  const bounds=box(e.getBoundingClientRect());
  if (e.dataset.r!=='label') return {box:bounds, visible:bounds};
  const range=document.createRange();
  range.selectNodeContents(e);
  return {box:bounds, visible:box(range.getBoundingClientRect())};
}
"""


def slots(quick=False):
    """Five of each sign per condition. Role is a matching preference."""
    cells = itertools.product('xy', LEVELS, ('high', 'low'))
    if quick:
        return [(*cell, (-1)**i, ROLES[i % len(ROLES)]) for i, cell in enumerate(cells)]
    return [(*cell, sign, role) for cell in cells for sign in (-1, 1) for role in ROLES]


def assign(pool, quick):
    """Match distinct pages to slots. Never relax axis, size, cue or sign."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    plan = slots(quick)
    costs = np.full((len(plan), len(pool)), np.inf)
    choices = {}
    rng = random.Random(BASE_SEED)
    for j, (seed, opts) in enumerate(pool.items()):
        for opt in opts:
            for i, (axis, px, cue, sign, role) in enumerate(plan):
                if (opt['axis'], opt['cue'], opt['sign']) != (axis, cue, sign) or px not in opt['levels']:
                    continue
                # One mismatch outweighs all seeded tie breaks combined.
                cost = int(role != opt['role']) + rng.random() / len(plan)
                if cost < costs[i, j]:
                    costs[i, j] = cost
                    choices[i, j] = (seed, dict(opt, px=px))
    rows, cols = linear_sum_assignment(costs)
    if len(rows) != len(plan):
        raise ValueError('Not enough independent candidates')
    selected = [choices[k] for k in zip(rows, cols)]
    rng.shuffle(selected)
    return selected


def digest(b):
    return hashlib.sha256(b).hexdigest()


def capture(page):
    return page.screenshot(type='jpeg', quality=QUALITY, animations='disabled')


def changed(a, b, rect):
    import numpy as np
    from PIL import Image

    x, y, w, h = rect
    x1, y1, x2, y2 = (round(n) for n in (x, y, x+w, y+h))

    def region(blob):
        with Image.open(io.BytesIO(blob)) as image:
            return np.asarray(image, dtype=np.int16)[y1:y2, x1:x2]

    return int((np.max(np.abs(region(a) - region(b)), axis=-1) > 24).sum())


def triplet(page, pool, seed, opt):
    meta, ctx = render(page, pool, seed)
    if {k:v for k,v in opt.items() if k != 'px'} not in page.evaluate(PROBE, [ROLES, LEVELS]):
        raise ValueError(f'Candidate changed while rendering {seed}')
    eid = opt['eid']
    origin = page.evaluate(MEASURE, eid)
    # Wait for full image decoding and a stable layout after viewport changes.
    page.evaluate('() => Promise.all([document.fonts.ready, ...[...document.images].map(e => e.decode())])')
    import generate_dataset as gd
    gd.settle(page)
    # Permit the browser to finish resampling photos. The restored baseline
    # must match byte for byte. Retry on the same DOM, never replace a seed.
    capture(page)
    for _ in range(3):
        before = capture(page)
        benign = page.evaluate(BENIGN, groups(ctx))
        if not benign:
            raise ValueError(f'No registered control for {seed}')
        allowed = capture(page)
        page.evaluate("""({eid,old}) => {
            document.querySelector('[data-eid="'+eid+'"]').textContent = old;
        }""", benign)
        if capture(page) == before:
            break
    else:
        raise ValueError(f'Unstable browser rendering at seed {seed}')
    params = dict(axis=opt['axis'], mode='a', mag=opt['px'] * opt['sign'])
    moved = page.evaluate("([i,p])=>window.__apply('misalignment', i, p)", [eid, params])
    dest = page.evaluate(MEASURE, eid)
    after = capture(page)
    images = dict(before=before, after=after, benign=allowed)
    if not moved or moved['param'] != params['mag'] or moved['role'] != opt['role']:
        raise ValueError(f'Invalid operation for {seed}')
    row = dict(seed=seed, axis=opt['axis'], px=opt['px'], sign=opt['sign'], role=opt['role'],
               cue=opt['cue'], ref_n=opt['ref_n'], eid=eid, width=meta.pop('vw'), height=meta.pop('vh'),
               bbox=dest['box'], visible_bbox=dest['visible'], before_bbox=origin['box'],
               before_visible_bbox=origin['visible'], benign=benign, page=meta,
               changed_px=changed(before, after, dest['box']),
               benign_changed_px=changed(before, allowed, benign['bbox']),
               sha256={k:digest(b) for k,b in images.items()})
    return row, images


def check(row):
    """Reject relayout, clipping, invisible changes and incorrect strata."""
    expected = dict(x=[1, 0], y=[0, 1])[row['axis']]
    delta = [v * row['sign'] * row['px'] for v in expected] + [0, 0]
    for key in ('bbox', 'visible_bbox'):
        for name in (key, 'before_' + key):
            x, y, w, h = row[name]
            if not (w > 0 and h > 0 and 0 <= x <= row['width']-w and 0 <= y <= row['height']-h):
                raise ValueError('Target outside viewport')
        if any(abs(a-b-d) > .01 for a, b, d in zip(row[key], row['before_'+key], delta)):
            raise ValueError('Target displacement differs from the intended CSS operation')
    if not (row['cue'] == 'low' and row['ref_n'] == 0 or row['cue'] == 'high' and row['ref_n'] >= 2):
        raise ValueError('Unverified alignment cue')
    if row['changed_px'] < 1 or row['benign_changed_px'] < 1 or row['benign']['old'] == row['benign']['text']:
        raise ValueError('No changed pixels inside a marked region')


def prior(field, *paths):
    result = set()
    for path in paths:
        with (ROOT / 'data/manifests' / path).open(newline='', encoding='utf-8-sig') as f:
            result.update(r[field] for r in csv.DictReader(f))
    return result


def audit(rows, quick):
    expected = Counter(s[:4] for s in slots(quick))
    actual = Counter((r['axis'], r['px'], r['cue'], r['sign']) for r in rows)
    if actual != expected:
        raise ValueError('Invalid design or missing scenarios')
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Repeated page ID')
    seeds = {str(r['seed']) for r in rows}
    previous = prior('seed', 'webui-v2.metadata.csv', 'review/pilot-p1.key.csv')
    if len(seeds) != len(rows) or seeds & previous:
        raise ValueError('Repeated seed or seed shared with v2 / P1')
    hashes = {r['sha256'][k] for r in rows for k in ('before', 'after', 'benign')}
    known = prior('sha256', 'webui-v2.files.csv', 'webui-v2.2.files.csv', 'review/pilot-p1.jpeg.csv')
    if len(hashes) != 3 * len(rows) or hashes & known:
        raise ValueError('Repeated image or image shared with v2 / P1')
    for row in rows:
        check(row)


def verify(out, quick):
    from PIL import Image

    raw = (out / 'manifest.json').read_bytes()
    receipt = json.loads((out / 'generation.json').read_text())
    if receipt['manifest_sha256'] != digest(raw) or receipt['quick'] != quick:
        raise ValueError('Wrong generation record')
    rows = json.loads(raw)
    audit(rows, quick)
    for row in rows:
        for name, sha in row['sha256'].items():
            data = (out / f"{row['id']}_{name}.jpg").read_bytes()
            if digest(data) != sha:
                raise ValueError(f"Image hash mismatch: {row['id']} / {name}")
            with Image.open(io.BytesIO(data)) as im:
                if im.format != 'JPEG' or im.size != (row['width'], row['height']):
                    raise ValueError('Inconsistent dimensions or format')
                im.load()
    print(f"Verified {len(rows)} triplets, {digest(raw)}", flush=True)


def code():
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()

    return dict(commit=git('rev-parse', 'HEAD'), dirty=bool(git('status', '--porcelain')))


def generate(out, quick):
    sys.path.insert(0, str(UPSTREAM))
    import assets_pool
    import pages
    from playwright.sync_api import sync_playwright

    if out.exists():
        raise FileExistsError(f'Use a new directory: {out}')
    revision = code()
    pool = assets_pool.build_pool(POOL_SEED)
    if len(pool) != 136:
        raise ValueError('Expected all local source assets. Check the scikit packages.')
    offset = BASE_SEED + (100_000 if quick else 0)
    attempts = 140 if quick else 1200
    candidates = {}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(args=['--disable-gpu', '--force-color-profile=srgb',
                                           '--disable-partial-raster', '--num-raster-threads=1',
                                           '--disable-checker-imaging'])
        chromium = browser.version
        page = setup(browser, pool)
        for seed in range(offset, offset+attempts):
            options = scan(page, pool, seed)
            if options:
                candidates[seed] = options
        print(f'{len(candidates)} candidate pages in {attempts} scenarios', flush=True)
        selected = assign(candidates, quick)
        rows = []
        page.context.close()
        out.mkdir(parents=True, exist_ok=False)
        for i, (seed, opt) in enumerate(selected, 1):
            dev = random.Random(seed).choices(pages.DEVICES, [d[3] for d in pages.DEVICES])[0]
            page = setup(browser, pool, dict(width=dev[1], height=dev[2]))
            row, images = triplet(page, pool, seed, opt)
            page.context.close()
            row['id'] = f's{i:03d}'
            check(row)
            for name, blob in images.items():
                (out / f"{row['id']}_{name}.jpg").write_bytes(blob)
            rows.append(row)
        browser.close()
    audit(rows, quick)
    manifest = json.dumps(rows, ensure_ascii=False, indent=2) + '\n'
    packages = ('playwright', 'scikit-image', 'scikit-learn', 'numpy', 'pillow', 'scipy')
    record = dict(code=revision, script_sha256=digest(Path(__file__).read_bytes()), quick=quick,
                  seed_start=offset, attempted=attempts, candidates=len(candidates),
                  asset_seed=POOL_SEED, assignment_seed=BASE_SEED, jpeg_quality=QUALITY,
                  manifest_sha256=digest(manifest.encode()), roles=Counter(r['role'] for r in rows),
                  python=platform.python_version(), platform=platform.platform(), chromium=chromium,
                  packages={k:version(k) for k in packages})
    (out / 'manifest.json').write_text(manifest, encoding='utf-8')
    (out / 'generation.json').write_text(json.dumps(record, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--quick', action='store_true', help='12 smoke-test pages from separate seeds')
    parser.add_argument('--check', action='store_true', help='verify an existing set without rendering')
    args = parser.parse_args()
    if not args.check:
        generate(args.out, args.quick)
    verify(args.out, args.quick)
