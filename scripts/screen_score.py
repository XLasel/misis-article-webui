"""Portable replay of one-box comparisons. Python standard library only."""
import json
import math
import sys
from collections import Counter
from statistics import mean
from urllib.parse import urlparse

if __package__:
    from . import ru_score as old
else:
    import ru_score as old

ROOT, read, require, sha = old.ROOT, old.read, old.require, old.sha
OUT = ROOT/'results/screen-only'
DESIGN = ROOT/'experiments/screen-only'
METHODS = dict(plain=3, hybrid=3, tight=1, geo=1, revised=1, compact=1, screen=1, fusion=3, dom=1)
LABELS = dict(plain='Детектор Б', hybrid='Первый гибрид', tight='Тесная рамка',
              geo='Постоянные поля', revised='Новые края, прежние поля', compact='Компактная рамка',
              screen='Адаптивные границы', fusion='Адаптивные границы с Б', dom='Известный блок из DOM')
KEYS = ('shift_ink_50','shift_line_50','shift_block_50','both_block_50','shift_block_75','alerts')
VIEWS = ('edit', 'shift', 'both')


def sources():
    sites = read(DESIGN/'sites.json')
    spec = read(DESIGN/'protocol.json')
    first = read(DESIGN/'sites.first.json')
    require(sha(DESIGN/'sites.first.json') == spec['initial_sites']
            and sha(DESIGN/'protocol.first.json') == spec['initial_protocol'], 'wave 1')
    require(list(sites.items())[:len(first)] == list(first.items())
            and list(sites)[len(first):] == spec['extra'], 'wave order')
    domains = lambda src: {urlparse(v[0]).hostname.removeprefix('www.') for v in src.values()}
    require(not domains(sites) & domains(read(old.PROTOCOL/'sites.json'))
            and len(domains(sites)) == len(sites), 'duplicate website')
    require(set(sites)==set(spec['sha256'])==set(sum(spec['groups'].values(), [])), 'sources')
    return sites, spec


def validate(dev=False):
    prefix = 'dev_' if dev else ''
    src = old.OUT if dev else OUT
    run = read(OUT/(prefix+'run.json'))
    for key, path in [('protocol', DESIGN/'README.md'), ('method', ROOT/'scripts/screen_methods.py'),
                      ('trial', ROOT/'scripts/screen_trial.py'), ('rows', OUT/(prefix+'rows.json')),
                      ('manifest', src/'manifest.json'), ('capture', src/'capture.json'),
                      ('freeze', ROOT/'results/price288/freeze.json')]:
        require(sha(path)==run[key], key+' hash')
    freeze = read(ROOT/'results/price288/freeze.json')
    for seed in range(3):
        model = run['weights'][f'B{seed}']
        ref = freeze['models'][f'pair_s{seed}']
        require(model['seed']==seed and model['threshold']==freeze['thresholds'][f'B{seed}']
                and model['reference']==ref['pretrained_sha256']
                and model['projection']==ref['B']['checkpoint_sha256'], 'weights')
    capture = read(src/'capture.json')
    require(capture['manifest']==run['manifest'] and not run['code']['dirty']
            and run['settings']['dev']==dev, 'provenance')
    rows = read(OUT/(prefix+'rows.json'))
    targets = read(src/'manifest.json')
    ids = {row['id'] for row in rows}
    sites = sorted({row['site'] for row in rows})
    require(len(rows)==len(ids)==16*len(sites)==len(targets) and len(sites)>1, 'balanced sites')
    if not dev:
        pool, spec = sources()
        require(set(sites)<=set(pool), 'unknown source')
        require(not {t['base']['sha256'] for t in targets} &
                {t['base']['sha256'] for t in read(old.OUT/'manifest.json')}, 'shared screenshot')
        for s in sites:
            require(spec['sha256'][s]==capture['sources'][s]['archive'], 'snapshot')
    for s in sites:
        group = [r for r in targets if r['site']==s]
        require(len({r['selector_index'] for r in group})==2, 'two prices')
        for i in (1,2):
            part = [r for r in group if r['element']==i]
            require(len(part)==8 and len({r['base']['sha256'] for r in part})==1 and
                    len({r['selector_index'] for r in part})==1, 'price identity')
            require({(r['dx'],r['dy']) for r in part}==
                    {(k*a,k*b) for k in (-12,-4,4,12) for a,b in [(0,1),(1,0)]}, 'offsets')
        require(Counter((r['dx'],r['dy'],r['digits']) for r in group)==
                Counter((k*a,k*b,n) for k in (-12,-4,4,12) for a,b in [(0,1),(1,0)]
                        for n in (1,3)), 'balance')
    for row,t in zip(rows, targets, strict=True):
        require(all(row[f]==t[f] for f in ('id','site','dx','dy','digits')), 'pairing')
        for view in ('base',)+VIEWS:
            require(row[view]=={k:t[view][k] for k in old.FIELDS} and t[view]['seen']
                    and t[view]['n']==1, 'geometry')
        for a,b in [('base','shift'),('edit','both')]:
            for fld in ('block','line'):
                x,y,w,h = row[a][fld]
                require(max(abs(p-q) for p,q in zip(row[b][fld], (x+row['dx'],y+row['dy'],w,h)))<.02,'delta')
        for predictions, expected in [(row['pred'], METHODS), (row['jpeg'], {} if dev else dict(
                geo=1, compact=1, screen=1))]:
            require({k:len(v) for k,v in predictions.items()}==expected, 'seeds')
            for m,seq in predictions.items():
                for p in seq:
                    require(set(p)==set(VIEWS), 'views')
                    for box in p.values():
                        require(box is None or ((len(box)==4 or m=='plain' and len(box)==5 and box[4]!=3)
                                and all(math.isfinite(z) for z in box)), 'one box')
        for k in VIEWS:
            rule = row['rule'][k]
            screen = row['pred']['screen'][0][k]
            require(rule in (None,'grid','pitch','line') and (rule is None)==(screen is None)
                    ==(row['vector'][k] is None), 'rule')
            if rule=='line':
                require(screen==row['pred']['compact'][0][k], 'fallback')
            for m in ['revised','fusion','compact']:
                require(all((p[k] is None)==(screen is None) for p in row['pred'][m]), 'gate')
            for p in row['pred']['fusion']:
                if rule!='line' or screen[2]>2*screen[3]:
                    require(p[k]==screen, 'unchanged')
                elif p[k]!=screen:
                    require(all(abs(p[k][i]+p[k][i+2]/2-screen[i]-screen[i+2]/2)<1e-6
                                for i in (0,1)), 'fixed centre')
    return rows, sites


def compare(by_site, left, right, key):
    delta = [old.pct(s[left], key)-old.pct(s[right], key) for s in by_site.values()]
    drop = [mean(delta[:i]+delta[i+1:]) for i in range(len(delta))]
    return dict(points=mean(delta), wins=sum(v>0 for v in delta), ties=delta.count(0),
                losses=sum(v<0 for v in delta), omit=[min(drop), max(drop)], differences=delta)


def compute(dev=False):
    rows, sites = validate(dev)
    def all_methods(group):
        return {m:old.counts(group,m) for m in METHODS}
    by_site = {s:all_methods([r for r in rows if r['site']==s]) for s in sites}
    comparisons = {(a+'-'+b):{key:compare(by_site,a,b,key) for key in KEYS}
                   for a,b in [('screen','geo'),('screen','compact'),('screen','revised'),
                               ('fusion','screen'),('fusion','hybrid'),('compact','tight')]}
    errors = {}
    for k in ('shift','both'):
        def error(r):
            v = r['vector'][k]
            return max(abs(v[0]-r['dx']),abs(v[1]-r['dy'])) if v else math.inf
        errors[k] = {str(t):sum(r['vector']['edit'] is None and error(r)<=t for r in rows)
                     for t in (0,1)}
    stress = {}
    subsets = {}
    if not dev:
        variants = [dict(r, pred=r['jpeg']) for r in rows]
        stress = {m:old.counts(variants,m) for m in rows[0]['jpeg']}
        groups = sources()[1]['groups']
        sets = dict(groups, initial=list(read(DESIGN/'sites.first.json')), extra=sources()[1]['extra'])
        subsets = {s:all_methods([r for r in rows if r['site'] in ids]) for s,ids in sets.items()}
    return dict(overall=all_methods(rows), by_site=by_site, paired=comparisons, vector=errors,
                previous=old.diagnostics(rows), jpeg=stress, subsets=subsets,
                rules=dict(Counter(r['rule']['shift'] or 'silent' for r in rows)),
                repeats={m:[old.counts(rows,m,i) for i in range(n)] for m,n in METHODS.items() if n>1},
                frames=len({r['base']['sha256'] for r in read((old.OUT if dev else OUT)/'manifest.json')}))


def table(stats):
    for m in METHODS:
        yield [LABELS[m]]+[f"{old.pct(stats['overall'][m],k):.2f}".replace('.',',') for k in KEYS]


def verify(tex):
    dev = compute(True)
    stats = compute()
    require(dev==read(OUT/'dev_summary.json') and stats==read(OUT/'summary.json'), 'summaries')
    for row in table(stats):
        require(tex.splitlines().count(' & '.join(row)+' '+chr(92)*2)==1,'article table '+row[0])
    return stats


if __name__=='__main__':
    if '--check' in sys.argv:
        stats = verify((ROOT/'article.tex').read_text(encoding='utf-8'))
    else:
        dev = '--dev' in sys.argv
        stats = compute(dev)
        (OUT/('dev_summary.json' if dev else 'summary.json')).write_text(
            json.dumps(stats,ensure_ascii=False,indent=2)+'\n', encoding='utf-8')
    for row in table(stats):
        print('| '+' | '.join(row)+' |')
