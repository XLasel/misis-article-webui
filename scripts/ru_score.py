"""Recompute single-box checks from coordinates, standard library only."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results/ru-pages'
PROTOCOL = ROOT/'experiments/ru-pages'
FIELDS = ('ink','line','block')
METHODS = {'plain':3,'gate':3,'hybrid':3,'geo':1,'dom':1}
LABELS = {'plain':'Б, пороги Price288','gate':'Б, отбор по уверенности',
          'hybrid':'Гибрид','geo':'Геометрия','dom':'Перенос по исходному DOM'}


def require(test,reason):
    if not test: raise ValueError(reason)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def iou(pred,ref):
    if not pred or len(pred)!=4: return 0.
    x,y,w,h=pred
    l,t,u,v=ref
    common=max(0,min(x+w,l+u)-max(x,l))*max(0,min(y+h,t+v)-max(y,t))
    return common/(w*h+u*v-common) if common>0 else 0.


def area(box):
    return box[2]*box[3]


def excluded(a,b,threshold):
    # Sufficient incompatibility by area. No assumption of nesting.
    return min(area(a),area(b)) < threshold**2*max(area(a),area(b))


def validate():
    run=read(OUT/'run.json')
    for key,path in [('protocol',PROTOCOL/'README.md'),('manifest',OUT/'manifest.json'),
        ('capture',OUT/'capture.json'),('rows',OUT/'rows.json'),('method',ROOT/'scripts/ru_methods.py'),
        ('freeze',ROOT/'results/price288/freeze.json')]:
        require(sha(path)==run[key],key+' hash')
    freeze=read(ROOT/'results/price288/freeze.json')
    for index in range(3):
        model=run['weights'][f'B{index}']
        ref=freeze['models'][f'pair_s{index}']
        require(model['seed']==index and model['threshold']==freeze['thresholds'][f'B{index}']
            and model['reference']==ref['pretrained_sha256']
            and model['projection']==ref['B']['checkpoint_sha256'],'weights or cut')
    capture=read(OUT/'capture.json')
    require(capture['manifest']==run['manifest'] and not run['code']['dirty'],'capture or run config')
    rows=read(OUT/'rows.json')
    targets=read(OUT/'manifest.json')
    require(len(rows)==len(targets)==len({r['id'] for r in rows})==176,'scenarios')
    sites=sorted(set(r['site'] for r in rows))
    require(len(sites)==11 and set(read(PROTOCOL/'sites.json'))-set(sites)=={'thermal'},'domains')
    for site in sites:
        subset=[r for r in targets if r['site']==site]
        require(len(subset)==16 and len({r['selector_index'] for r in subset})==2,'per-site targets')
        require(Counter((r['dx'],r['dy'],r['digits']) for r in subset)==Counter(
            (v if h else 0,0 if h else v,n) for h in [0,1] for v in [-12,-4,4,12] for n in [1,3]),'balance')
    for row,t in zip(rows,targets):
        require(all(row[f]==t[f] for f in ('id','site','dx','dy','digits')),'pairing')
        for view in ('base','shift','edit','both'):
            require(row[view]=={k:t[view][k] for k in FIELDS},'geometry')
        for a,b in [('base','shift'),('edit','both')]:
            for fld in ('block','line'):
                x,y,w,h=row[a][fld]
                require(max(abs(p-q) for p,q in zip(row[b][fld],(x+row['dx'],y+row['dy'],w,h)))<.02,'delta')
        require({m:len(s) for m,s in row['pred'].items()}==METHODS,'repeats')
        for m,outputs in row['pred'].items():
            for answer in outputs:
                require(set(answer)=={'edit','both','shift'},'views')
                for k,box in answer.items():
                    require(box is None or (len(box)==4 or len(box)==5 and box[4]!=3),'one proposal')
                    if m in ('dom','hybrid'):
                        require((box is None)==(row['pred']['geo'][0][k] is None),'shared gate')
                    if m=='dom' and box:
                        require(box[2:]==row['base']['block'][2:],'uses original size')
    return rows,sites


def counts(rows,m,seed=None):
    results=Counter()
    for r in rows:
        predictions=r['pred'][m]
        for p in (predictions if seed is None else [predictions[seed]]):
            results['n']+=1
            results['alerts']+=int(p['edit'] is not None)
            for view in ('shift','both'):
                results[view+'_outputs']+=int(p[view] is not None)
                for f in FIELDS:
                    value=iou(p[view],r[view][f])
                    for threshold in (50,75):
                        results[f'{view}_{f}_{threshold}']+=int(p['edit'] is None and value>=threshold/100)
    return dict(results)


def diagnostics(rows):
    results=Counter()
    for r in rows:
        p=r['pred']['dom'][0]
        ref=r['base']['block']
        for view in ('shift','both'):
            for field in ('line','ink'):
                for cutoff in (50,75):
                    results[f'{view}_{field}_excluded_{cutoff}']+=int(excluded(r[view][field],r[view]['block'],cutoff/100))
            for cutoff in (50,75):
                same=iou(ref,r[view]['block'])>=cutoff/100
                results[f'{view}_static_hits_{cutoff}']+=int(same)
                results[f'{view}_static_success_{cutoff}']+=int(same and p[view] is not None and p['edit'] is None)
            for tol in (0,1):
                exact=p[view] is not None and max(abs(p[view][j]-ref[j]-r[key])
                     for j,key in enumerate(('dx','dy')))<=tol
                results[f'{view}_error_le_{tol}']+=int(exact)
                results[f'{view}_success_le_{tol}']+=int(exact and p['edit'] is None)
    return dict(results)


def pct(counts,key):
    return 100*counts[key]/counts['n']


def compute():
    rows,sites=validate()
    overall={m:counts(rows,m) for m in METHODS}
    bysite={s:{m:counts([r for r in rows if r['site']==s],m) for m in METHODS} for s in sites}
    changes={}
    for left,right in [('hybrid','geo'),('hybrid','gate'),('dom','geo'),('dom','hybrid')]:
        for f in FIELDS:
            key='shift_'+f+'_50'
            diffs=[pct(t[left],key)-pct(t[right],key) for t in bysite.values()]
            omit=[mean(diffs[:i]+diffs[i+1:]) for i in range(len(diffs))]
            changes[f'{left}-{right}_{f}']=dict(percentage_points=mean(diffs),
                wins=sum(d>0 for d in diffs),ties=diffs.count(0),losses=sum(d<0 for d in diffs),
                leave_one_site_out=[min(omit),max(omit)])
    return dict(overall=overall,by_site=bysite,sensitivity=changes,diagnostic=diagnostics(rows),
        repeats={m:[counts(rows,m,j) for j in range(k)] for m,k in METHODS.items() if k>1},
        by_distance={str(d):{m:counts([r for r in rows if abs(r['dx']+r['dy'])==d],m)
                     for m in METHODS} for d in (4,12)})


def table(stats):
    for m,c in stats['overall'].items():
        yield [LABELS[m]]+[f'{pct(c,k):.2f}'.replace('.',',') for k in
            ('shift_ink_50','shift_line_50','shift_block_50','both_block_50','shift_block_75','alerts')]


def verify(tex):
    stats=compute()
    require(stats==read(OUT/'summary.json'),'summary')
    for row in table(stats):
        require(tex.splitlines().count(' & '.join(row)+' '+chr(92)*2)==1,'article table '+row[0])
    return stats


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    if parser.parse_args().check:
        res=verify((ROOT/'article.tex').read_text(encoding='utf-8'))
    else:
        res=compute()
        (OUT/'summary.json').write_text(json.dumps(res,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    for row in table(res):print('| '+' | '.join(row)+' |')
