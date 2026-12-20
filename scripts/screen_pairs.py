"""Exploratory paired site bootstrap by integer convolution, no Monte Carlo."""
from collections import Counter
import json
import sys
if __package__:
    from . import screen_score as s
else:
    import screen_score as s


def interval(differences, denominator):
    """Equally weighted resampling of n sites n times with replacement."""
    hist = Counter(differences)
    n = len(differences)
    totals = Counter({0:1})
    for _ in range(n):
        tmp = Counter()
        for a,p in totals.items():
            for b,q in hist.items():
                tmp[a+b] += p*q
        totals = tmp
    assert sum(totals.values())==n**n
    def quantile(numerator):
        c = 0
        for k in sorted(totals):
            c += totals[k]
            if 40*c>=numerator*n**n:
                return round(100*k/(denominator*n),6)
    return [quantile(1),quantile(39)]


def compute():
    rows, sites = s.validate()
    data = {}
    for a,b,target in [('screen','geo','block'),('fusion','screen','block'),
                       ('screen','revised','block'),('compact','tight','line')]:
        changes = {}
        for site in sites:
            tally = Counter(modified=0, won=0, lost=0)
            for r in rows:
                if r['site']!=site:
                    continue
                def outcome(method,seed):
                    p = r['pred'][method][seed%s.METHODS[method]]
                    return (p['shift'],p['edit'] is None and s.old.iou(p['shift'],r['shift'][target])>=.5)
                for i in range(s.METHODS[a]):
                    x, new = outcome(a,i)
                    y, old = outcome(b,i)
                    tally.update(modified=int(x!=y),won=int(new and not old),lost=int(old and not new))
            changes[site] = dict(tally)
        delta = [v['won']-v['lost'] for v in changes.values()]
        total = {k:sum(v[k] for v in changes.values()) for k in ('modified','won','lost')}
        data[a+'-'+b] = dict(target=target, by_site=changes, totals=total,
                            interval=interval(delta,16*s.METHODS[a]))
    return data


if __name__=='__main__':
    data=compute()
    path=s.OUT/'pairs.json'
    if '--check' in sys.argv:
        s.require(s.read(path)==data,'bootstrap')
    else:
        path.write_text(json.dumps(data,indent=2)+'\n')
    for k,v in data.items():
        print(k, v['totals'], v['interval'])
