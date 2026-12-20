"""Post-hoc feasibility certificates. Labels only. Never used for prediction."""
from collections import Counter
import json
import sys
from fractions import Fraction

if __package__:
    from . import ru_score as score
else:
    import ru_score as score

OUT = score.ROOT/'results/screen-only'


def between(small, large, t):
    return [p+(q-p)*t for p,q in zip(small,large)]


def certificate(boxes, threshold):
    """The bound is a veto, not a converse. A verified witness proves feasibility."""
    rects = [[Fraction(x) for x in box] for box in boxes]
    small, *_, large = sorted(rects, key=score.area)
    a, b = score.area(small), score.area(large)
    if a < b*threshold**2:
        return {'result':'excluded'}
    # Bisection brackets the geometric mean of the areas. Rational coordinates
    # permit exact IoU comparisons even for a witness very close to a threshold.
    low, high = 0, 1 << 32
    while low+1 < high:
        m = (low+high)//2
        if score.area(between(small,large,Fraction(m,1<<32)))**2 < a*b:
            low = m
        else:
            high = m
    for i in [low, high]:
        p = between(small,large,Fraction(i,1<<32))
        least = min(score.iou(p,r) for r in rects)
        if least>=threshold:
            return dict(result='witness', numerator=i, least_iou=float(least))
    return {'result':'unresolved'}


def compute():
    report = {}
    for src in (score.OUT, OUT):
        prices = {}
        for row in score.read(src/'manifest.json'):
            k = f"{row['site']}/{row['element']}"
            # All three targets translate together on clean shifts. Remove translation.
            boxes = [[x-row['dx'],y-row['dy'],w,h]
                     for x,y,w,h in [row['shift'][name] for name in score.FIELDS]]
            if k in prices:
                score.require(prices[k]==boxes, 'shape changed between offsets')
            prices[k] = boxes
        report[src.name] = {}
        for t in (50,75):
            details = {k:certificate(v,Fraction(t,100)) for k,v in prices.items()}
            report[src.name][str(t)] = dict(
                counts=dict(Counter(v['result'] for v in details.values())), details=details)
    return report


if __name__=='__main__':
    data = compute()
    path = OUT/'compatibility.json'
    if '--check' in sys.argv:
        score.require(data==score.read(path),'certificates')
    else:
        path.write_text(json.dumps(data,indent=2)+'\n', encoding='utf-8')
    for src, table in data.items():
        print(src, {t:v['counts'] for t,v in table.items()})
