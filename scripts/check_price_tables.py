"""Recompute the Price288 paper claims from compact scores without training dependencies."""
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from price_score import OUT, read, require, sha, replay, load_scores, pages
from price_equivalence.verify import verify as equivalence
from score_val_geometry import iou


def decimal(x,n=2):
    return f'{x:.{n}f}'.replace('.',',')


def verify(tex):
    stats = replay()
    require(stats==read(OUT/'eval_price.json'),'Price288 summary')
    v = read(OUT/'freeze.json')
    r = read(OUT/'run.json')
    repair = read(OUT/'recovery.json')
    require(v['settings']==r['settings'] and v['models']==r['models'] and v['thresholds']==r['thresholds']
            and not v['code']['dirty'] and not r['code']['dirty'], 'Freeze not preserved')
    require(r['recovery_sha256']==sha(OUT/'recovery.json') and
            r['script_sha256']==repair['repaired']==sha(ROOT/'scripts/price_trial.py')
            and v['script_sha256']==repair['original'] and repair['freeze_sha256']==sha(OUT/'freeze.json'),
            'Recovery provenance')
    require(r['scorer_sha256']==v['scorer_sha256']==sha(ROOT/'scripts/price_score.py'),'Scoring changed')
    require(v['protocol_sha256']==sha(ROOT/'experiments/price288/README.md'),'Protocol changed')
    for s in '012':
        m = v['models']['pair_s'+s]
        require(m['seed']==int(s) and m['A']['initial']==m['B']['initial']
                and m['A']['steps']==m['B']['steps']==96 and m['A']['parameters']==m['B']['parameters']==2391,
                'Unmatched adaptation')
    stats1 = stats['selected']
    total = stats1['overall']
    for model, result in total.items():
        cut = v['thresholds'][model]
        if model=='movement':
            cells=['Корреляция контуров','—','—']
        else:
            require(v['validation'][model]['alerts']<=2,'Threshold budget')
            cells=[{'F':'Без адаптации','A':'А, копии','B':'Б, замены цены'}[model[0]],model[1],
                   'Свыше 1' if cut>1 else decimal(cut,4)]
        cells.extend(str(result[k]) for k in ('alerts','hits','success','text_success','both_success'))
        require(tex.splitlines().count(' & '.join(cells)+r' \\')==1,'Table error '+model)
    # Verify the interpretation of the threshold exceeding one.
    val = load_scores(OUT/'val.csv', pages(read(OUT/'manifest.json')), 'val')['A1']
    highest = max(x['hit'] for x in val.values())
    require(sum(x['alert']>=highest for x in val.values())>2 and v['thresholds']['A1']>1, 'No-output rule')
    def avg(mode,arm,key):
        data = stats[mode]['overall']
        return mean(100*data[arm+s][key]/data[arm+s]['n'] for s in '012')
    def check_claim(txt):
        require(txt in tex,'Missing numeric claim '+txt)
    for arm in 'AB':
        check_claim(decimal(avg('selected',arm,'success')))
        check_claim(decimal(avg('fixed_003',arm,'success')))
        check_claim(decimal(avg('fixed_003',arm,'alerts')))
    require(avg('fixed_003','A','hits')==avg('fixed_003','B','hits'),'Fixed threshold')
    check_claim(decimal(avg('fixed_003','B','hits')))
    check_claim(decimal(100*stats1['B_alert_rate']))
    check_claim(decimal(stats1['B_minus_A_pp']['success']))
    omit = stats1['leave_one_family_out_pp'].values()
    check_claim('от '+decimal(min(omit))+' до '+decimal(max(omit)))
    require(not stats1['meets_primary_criteria'] and
            all(total['A'+s]['success']<total['B'+s]['success'] for s in '012'),'Effect')
    require([stats1['by_padding'][g]['movement']['hits'] for g in ('tight','medium','wide')]==[48,0,0]
            and [stats1['by_digits'][d]['movement']['both_text_hits'] for d in ('1','3')]==[72,6],
            'Contour controls')
    ex=read(OUT/'example.json')
    row=next(x for x in read(OUT/'manifest.json') if x['id']==ex['id'])
    require(row['split']=='val' and row['dx']==24 and not row['dy'],'Validation illustration')
    for key,expect in [('B0',[.724,.607]),('movement',[.315,.675])]:
        pred=ex['top_shift'][key]
        require(pred[0]==3 and pred[1]>=v['thresholds'][key] and
                [round(iou(pred[2:], row[ref]),3) for ref in ('bbox','text_bbox')]==expect,'Reference figure')
    require(equivalence()<.5,'Geometric bound')
    check_claim('8640')
    check_claim('8800')
    ranks=read(ROOT/'results/val-ranked/eval_ranked.json')['by_model']
    wins=[sum(ranks['v2.2_s'+s][ref][metric]>ranks['v2.1_s'+s][ref][metric] for s in '012')
          for metric in ('clip50_95','map50_95') for ref in ('remainder','whole')]
    check_claim('Пар с преимуществом v2.2 & '+' & '.join(str(x)+' из 3' for x in wins))
    return 'Price288, validation freeze, 10 rows, geometry and ranks OK'


if __name__=='__main__':
    print(verify("".join((ROOT/"tests/fixtures"/name).read_text(encoding="utf-8")
                         for name in ("pr42-tables.tex", "pr43-tables.tex"))))
