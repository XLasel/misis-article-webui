"""Matched Price288 adaptation. Run fit, freeze tracked receipts, then run test once."""
import argparse
import copy
import csv
import hashlib
import random
import subprocess
from pathlib import Path
from types import SimpleNamespace

import run_reference as run
from run_reference import torch, np, cv2
from reference_input import pack, rgb, dump
from price_score import ROOT, OUT, read, sha, pages, require, thresholds, counts, dump_scores, load_scores
from score_reference import training, confidence
from shift_baseline import detect as movement
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.nms import non_max_suppression

WORK = ROOT/'reports/price288'
DATA = WORK/'data'
CFG = dict(epochs=8, pages_per_step=8, lr=.003, weight_decay=.01, optimizer='AdamW',
           box=7.5, cls=.5, dfl=1.5, conf=.001, iou=.70, max_det=300, channels=7,
           device='cpu', precision='float32', augment=False, threads=4, val_alert_budget=2)
SEEDS = range(3)


def validate():
    generation = read(OUT/'generation.json')
    require(sha(DATA/'manifest.json') == sha(OUT/'manifest.json') == generation['manifest_sha256'] and
            sha(ROOT/'scripts/price_pages.py') == generation['script_sha256'], 'Dataset identity')
    rows = pages(read(DATA/'manifest.json'))
    earlier = set()
    for v in ('2.1','2.2'):
        with (ROOT/f'data/manifests/webui-v{v}.files.csv').open() as f:
            earlier.update(x['sha256'] for x in csv.DictReader(f))
    for f in ('paired/benchmark', 'price-equivalence'):
        for r in read(ROOT/'results'/f/'manifest.json'):
            earlier.update(r['sha256'].values())
    for i,r in rows.items():
        require((r['width'],r['height'])==(960,640), 'Unregistered input size')
        for k,h in r['sha256'].items():
            require(h not in earlier and h==sha(DATA/f'{i}_{k}.png'), 'Overlapping or altered file')
    return rows


def projections(d):
    require(not d.end2end and not d.xyxy and d.reg_max==1 and d.nc==9, 'Expected one-to-many inference')
    layers = torch.nn.ModuleList([h[-1] for branch in [d.cv2,d.cv3] for h in branch])
    require(len(layers)==6 and all(l.kernel_size==(1,1) for l in layers), 'Unexpected topology')
    return layers


def input_pair(ref, frame):
    x = pack(frame,ref,'pair')
    return torch.from_numpy(x.transpose(2,0,1).copy()).float().div_(255).unsqueeze(0)


def heads(layers, features):
    y = [op(x).flatten(2) for op,x in zip(layers,features)]
    return dict(boxes=torch.cat(y[:3],2), scores=torch.cat(y[3:],2), feats=features[:3])


@torch.no_grad()
def extract(net, batch):
    """Cache inputs of exactly the six trainable output layers, without changing BatchNorm."""
    layers = projections(net.model[-1])
    features = [None]*len(layers)
    def capture(i):
        def hook(layer, args):
            features[i] = args[0]
        return hook
    hooks = [l.register_forward_pre_hook(capture(i)) for i,l in enumerate(layers)]
    try:
        direct = net(batch)[0]
    finally:
        for hook in hooks:
            hook.remove()
    cached = net.model[-1]._inference(heads(layers,features))
    torch.testing.assert_close(cached,direct,rtol=1e-5,atol=1e-4)
    return features


def xywh(row):
    x,y,w,h = row['bbox']
    return [(x+w/2)/row['width'],(y+h/2)/row['height'],w/row['width'],h/row['height']]


def collect(net, rows):
    cache = {}
    for i in rows:
        base = rgb(DATA/f'{i}_base.png')
        frames = [base,rgb(DATA/f'{i}_edit.png'),rgb(DATA/f'{i}_shift.png')]
        cache[i] = extract(net,torch.cat([input_pair(base,f) for f in frames]))
    return cache


def digest(layers):
    h = hashlib.sha256()
    for k,v in sorted(layers.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().numpy().tobytes())
    return h.hexdigest()


def fit(net, rows, cache, arm, seed):
    layers = copy.deepcopy(projections(net.model[-1])).requires_grad_(True)
    init = digest(layers)
    net.args = SimpleNamespace(**CFG)
    criterion = v8DetectionLoss(net)
    opt = torch.optim.AdamW(layers.parameters(),lr=CFG['lr'],weight_decay=CFG['weight_decay'])
    rng = random.Random(seed)
    losses = []
    bs = CFG['pages_per_step']
    ctrl = {'A':0,'B':1}[arm]
    for epoch in range(CFG['epochs']):
        ids = sorted(rows)
        rng.shuffle(ids)
        loss_sum = 0.
        for start in range(0,len(ids),bs):
            keys = ids[start:start+bs]
            require(len(keys)==bs,'Incomplete batch')
            # Positive frames first. The same 8 pages with the assigned control follow.
            features = [torch.stack([cache[i][l][j] for j in (2,ctrl) for i in keys]) for l in range(6)]
            batch = dict(batch_idx=torch.arange(bs), cls=torch.full((bs,1),2.),
                         bboxes=torch.tensor([xywh(rows[i]) for i in keys],dtype=torch.float32))
            opt.zero_grad(set_to_none=True)
            loss = criterion(heads(layers,features),batch)[0].sum()
            require(torch.isfinite(loss).item(),'Nonfinite loss')
            loss.backward()
            opt.step()
            loss_sum += float(loss.detach())
        losses.append(round(loss_sum/(len(ids)//bs),6))
        print(arm,seed,epoch+1,losses[-1],flush=True)
    require(digest(layers)!=init, 'No update')
    return layers.eval().requires_grad_(False),dict(initial=init, final=digest(layers), loss=losses,
            parameters=sum(p.numel() for p in layers.parameters()), steps=CFG['epochs']*len(rows)//bs)


@torch.no_grad()
def infer(d,layers,features,width,height):
    pred = d._inference(heads(layers,features))
    groups = non_max_suppression(pred,CFG['conf'],CFG['iou'],max_det=CFG['max_det'],nc=9)
    boxes = []
    for group in groups:
        group[:,0:4:2].clamp_(0,width)
        group[:,1:4:2].clamp_(0,height)
        boxes.append([[int(c)+1,float(s),*xy] for *xy,s,c in group.tolist()])
    return boxes


def scores(row, boxes):
    # A raw regressor can yield nonpositive extents after NMS. Keep every
    # confidence on the control. A non-rectangle can never localize the target.
    from math import isfinite
    for group in boxes:
        for cls,score,x,y,u,v in group:
            require(cls in range(1,10) and .001 <= score <= 1 and
                    all(isfinite(a) for a in (x,y,u,v)) and
                    0<=x<=row['width'] and 0<=u<=row['width'] and
                    0<=y<=row['height'] and 0<=v<=row['height'], 'Bad detection values')
    edit = boxes[0]
    shift,both = [[b for b in group if b[4]>b[2] and b[5]>b[3]] for group in boxes[1:]]
    return dict(alert=max((b[1] for b in edit),default=0.),hit=confidence(shift,row['bbox']),
                text=confidence(shift,row['text_bbox']),joint=confidence(both,row['bbox']),
                joint_text=confidence(both,row['text_bbox']))


def measure(net, rows, variants, control):
    raw = {m:{} for m in variants}
    if control:
        raw['movement'] = {}
    summary = {m:{} for m in raw}
    for i,row in rows.items():
        base = rgb(DATA/f'{i}_base.png')
        frames = [rgb(DATA/f'{i}_{k}.png') for k in ('edit','shift','both')]
        features = extract(net,torch.cat([input_pair(base,f) for f in frames]))
        if control:
            raw['movement'][i] = [[[3,1.,*b] for b in movement(base,f)] for f in frames]
        for m,layers in variants.items():
            raw[m][i] = infer(net.model[-1],layers,features,row['width'],row['height'])
        for m in raw:
            summary[m][i] = scores(row,raw[m][i])
    return raw, summary


def trial(stage):
    torch.set_num_threads(CFG['threads'])
    cv2.setNumThreads(1)
    torch.use_deterministic_algorithms(True)
    code = run.code_identity()
    env = run.environment()
    env.update(numpy=np.__version__,opencv=cv2.__version__,torch_threads=torch.get_num_threads())
    if env['platform'].startswith('macOS'):
        env['cpu'] = subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'],text=True).strip()
    require(not code['dirty'] and code['commit'] and env['ultralytics']=='8.4.207','Require clean reference code')
    meta = dict(started=run.now(),code=code,environment=env,settings=CFG,stage=stage,
                manifest_sha256=sha(DATA/'manifest.json'),script_sha256=sha(Path(__file__)),
                scorer_sha256=sha(ROOT/'scripts/price_score.py'),
                protocol_sha256=sha(ROOT/'experiments/price288/README.md'),models={})
    meta['dependencies'] = {name:sha(ROOT/'scripts'/name) for name in
                            ('run_reference.py','reference_input.py','score_val_geometry.py',
                             'score_reference.py','shift_baseline.py')}
    rows = validate()
    subset = lambda split: {i:r for i,r in rows.items() if r['split']==split}
    test = stage=='test'
    split = 'test' if test else 'val'
    models = training()
    if test:
        seal = read(OUT/'freeze.json')
        require(sha(OUT/'val.csv')==seal['val_sha256'] and sha(OUT/'manifest.json')==meta['manifest_sha256'],
                'Changed validation or manifest')
        if meta['script_sha256'] != seal['script_sha256']:
            # The first attempt stopped on a geometry guard before writing any
            # predictions. Accept only the reviewed scorer repair for that run.
            repair = read(OUT/'recovery.json')
            require(sha(OUT/'freeze.json')==repair['freeze_sha256'] and
                    repair['original']==seal['script_sha256'] and
                    repair['repaired']==meta['script_sha256'], 'Runner mismatch')
            meta['recovery_sha256'] = sha(OUT/'recovery.json')
            replayed = {}
            for file,digest_raw in seal['raw_sha256'].items():
                pp = WORK/'fit'/file
                require(sha(pp)==digest_raw,'Validation outputs')
                for m,obs in read(pp).items():
                    replayed[m] = {i:scores(rows[i],boxes) for i,boxes in obs.items()}
            require(replayed==load_scores(OUT/'val.csv',rows,'val'), 'Repair changed validation scores')
        for key in ('dependencies','manifest_sha256','scorer_sha256','settings','protocol_sha256','environment'):
            require(meta[key]==seal[key],f'Configuration changed: {key}')
        val = load_scores(OUT/'val.csv', rows, 'val')
        cuts = thresholds(val)
        require(seal['stage']=='fit' and seal['thresholds']==cuts and not seal['code']['dirty']
                and seal['validation']=={m:counts(x,cuts[m]) for m,x in val.items()}, 'Invalid freeze')
        for s in SEEDS:
            label = f'pair_s{s}'
            info = seal['models'][label]
            require(info['pretrained_sha256']==models[label]['weights_sha256']==sha(
                ROOT/'runs/reference'/label/'weights/best.pt'), 'Original weights')
            for arm in 'AB':
                checkpoint = WORK/'fit'/f'{arm}{s}.pt'
                require(sha(checkpoint)==info[arm]['checkpoint_sha256'], 'Frozen checkpoint')
        require(not (OUT/'run.json').exists() and not (OUT/'test.csv').exists(), 'Test already published')
        meta['freeze_sha256'] = sha(OUT/'freeze.json')
        meta['thresholds'] = seal['thresholds']
    folder = WORK/stage
    folder.mkdir(exist_ok=True)
    require(not (folder/'complete.json').exists(), 'Completed run already exists')
    summary = {}
    if test:
        marker = folder/'test-started.json'
        if 'recovery_sha256' in meta:
            require(list(folder.iterdir())==[marker] and marker.read_text()==meta['freeze_sha256'],
                    'Unexpected previous output')
            marker = folder/'recovery-started.txt'
        with marker.open('x') as start:
            start.write(meta['freeze_sha256'])
    for seed in SEEDS:
        name = f'pair_s{seed}'
        torch.manual_seed(seed)
        model,h = run.load('pair',seed)
        require(h==models[name]['weights_sha256'],'Incorrect reference weights')
        net = model.model.float().eval().requires_grad_(False)
        variants = {'F'+str(seed):projections(net.model[-1])}
        info = dict(seed=seed,pretrained_sha256=h,ref_train_commit=run.TRAIN_REV)
        if not test:
            cache = collect(net,subset('train'))
        for arm in 'AB':
            label = arm+str(seed)
            checkpoint = WORK/'fit'/f'{label}.pt'
            if not test:
                layers, details = fit(net,subset('train'),cache,arm,seed)
                torch.save(layers.state_dict(),checkpoint)
                details['checkpoint_sha256'] = sha(checkpoint)
            else:
                details = seal['models'][name][arm]
                require(sha(checkpoint)==details['checkpoint_sha256'],'Changed weights')
                layers = copy.deepcopy(projections(net.model[-1]))
                layers.load_state_dict(torch.load(checkpoint,weights_only=True,map_location='cpu'))
                require(digest(layers)==details['final'],'Incorrect checkpoint')
            info[arm] = details
            variants[label] = layers
        require(info['A']['initial']==info['B']['initial']==digest(projections(net.model[-1])),
                'Changed starting model')
        if not test:
            del cache
        else:
            require(info==seal['models'][name],'Model identity')
        raw, compact = measure(net,subset(split),variants,seed==0)
        dump(folder/(name+'.json'),raw)
        summary.update(compact)
        meta['models'][name] = info
        print(stage,name,'finished',flush=True)
    dump_scores(folder/(split+'.csv'),summary)
    meta[split+'_sha256'] = sha(folder/(split+'.csv'))
    meta['raw_sha256'] = {p.name:sha(p) for p in sorted(folder.glob('pair_s*.json'))}
    if not test:
        meta['thresholds'] = cuts = thresholds(summary)
        meta['validation'] = {m:counts(x,cuts[m]) for m,x in summary.items()}
    meta['finished'] = run.now()
    dump(folder/'complete.json',meta)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('fit','test'))
    trial(parser.parse_args().stage)
