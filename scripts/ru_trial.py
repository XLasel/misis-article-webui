"""Replay private image pairs. Public results use coordinates, never page snapshots."""
import copy
import subprocess
from pathlib import Path
import price_trial as pt
from reference_input import require, sha, rgb, dump
from price_score import read, ROOT
from ru_methods import motion, geometry, transfer, select, SCALE
from run_reference import code_identity, environment, now
import cv2
import torch
import numpy as np

OUT=ROOT/'results/ru-pages'
DATA=ROOT/'reports/sites/data'
WORK=DATA.parent/'predictions'
VIEWS=('edit','shift','both')


def start():
    code=code_identity()
    require(not code['dirty'],'Commit code, settings and manifest before evaluating')
    capture=read(OUT/'capture.json')
    require(sha(OUT/'manifest.json')==capture['manifest'],'Different manifest')
    freeze=read(pt.OUT/'freeze.json')
    meta=dict(started=now(),code=code,environment=environment(),manifest=capture['manifest'],
        protocol=sha(ROOT/'experiments/ru-pages/README.md'),freeze=sha(pt.OUT/'freeze.json'),
        capture=sha(OUT/'capture.json'),method=sha(ROOT/'scripts/ru_methods.py'),
        settings=dict(conf=.001,iou=.7,max_det=300,threads=4,device='cpu',precision='float32',
                      screen=[1280,800],edge_min=3,rank=[.75,.25],scale=SCALE,low=.03),weights={})
    meta['environment'].update(cpu=subprocess.getoutput('sysctl -n machdep.cpu.brand_string'),
                               numpy=np.__version__,opencv=cv2.__version__)
    manifest=read(OUT/'manifest.json')
    for row in manifest:
        for k in ('base',)+VIEWS:
            require(sha(DATA/f"{row['id']}_{k}.png")==row[k]['sha256'],'Changed input')
    return meta,freeze,manifest


def model(seed,freeze):
    torch.manual_seed(seed)
    info=freeze['models'][f'pair_s{seed}']
    model,h=pt.run.load('pair',seed)
    require(h==info['pretrained_sha256'],'Incorrect reference')
    net=model.model.float().eval().requires_grad_(False)
    path=pt.WORK/'fit'/f'B{seed}.pt'
    require(sha(path)==info['B']['checkpoint_sha256'],'Changed B projection')
    layers=copy.deepcopy(pt.projections(net.model[-1]))
    layers.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
    require(pt.digest(layers)==info['B']['final'],'Changed projection digest')
    return net,layers,dict(seed=seed,reference=h,projection=sha(path),threshold=freeze['thresholds'][f'B{seed}'])


def inputs(pid):
    before=rgb(DATA/f'{pid}_base.png')
    frames=[rgb(DATA/f'{pid}_{k}.png') for k in VIEWS]
    require(all(a.shape==(800,1280,3) for a in [before]+frames),'Invalid viewport')
    return before,frames


def trial():
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.use_deterministic_algorithms(True)
    meta,freeze,manifest=start()
    WORK.mkdir(exist_ok=True)
    records=[]
    for row in manifest:
        before,frames=inputs(row['id'])
        pred=dict(geo=[{}],dom=[{}],plain=[],gate=[],hybrid=[])
        for k,frame in zip(VIEWS,frames):
            obs=motion(before,frame)
            pred['geo'][0][k]=geometry(obs)
            pred['dom'][0][k]=transfer(obs,row['base']['block'])
        records.append(dict(id=row['id'],site=row['site'],dx=row['dx'],dy=row['dy'],digits=row['digits'],
          **{k:{field:row[k][field] for field in ('ink','line','block')} for k in ('base',)+VIEWS},pred=pred))
    for seed in range(3):
        net,layers,info=model(seed,freeze)
        checkpoint=WORK/f'B{seed}.json'
        receipt=WORK/f'B{seed}_receipt.json'
        hidden=dict(commit=meta['code']['commit'],manifest=meta['manifest'],settings=meta['settings'],weights=info)
        if receipt.exists():
            saved=read(receipt)
            require(saved['record']==hidden and sha(checkpoint)==saved['hash'],'Different earlier inference')
            raw=read(checkpoint)
        else:
            raw={}
            for n,row in enumerate(records):
                pid=row['id']
                before,frames=inputs(pid)
                feat=pt.extract(net,torch.cat([pt.input_pair(before,f) for f in frames]))
                raw[pid]=pt.infer(net.model[-1],layers,feat,1280,800)
                if (n+1)%32==0:print(now(),seed,n+1,flush=True)
            dump(checkpoint,raw)
            dump(receipt,dict(record=hidden,hash=sha(checkpoint)))
        for row in records:
            pred=row['pred']
            for name in ('plain','gate','hybrid'):pred[name].append({})
            for k,boxes in zip(VIEWS,raw[row['id']]):
                answers=select(boxes,info['threshold'],pred['geo'][0][k])
                for name,box in zip(('plain','gate','hybrid'),answers):
                    pred[name][-1][k]=box
        meta['weights'][f'B{seed}']=dict(**info,raw=sha(checkpoint))
        print(now(),'completed',seed,flush=True)
    dump(OUT/'rows.json',records)
    meta.update(finished=now(),rows=sha(OUT/'rows.json'))
    dump(OUT/'run.json',meta)


if __name__=='__main__':trial()
