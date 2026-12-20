"""Generate and fit a local defect evidence model. No downloaded data or models."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np
import PIL
import torch
from torch.nn import functional as F

from line_net import ROOT, OUT, WORK, WEIGHTS, architecture, tensor, sha
import line_net_synth as synth

sys.path.insert(0,str(ROOT/'src'))
from webui_anomaly.provenance import code_identity, environment, now

BATCH = 64
SETTINGS = dict(train=25600, val=2048, train_seed=15231, val_seed=94183, model_seed=269,
                epochs=12, batch=BATCH, peak_lr=.003, loss_weight=6., weight_decay=.01,
                optimizer='AdamW', schedule='one-cycle cosine', from_scratch=True,
                size=[synth.W,synth.H], channels=['clip','overlap'])


def save(path,obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')


@torch.no_grad()
def evaluate(net,x,y,device):
    net.eval()
    preds = []
    for batch in x.split(BATCH):
        logits = net(tensor(batch.to(device)))
        preds.append(logits.sigmoid().cpu().permute(0,2,3,1).numpy())
    masks = y.numpy().reshape(len(y),-1,2)>0
    fields = np.concatenate(preds).reshape(len(y),-1,2)
    result = {}
    for c,key in enumerate(SETTINGS['channels']):
        a = masks[:,:,c].any(axis=1)
        p = fields[:,:,c]
        loc = p.argmax(axis=1)
        hit = masks[np.arange(len(y)),loc,c]
        # An alert outside the damaged region counts as a false alert and a miss.
        candidates=[]
        for t in range(1,100):
            alerts = p.max(axis=1)>=t/100
            correct = int((alerts&hit).sum())
            total = int(alerts.sum())
            candidates.append(dict(cutoff=t/100, positive=int(a.sum()), correct=correct, alerts=total,
                                   false_on_negative=int((~a & alerts).sum()),
                                   f1=2.*correct/(total+int(a.sum()))))
        result[key] = max(candidates,key=lambda v:(v['f1'],v['cutoff']))
    result['mean_f1'] = np.mean([result[x]['f1'] for x in SETTINGS['channels']]).item()
    return result


def generate(args):
    manifest=dict(generator=sha(ROOT/'scripts/line_net_synth.py'), data={},
                  fonts={s:sha(args.fonts/(s+'.ttf')) for s in synth.FONTS+synth.HOLDOUT})
    pairs = []
    for split in ('train','val'):
        n = SETTINGS[split]
        seed = SETTINGS[split+'_seed']
        arrays=synth.generate(args.fonts,n,seed,split=='val')
        manifest['data'][split] = dict(n=n,seed=seed,holdout=(split=='val'),
            rgb_valid_sha256=hashlib.sha256(arrays[0]).hexdigest(),
            masks_sha256=hashlib.sha256(arrays[1]).hexdigest())
        pairs.extend(map(torch.from_numpy,arrays))
        print(now(), split, 'generated', flush=True)
    save(OUT/'manifest.json',manifest)
    return pairs


def main(args):
    state = code_identity()
    if state['dirty'] or not state['commit']:
        raise ValueError('Commit clean sources before training')
    started = time.monotonic()
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    OUT.mkdir(exist_ok=True,parents=True)
    WORK.mkdir(exist_ok=True,parents=True)
    info = dict(started=now(),code=state,environment=environment(),settings=SETTINGS,
                model=sha(ROOT/'scripts/line_net.py'),training=sha(ROOT/'scripts/line_net_train.py'),
                device=args.device,history=[])
    info['environment'].update(cpu=subprocess.getoutput('sysctl -n machdep.cpu.brand_string'),
                               numpy=np.__version__,pillow=PIL.__version__,opencv=cv2.__version__,
                               freetype=PIL.ImageFont.core.freetype2_version,threads=3)
    x,y,vx,vy = generate(args)
    info['manifest_sha256'] = sha(OUT/'manifest.json')
    torch.manual_seed(SETTINGS['model_seed'])
    net=architecture().to(device=args.device,memory_format=torch.channels_last)
    info['parameters'] = sum(t.numel() for t in net.parameters())
    opt=torch.optim.AdamW(net.parameters(),lr=SETTINGS['peak_lr'],weight_decay=SETTINGS['weight_decay'])
    schedule=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=SETTINGS['peak_lr'],pct_start=.1,
        epochs=SETTINGS['epochs'],steps_per_epoch=len(x)//BATCH)
    best = -1.
    for epoch in range(1, SETTINGS['epochs']+1):
        net.train()
        losses = []
        for j in torch.randperm(len(x)).split(BATCH):
            images=tensor(x.index_select(0,j).to(args.device))
            targets=y.index_select(0,j).to(args.device).float().permute(0,3,1,2)/255.
            opt.zero_grad(set_to_none=True)
            logits=net(images)
            loss=F.binary_cross_entropy_with_logits(logits,targets,
                weight=1+(SETTINGS['loss_weight']-1)*targets)
            loss.backward()
            opt.step()
            schedule.step()
            losses.append(loss.detach())
        report=evaluate(net,vx,vy,args.device)
        metric=report['mean_f1']
        row=dict(epoch=epoch,elapsed_s=round(time.monotonic()-started,2),
                 train_loss=torch.stack(losses).mean().item(),validation=report)
        info['history'].append(row)
        if metric>best:
            best=metric
            torch.save({k:v.detach().cpu() for k,v in net.state_dict().items()},WEIGHTS)
            info.update(selected=epoch,checkpoint_sha256=sha(WEIGHTS))
        save(WORK/'progress.json',info)
        print(now(),epoch,round(metric,4),report['clip']['f1'],report['overlap']['f1'],flush=True)
    info.update(finished=now())
    save(OUT/'run.json',info)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fonts',type=Path,default=Path('/System/Library/Fonts/Supplemental'))
    p.add_argument('--device',choices=('mps','cpu'),default='mps')
    main(p.parse_args())
