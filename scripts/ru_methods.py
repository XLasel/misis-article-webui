"""One-box policy. No target labels or test directions enter the image pipeline."""
import numpy as np
from shift_baseline import _changed, _bounds, DELTA, MIN_SUPPORT

SCALE = (1.458545918367347, 1.576086956521739)


def motion(before, after):
    """Estimate a rigid displacement and the current visible area by its edges."""
    mask = _changed(before, after)
    if np.count_nonzero(mask) < MIN_SUPPORT:
        return None
    l,t,r,b = _bounds(mask)
    roi = before[max(0,t-2):b+2,max(0,l-2):r+2]
    frame = np.concatenate((roi[0], roi[-1], roi[:,0], roi[:,-1]))
    bg = np.median(frame, axis=0)
    boxes = []
    for im in (before, after):
        ink = np.max(np.abs(im[t:b,l:r] - bg),axis=2) > DELTA
        if not ink.any(): return None
        x,y,u,v = _bounds(ink)
        boxes.append([x+l,y+t,u+l,v+t])
    dx,dy,du,dv = np.subtract(boxes[1],boxes[0])
    def step(a,b):
        return float(a+b)/2 if min(a,b)>=3 or max(a,b)<=-3 else 0.
    horizontal,vertical = step(dx,du),step(dy,dv)
    if not (horizontal or vertical):
        return None
    vector = (horizontal,0.) if abs(horizontal)>=abs(vertical) else (0.,vertical)
    return boxes[1],vector


def geometry(observation):
    if observation is None: return None
    (x,y,r,b),_ = observation
    w,h = (r-x)*SCALE[0],(b-y)*SCALE[1]
    return [(x+r-w)/2,(y+b-h)/2,w,h]


def transfer(observation, original):
    if observation is None: return None
    _,(dx,dy) = observation
    x,y,w,h = original
    return [x+dx,y+dy,w,h]


def proposal(box):
    cls,confidence,l,t,r,b = box
    return [l,t,r-l,b-t]+([] if cls==3 else [cls])


def overlap(a,b):
    x,y,w,h = a[:4]
    l,t,u,v = b[:4]
    area = max(0,min(x+w,l+u)-max(x,l))*max(0,min(y+h,t+v)-max(y,t))
    return area/(w*h+u*v-area) if area>0 else 0.


def select(boxes, threshold, geo):
    ordered = sorted(boxes,key=lambda box:-box[1])
    plain = proposal(ordered[0]) if ordered and ordered[0][1]>=threshold else None
    if geo is None: return plain,None,None
    low = [b for b in ordered if b[1]>=.03]
    gate = proposal(low[0]) if low else None
    shifts = [b for b in low if b[0]==3 and b[4]>b[2] and b[5]>b[3]]
    def key(b):
        return (.75*overlap(proposal(b),geo)+.25*b[1],b[1])
    hybrid = proposal(max(shifts,key=key)) if shifts else geo
    return plain,gate,hybrid
