"""One region from a registered pair of screenshots, without browser metadata."""
import cv2
import numpy as np
from ru_methods import proposal, overlap


def edges(before, after):
    """Use changing foreground only. Suppress long rules and low contrast fills."""
    if (before.shape != after.shape or before.dtype != np.uint8 or after.dtype != np.uint8
            or before.ndim != 3 or before.shape[2] != 3 or not before.size):
        raise ValueError('Expected two nonempty RGB uint8 images of identical shape')
    d = cv2.absdiff(before, after)
    diff = cv2.max(cv2.max(d[:, :, 0], d[:, :, 1]), d[:, :, 2])
    if diff.max() <= 24:
        return None
    changed = (diff > max(24, diff.max() * .32)).astype('uint8')
    if cv2.countNonZero(changed) < 16:
        return None
    x, y, w, h = cv2.boundingRect(changed)
    mask = changed[y:y+h, x:x+w].copy()
    for kernel in ((1, 29), (33, 1)):
        mask &= ~cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones(kernel, 'uint8'),
                                  borderType=cv2.BORDER_CONSTANT, borderValue=0)
    boxes = []
    for frame, other in ((before, after), (after, before)):
        crop = frame[y:y+h, x:x+w]
        bg = np.median(frame[max(0, y-2):y+h+2, max(0, x-2):x+w+2], axis=(0, 1))
        contrast = np.abs(crop - bg).max(axis=2)
        competing = np.abs(other[y:y+h, x:x+w] - bg).max(axis=2)
        fg = contrast > np.maximum(max(24, diff.max()*.32), .5*competing)
        l, t, u, v = cv2.boundingRect((fg & mask).astype('uint8'))
        if not (u and v):
            return None
        boxes.append([x+l, y+t, x+l+u, y+t+v])

    # Refine the offset only if an exact, nonconstant copy of the old text exists.
    left, top, right, bottom = boxes[0]
    template = before[top:bottom, left:right]
    if template.size >= 96 and template.std() > 10:
        x0, y0 = max(0, x-3), max(0, y-3)
        crop = after[y0:y+h+3, x0:x+w+3]
        _, _, (i, j), _ = cv2.minMaxLoc(cv2.matchTemplate(crop, template, cv2.TM_SQDIFF))
        dx, dy = x0+i-left, y0+j-top
        if ((dx == 0) != (dy == 0) and max(abs(dx), abs(dy)) >= 3
                and np.array_equal(template, after[top+dy:bottom+dy, left+dx:right+dx])):
            return boxes[0], [left+dx, top+dy, right+dx, bottom+dy], (dx, dy)

    def step(a, b):
        if min(abs(a), abs(b)) >= 2 and a*b > 0 and abs(a+b) >= 6:
            return (a+b)/2
        return 0.
    l, t, r, b = [v-u for u, v in zip(*boxes)]
    dx, dy = step(l, r), step(t, b)
    if not (dx or dy):
        return None
    return boxes[0], boxes[1], ((dx, 0.) if abs(dx) >= abs(dy) else (0., dy))


def compact(box):
    l, t, r, b = box
    w, h = (r-l)*1.10, (b-t)*1.45
    return [(l+r-w)/2, (t+b-h)/2, w, h]


def lines(strip, left, right):
    delta = cv2.absdiff(strip[:, 1:], strip[:, :-1]).max(axis=2)
    where = np.flatnonzero((delta > 4).mean(axis=0) >= .85) + 1
    low, high = where[where <= left], where[where >= right]
    if low.size and high.size:
        return int(low[-1]), int(high[0])


def runs(mask, gap):
    hot = np.flatnonzero(mask)
    if not hot.size:
        return []
    return [(int(a[0]), int(a[-1])+1) for a in np.split(hot, np.flatnonzero(np.diff(hot)>gap)+1)]


def region(before, obs):
    """Measure a grid at the source, then translate. Use a short line otherwise."""
    (x, y, r, b), dst, (dx, dy) = obs
    cx, cy = (x+r)//2, (y+b)//2
    w, h = r-x, b-y
    col = lines(before[max(0, cy-16):cy+16], x, r)
    row = lines(before[:, max(0, cx-32):cx+32].transpose(1, 0, 2), y, b)
    if row and not (h*1.25 <= row[1]-row[0] <= min(100, 6*h)):
        row = None
    if col and row and w <= col[1]-col[0] <= min(520, 14*w):
        return [col[0]+dx, row[0]+dy, col[1]-col[0], row[1]-row[0]], 'grid'
    # Look for regularly spaced, aligned runs and estimate horizontal pitch.
    patch = before[y:b].astype('int16')
    horizontal = (np.abs(np.diff(patch,axis=1)).max(axis=2)>28).any(axis=0)
    cols = runs(horizontal, h)
    pitch = [abs((a+c)/2-cx) for a,c in cols if .4*w <= c-a <= 3*w
             and w+h < abs((a+c)/2-cx) <= min(8*w,260)]
    if pitch and w <= 4*h:
        patch = before[:, x:r].astype('int16')
        vertical = (np.abs(np.diff(patch,axis=1)).max(axis=2)>28).any(axis=1)
        centers = [(a+c)/2 for a,c in runs(vertical, 3) if .65*h <= c-a <= 1.5*h]
        for t in centers:
            v = t-cy
            if (1.7*h <= abs(v) <= 5*h
                    and any(abs(z-(cy+2*v)) <= .28*h for z in centers)):
                u = min(pitch)
                return [cx+dx-u/2, cy+dy-abs(v)/2, u, abs(v)], 'pitch'
    return compact(dst), 'line'


def fuse(boundary, boxes):
    """A proposal can enlarge an ambiguous short line, never replace a measured grid."""
    screen, rule = boundary
    if rule != 'line' or screen[2] > 2*screen[3]:
        return screen
    x, y, w, h = screen
    good = []
    for box in boxes:
        if box[0] != 3 or box[1] < .08:
            continue
        rect = proposal(box)
        l, t, a, b = rect
        if 1.9*w <= a <= 6*w and 1.05*h <= b <= 3*h and overlap(rect, screen) >= .08:
            if l <= x+.15*w and l+a >= x+.85*w and t <= y+.2*h and t+b >= y+.8*h:
                good.append((box[1], rect))
    if not good:
        return screen
    # Retain the measured centre of the text.
    _, (_, _, u, v) = max(good)
    return [x+(w-u)/2, y+(h-v)/2, u, v]
