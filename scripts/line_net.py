"""Small fully convolutional evidence model, local RGB pixels only.

The two maps predict damage near a clipped glyph or intersecting text.
They do not estimate the full label's extent. See line_net_train.py.
"""
from pathlib import Path
import hashlib
import json

import cv2
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/line-net'
WORK = ROOT / 'reports/localpair/net'
WEIGHTS = WORK / 'local.pt'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def architecture():
    def block(i, j, s=1):
        return nn.Sequential(nn.Conv2d(i, j, 3, stride=s, padding=1, bias=False),
                             nn.BatchNorm2d(j), nn.ReLU())

    return nn.Sequential(block(4, 16, 2), block(16, 16), block(16, 32, 2),
                         block(32, 32), block(32, 32), block(32, 48),
                         block(48, 48), nn.Conv2d(48, 2, 1))


def load_model():
    run = json.loads((OUT/'run.json').read_text(encoding='utf-8'))
    if sha(WEIGHTS) != run['checkpoint_sha256']:
        raise ValueError('Incorrect local checkpoint')
    model = architecture()
    model.load_state_dict(torch.load(WEIGHTS, map_location='cpu', weights_only=True))
    return model.eval().requires_grad_(False)


def tensor(x):
    """NHWC uint8 (RGB, valid) -> NCHW float. Outside-screen pixels are zero."""
    x = x.float()
    valid = x[..., 3:] / 255.
    return torch.cat(((x[..., :3]/127.5 - 1.) * valid, valid), dim=3).permute(0, 3, 1, 2)


@torch.inference_mode()
def maps(net, rgb):
    """Return two uncalibrated evidence maps [clip, overlap] in input coordinates."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or not rgb.size:
        raise ValueError('Expected nonempty RGB uint8 frame')
    h, w = rgb.shape[:2]
    p = 28
    pixels = np.zeros((h+2*p+(-h)%4, w+2*p+(-w)%4, 4), dtype='uint8')
    pixels[p:p+h, p:p+w, :3] = rgb
    pixels[p:p+h, p:p+w, 3] = 255
    y = net(tensor(torch.from_numpy(pixels[None]))).sigmoid()[0].numpy()
    fields = [cv2.resize(v, (pixels.shape[1], pixels.shape[0]), interpolation=cv2.INTER_LINEAR)
              [p:p+h, p:p+w] for v in y]
    return np.stack(fields)
