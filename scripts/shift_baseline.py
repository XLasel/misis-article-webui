"""Two image-only controls. RGB uint8 inputs, zero or one half-open xyxy box."""
import numpy as np

DELTA = 24
MIN_SUPPORT = 16
MIN_CORRELATION = 2 ** -0.5
MIN_MARGIN = 0.05


def _changed(before, after):
    if (before.shape != after.shape or before.dtype != np.uint8 or after.dtype != np.uint8
            or before.ndim != 3 or before.shape[2] != 3 or before.size == 0):
        raise ValueError('Expected two nonempty RGB uint8 arrays of identical shape')
    return np.max(np.abs(after.astype(np.int16) - before), axis=2) > DELTA


def _bounds(mask):
    xs = np.flatnonzero(mask.any(axis=0))
    ys = np.flatnonzero(mask.any(axis=1))
    return int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1


def raw_diff(before, after):
    """Enclose all changed pixels, including both the old and new locations."""
    mask = _changed(before, after)
    return [list(map(float, _bounds(mask)))] if mask.any() else []


def _translation(before, after):
    """Find a unique peak of linear cross-correlation of signed RGB gradients."""
    h, w = before.shape[:2]
    # Padding avoids circular wraparound. The denominator uses full crop energy at every lag.
    shape = (2*h, 2*w)
    power_a = power_b = 0.0
    cross = 0
    for axis in (0, 1):
        for channel in range(3):
            a = np.diff(before[:, :, channel], axis=axis)
            b = np.diff(after[:, :, channel], axis=axis)
            a[np.abs(a) <= DELTA] = 0
            b[np.abs(b) <= DELTA] = 0
            power_a += float(np.sum(a*a, dtype=np.float64))
            power_b += float(np.sum(b*b, dtype=np.float64))
            fa = np.fft.rfft2(a, s=shape, axes=(0, 1))
            fb = np.fft.rfft2(b, s=shape, axes=(0, 1))
            cross += fa.conj() * fb
    if not power_a or not power_b:
        return None
    corr = np.fft.irfft2(cross, s=shape, axes=(0, 1)) / (power_a * power_b)**0.5
    i, j = np.unravel_index(corr.argmax(), shape)
    peak = float(corr[i, j])
    if (i == j == 0) or peak < MIN_CORRELATION:
        return None
    corr[i, j] = -np.inf
    if peak - float(corr.max()) < MIN_MARGIN:
        return None
    return int(j if j < w else j - 2*w), int(i if i < h else i - 2*h)


def detect(before, after):
    """Estimate the destination rectangle of one rigid translation, or abstain."""
    mask = _changed(before, after)
    h, w = mask.shape
    # Isolated JPEG residuals can otherwise determine the entire crop.
    padded = np.pad(mask, 1)
    votes = np.zeros_like(mask, dtype=np.uint8)
    for y in range(3):
        for x in range(3):
            votes += padded[y:y+h, x:x+w]
    mask &= votes >= 2  # itself and at least one of its eight neighbours
    if np.count_nonzero(mask) < MIN_SUPPORT:
        return []
    x1, y1, x2, y2 = _bounds(mask)
    roi = np.s_[max(0, y1-1):y2+1, max(0, x1-1):x2+1]
    shift = _translation(before[roi].astype(np.float32), after[roi].astype(np.float32))
    if shift is None:
        return []
    dx, dy = shift
    # If U encloses both copies tightly, U intersect (U + shift) is the new box.
    x1, y1 = x1 + max(dx, 0), y1 + max(dy, 0)
    x2, y2 = x2 + min(dx, 0), y2 + min(dy, 0)
    if x1 >= x2 or y1 >= y2:
        return []
    return [[float(x1), float(y1), float(x2), float(y2)]]
