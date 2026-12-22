"""Learn a bounded band-power correction on top of the non-neural kernel.

This isolates broad-band energy imbalance from the cepstral envelope objective.
No target audio is used during inference.
"""

import numpy as np
from scipy import signal, ndimage
from trajectory import FS, features, normalize
from trajectory import acoustic

EDGES = np.array([0, 300, 900, 1800, 3200, 5200, 8001])
CENTERS = (EDGES[:-1] + EDGES[1:]) / 2


def bands(y):
    f, _, z = acoustic.spectrum(y, FS)
    p = abs(z) ** 2
    energy = np.stack(
        [p[(f >= lo) & (f < hi)].sum(0) for lo, hi in zip(EDGES, EDGES[1:])], axis=1
    )
    return 10 * np.log10(energy.clip(1e-14) / p.sum(0)[:, None].clip(1e-14))


def inputs(y, base):
    _, level, frame, context = features(y, base)
    return level, np.c_[context, bands(base)]


def correct(y, base, model):
    level, x = inputs(y, base)
    z = normalize(x, model["mean"], model["scale"])
    delta = z @ model["coef"] + model["bias"]
    delta = 6 * np.tanh(ndimage.gaussian_filter1d(delta, 1, axis=0) / 6)
    f, _, spec = acoustic.spectrum(base, FS)
    gate = ndimage.gaussian_filter1d(np.clip((level + 40) / 20, 0, 1), 1)
    gain = np.array([np.interp(f, CENTERS, row) for row in delta]).T
    gain *= gate * np.interp(f, [0, 85, 170, 7000, 8000], [0, 0, 1, 1, 0.5])[:, None]
    adj = spec * 10 ** (gain / 20)
    factor = np.sqrt(
        (abs(spec) ** 2).sum(0).clip(1e-14) / (abs(adj) ** 2).sum(0).clip(1e-14)
    )
    adj *= ndimage.gaussian_filter1d(factor, 0.75)
    out = signal.istft(adj, FS, nperseg=640, noverlap=480, nfft=2048)[1][: len(y)]
    if len(out) != len(y) or not np.isfinite(out).all():
        raise ValueError("Invalid balanced render")
    return np.ascontiguousarray(out)
