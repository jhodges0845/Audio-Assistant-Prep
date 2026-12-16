"""Render a mono 16 kHz PCM16 source using an exported numeric profile."""

import sys
from pathlib import Path
import numpy as np
import pyworld as pw
from scipy.io import wavfile
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d as smooth


def predict(data, profile, j):
    a = ((data - profile[f"x{j}"]) / profile[f"scale{j}"]).clip(-5, 5)
    for l in range(4):
        a = a @ profile[f"w{j}_{l}"] + profile[f"b{j}_{l}"]
        if l != 3:
            a = np.maximum(a, 0)
    return a * profile[f"gain{j}"] + profile[f"y{j}"]


def parameters(y, profile):
    p, t = pw.dio(y, 16000, f0_floor=58, f0_ceil=400, frame_period=10)
    p = pw.stonemask(y, p, t, 16000)
    voiced = p > 0
    if not voiced.any():
        raise ValueError("Expected voiced speech")
    sp = pw.cheaptrick(y, p, t, 16000, fft_size=1024)
    ap = pw.d4c(y, p, t, 16000, fft_size=1024)
    bands = np.linspace(0, 8000, 81)
    freq = np.linspace(0, 8000, 513)
    env = interp1d(freq, 10 * np.log10(sp.clip(1e-13)))(bands)
    env -= env.mean(1, keepdims=True)
    level = 10 * np.log10(sp.sum(1).clip(1e-12))
    level -= np.percentile(level, 90)
    lp = np.interp(t, t[voiced], np.log(p[voiced]))
    data = np.c_[env[:, ::2], 20 * np.log10(ap[:, 192].clip(1e-4)), level, voiced, lp]
    pad = np.pad(smooth(data, 1.1, axis=0), ((8, 8), (0, 0)), mode="edge")
    x = np.column_stack(
        [data] + [pad[8 + i : 8 + i + len(p), ::2] for i in (-8, -3, 3, 8)]
    )
    base, detail = [predict(x, profile, j) for j in range(2)]
    z = 0.4 * base + 0.6 * detail[:, :85]
    shape = z[:, :81].copy()
    high = shape - smooth(shape, 2, axis=1)
    shape += 0.8 * (detail[:, 85:] - high)
    gate = smooth(((level + 42) / 19).clip(0, 1), 0.8)
    shape = gate[:, None] * shape + (1 - gate[:, None]) * env
    spec = 10 ** (interp1d(bands, shape)(freq) / 10)
    change = (z[:, 82] - level).clip(-9, 9) * gate * 0.8
    spec *= (sp.sum(1) * 10 ** (change / 10) / spec.sum(1))[:, None]
    confidence = smooth(z[:, 83], 0.7)
    mask = (voiced & (confidence > 0.22)) | ((confidence > 0.79) & (level > -28))
    contour = smooth(z[:, 84] + 0.20 * (lp - np.median(lp[voiced])), 1)
    if not mask.any():
        raise ValueError("No confident voiced frames")
    contour += profile["y1"][84] - np.median(contour[mask])
    f = np.where(mask, np.exp(contour).clip(60, 350), 0)
    db = smooth(z[:, 81], 0.65).clip(-45, -0.01)
    noise = 10 ** (
        interp1d([0, 3000, 8000], np.c_[np.full(len(p), -60), db, np.zeros(len(p))])(
            freq
        )
        / 20
    )
    noise[~mask] = 0.999999
    return f, spec, noise, p, ap


def convert(y, profile):
    f, spec, noise, _, _ = parameters(y, profile)
    out = pw.synthesize(
        f,
        np.ascontiguousarray(spec),
        np.ascontiguousarray(noise),
        16000,
        frame_period=10,
    )[: len(y)]
    assert len(out) == len(y) and np.isfinite(out).all() and out.std() > 0
    return out


if __name__ == "__main__":
    src, model, dest = sys.argv[1:]
    rate, pcm = wavfile.read(src)
    if rate != 16000 or pcm.ndim != 1 or pcm.dtype != np.int16:
        raise ValueError("Use 16 kHz mono PCM16 WAV")
    with np.load(model, allow_pickle=False) as profile:
        out = convert(pcm.astype(float) / 32768, profile)
    with Path(dest).open("xb") as f:
        wavfile.write(f, 16000, np.rint(out * (30000 / abs(out).max())).astype("int16"))
