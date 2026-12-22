"""Research-only high-band correction on a frozen joint-residual carrier."""

import argparse
from pathlib import Path
import numpy as np
from scipy import signal, ndimage
from scipy.io import wavfile
from excitation_residual import contrast, base_render, render as residual_render
from trajectory import FS, normalize


def observations(y):
    _, voiced, _, spec, freq = contrast(y)
    power = abs(spec) ** 2
    total = power.sum(0).clip(1e-18)
    energy = []
    for lo, hi in [
        (150, 800),
        (800, 1800),
        (1800, 3500),
        (3500, 5500),
        (5500, 7500),
        (3500, 7500),
    ]:
        e = power[(freq >= lo) & (freq < hi)].sum(0)
        energy.append(10 * np.log10(np.maximum(e / total, 1e-12)))
    env = np.column_stack(energy)
    level = 10 * np.log10(total)
    level -= np.percentile(level, 90)
    x = np.column_stack((env, level, np.diff(env, axis=0, prepend=env[:1])))
    # Soft, source-only frication proxy: active unvoiced, upper-band-rich.
    # Not a phoneme recognizer; stop bursts can enter the mask.
    frication = (1 - voiced.astype(float)) * np.clip((env[:, -1] + 25) / 14, 0, 1)
    return x, env[:, -1], level, voiced, frication, spec, freq


def correct(joint, model, mode):
    if mode not in ("voiced", "fricative", "both"):
        raise ValueError("Unknown high-band mode")
    x, _, level, voiced, frication, spec, f = observations(joint)
    gate = np.clip((level + 36) / 17, 0, 1)
    d = np.zeros(len(level))
    if mode != "voiced":
        pred = (
            normalize(x, model["mean"], model["scale"]) @ model["coef"] + model["bias"]
        )
        d += frication * 4 * np.tanh(pred / 4)
    if mode != "fricative":
        d += voiced * np.clip(float(model["voiced_db"]), -4, 4)
    d = ndimage.gaussian_filter1d(gate * d, 1)
    weight = np.interp(f, [0, 3100, 3800, 7000, 7700, 8000], [0, 0, 1, 1, 0, 0])
    z = spec * 10 ** (weight[:, None] * d / 20)
    out = signal.istft(z, FS, nperseg=640, noverlap=480, nfft=2048)[1][: len(joint)]
    if len(out) != len(joint) or not np.isfinite(out).all():
        raise ValueError("Invalid high-band output")
    return np.ascontiguousarray(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "kernel", "residual", "highband", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--variant", choices=["voiced", "fricative", "both"], default="both")
    a = p.parse_args()
    sr, pcm = wavfile.read(a.source)
    if sr != FS or pcm.ndim != 1 or pcm.dtype != np.int16:
        p.error("Expected mono 16 kHz PCM16")
    y = pcm.astype(float) / 32768
    with np.load(a.kernel, allow_pickle=False) as k, np.load(
        a.residual, allow_pickle=False
    ) as r, np.load(a.highband, allow_pickle=False) as h:
        if not all(
            np.isclose(float(k["ratio"]), float(m["ratio"]), rtol=1e-6) for m in (r, h)
        ):
            p.error("Profile directions do not match")
        v = correct(residual_render(y, base_render(y, k)[1], r, "joint"), h, a.variant)
    peak = abs(v).max()
    if not np.isfinite(peak) or peak <= 0:
        p.error("No finite nonzero output")
    with a.output.open("xb") as f:
        wavfile.write(f, FS, np.rint(30000 * v / peak).astype(np.int16))


if __name__ == "__main__":
    main()
