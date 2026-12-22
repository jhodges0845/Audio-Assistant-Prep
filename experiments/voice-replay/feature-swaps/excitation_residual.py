"""Source-only residual-envelope and harmonic-contrast ablation on the kernel carrier."""

import argparse
from pathlib import Path

import numpy as np
import parselmouth as pm
from scipy import ndimage, signal
from scipy.io import wavfile

from trajectory import FS, acoustic, normalize, carrier, features, predict, apply

EDGES = np.array([350.0, 1000.0, 2000.0, 3500.0, 7000.0])
CENTERS = (EDGES[1:] + EDGES[:-1]) / 2


def base_render(y, kernel):
    pitch = carrier(y, float(kernel["ratio"]), float(kernel["cutoff"]))
    _, level, frame, context = features(y, pitch)
    return pitch, apply(pitch, level, predict(frame, context, kernel, "kernel"))


def contrast(y):
    f, t, spec = acoustic.spectrum(y, FS)
    track = pm.Sound(y, sampling_frequency=FS).to_pitch(
        time_step=0.01, pitch_floor=55, pitch_ceiling=420
    )
    idx = np.clip(np.rint((t - track.x1) / track.dx).astype(int), 0, track.nx - 1)
    pitch = track.selected_array["frequency"][idx]
    voiced = (pitch > 0) & (t >= track.xmin) & (t <= track.xmax)
    comb = np.cos(2 * np.pi * f[:, None] / np.maximum(pitch, 1))
    comb *= voiced
    power = abs(spec) ** 2
    ratios = []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        mask = (f >= lo) & (f < hi)
        h = (1 + comb[mask]) * 0.5
        p = power[mask]
        # High ratios indicate concentration near the harmonic grid.
        ratios.append(
            10 * np.log10(((h * p).sum(0) + 1e-14) / (((1 - h) * p).sum(0) + 1e-14))
        )
    return np.stack(ratios, axis=1), voiced, comb, spec, f


def inputs(y, base):
    env, shape, rms = acoustic.features(base, FS)
    source_env = acoustic.features(y, FS)[0]
    rel = 20 * np.log10(np.maximum(rms, 1e-10))
    rel -= np.percentile(rel, 90)
    ratios, voiced, comb, spec, f = contrast(base)
    x = np.c_[
        source_env[:, ::3],
        env[:, ::3],
        shape[:, -18:],
        rel,
        ratios,
        voiced,
        voiced[:, None] * env[:, ::6],
    ]
    return x, env, rel, (ratios, voiced, comb, spec, f)


def change(x, m, prefix):
    return (
        normalize(x, m[prefix + "mean"], m[prefix + "scale"]) @ m[prefix + "coef"]
        + m[prefix + "bias"]
    )


def render(y, base, model, mode):
    if mode not in ("envelope", "excitation", "joint"):
        raise ValueError("Unknown ablation")
    x, env, level, (ratios, voiced, comb, spec, f) = inputs(y, base)
    gate = ndimage.gaussian_filter1d(np.clip((level + 38) / 20, 0, 1), 0.9)
    gain = np.zeros(spec.shape)
    if mode != "excitation":
        d = 4 * np.tanh(
            ndimage.gaussian_filter(change(x, model, "env"), (0.9, 0.8)) / 4
        )
        gain += np.asarray([np.interp(f, acoustic.BANDS, row) for row in d]).T
    if mode != "envelope":
        # One dB of harmonic-vs-interharmonic contrast corresponds to a
        # +/-0.5 dB tilt at the grid peaks/troughs. Cap and smooth the response.
        d = 2.5 * np.tanh(
            ndimage.gaussian_filter1d(change(x, model, "hr"), 0.9, axis=0) / 5
        )
        tilt = np.asarray([np.interp(f, CENTERS, row) for row in d]).T
        gain += (
            tilt
            * comb
            * voiced
            * np.interp(f, [0, 350, 650, 6600, 7500, 8000], [0, 0, 1, 1, 0, 0])[:, None]
        )
    gain *= gate * np.interp(f, [0, 85, 170, 7000, 8000], [0, 0, 1, 1, 0])[:, None]
    z = spec * 10 ** (gain / 20)
    energy = np.sqrt(
        np.maximum((abs(spec) ** 2).sum(0), 1e-20)
        / np.maximum((abs(z) ** 2).sum(0), 1e-20)
    )
    z *= ndimage.gaussian_filter1d(energy, 0.8)
    v = signal.istft(z, FS, nperseg=640, noverlap=480, nfft=2048)[1][: len(y)]
    if len(v) != len(y) or not np.isfinite(v).all():
        raise ValueError("Invalid residual output")
    return np.ascontiguousarray(v)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("kernel", type=Path)
    p.add_argument("residual", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--variant", default="joint", choices=["envelope", "excitation", "joint"]
    )
    a = p.parse_args()
    rate, pcm = wavfile.read(a.source)
    if rate != FS or pcm.dtype != np.int16 or pcm.ndim != 1:
        p.error("Expected 16 kHz mono PCM16 WAV")
    y = pcm.astype(float) / 32768
    with np.load(a.kernel, allow_pickle=False) as k, np.load(
        a.residual, allow_pickle=False
    ) as r:
        if not np.isclose(float(k["ratio"]), float(r["ratio"]), rtol=1e-6):
            p.error("Profiles have inconsistent pitch ratios")
        out = render(y, base_render(y, k)[1], r, a.variant)
    peak = np.max(np.abs(out))
    if not np.isfinite(peak) or peak <= 0:
        p.error("No finite nonzero output")
    with a.output.open("xb") as f:
        wavfile.write(f, FS, np.rint(30000 * out / peak).astype(np.int16))


if __name__ == "__main__":
    main()
