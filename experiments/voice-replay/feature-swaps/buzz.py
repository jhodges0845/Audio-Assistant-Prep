"""Frame periodicity and energy distribution for the recorded-waveform study."""

import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter1d as smooth
import pyworld as pw


def measure(v):
    p, t = pw.dio(v, 16000, f0_floor=55, f0_ceil=390, frame_period=10)
    p = pw.stonemask(v, p, t, 16000)
    x = np.lib.stride_tricks.sliding_window_view(np.pad(v, 480), 960)[::160]
    active = (p > 0) & (x.std(1) > 0.08 * x.std(1).max())
    x = x[active] * np.hanning(960)
    freq = np.fft.rfftfreq(2048, 1 / 16000)
    power = abs(np.fft.rfft(x, 2048)) ** 2
    values = []
    for lo, hi in [(0, 65), (65, 400), (400, 1500), (1500, 3500), (3500, 7500)]:
        band = (freq >= lo) & (freq < hi)
        energy = power[:, band]
        proportion = energy.sum() / power.sum()
        periodic = np.sum(
            energy * np.cos(2 * np.pi * freq[band] / p[active, None]), axis=1
        ) / energy.sum(1).clip(1e-15)
        values.extend([10 * np.log10(proportion), np.median(periodic)])
    return values


def candidates(v, p, bright):
    cutoff = 85 if bright else 44
    cleaned = signal.sosfiltfilt(
        signal.butter(4, cutoff, "highpass", fs=16000, output="sos"), v
    )
    opts = dict(fs=16000, nperseg=800, noverlap=640, nfft=1024)
    freq, t, z = signal.stft(cleaned, **opts)
    grid = np.arange(len(p)) * 0.01
    voiced = p > 0
    strength = np.interp(t, grid, smooth(voiced.astype(float), 1.2))
    if bright:
        # Reduce energy between the expected harmonics at low frequencies.
        pitch = np.interp(t, grid[voiced], p[voiced])
        distance = abs(freq[:, None] - pitch * np.rint(freq[:, None] / pitch))
        dip = np.clip((distance - 32) / 40, 0, 1)
        weight = np.interp(freq, [0, 600, 1500, 8000], [1, 1, 0, 0])
        z *= 10 ** (-6 * weight[:, None] * dip * strength / 20)
    else:
        # Replace a fraction of upper-band energy with shaped nonperiodic detail.
        rng = np.random.default_rng(478)
        _, _, noise = signal.stft(rng.normal(size=len(cleaned)), **opts)
        energy = smooth(abs(z) ** 2, 5, axis=0)
        noise *= np.sqrt(energy / smooth(abs(noise) ** 2, 5, axis=0).clip(1e-15))
        amount = (
            np.interp(freq, [0, 550, 1500, 3500, 8000], [0, 0, 0.13, 0.25, 0.25])[
                :, None
            ]
            * strength
        )
        z = z * np.sqrt(1 - amount) + noise * np.sqrt(amount)
    out = signal.istft(z, **opts)[1][: len(v)]
    return np.ascontiguousarray(cleaned), np.ascontiguousarray(out)
