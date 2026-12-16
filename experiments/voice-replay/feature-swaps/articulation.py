"""Test waveform bypasses without changing learned profile parameters."""

import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter1d
from presence import render, opts
from refine import refine


def compare(y, model, k, gain):
    control = render(y, model, k, gain)[1]
    _, carrier, p = refine(y, model, capture=True)[1]
    f, t, wet = signal.stft(control, **opts)
    grid = np.arange(len(p)) * 0.01
    voiced = np.interp(t, grid, (p > 0).astype(float))
    source = signal.stft(y, **opts)[2]
    shifted = signal.stft(carrier, **opts)[2]

    def power(z):
        return np.sum(abs(z) ** 2, axis=0).clip(1e-14)

    # Normalize to the converted speech level without boosting quiet gaps.
    def matched(z, mask):
        factor = np.sqrt(np.percentile(power(wet), 90) / np.percentile(power(z), 90))
        z = z * factor

        def spectrum(a):
            return gaussian_filter1d(np.sum(abs(a * mask) ** 2, axis=1), 5).clip(1e-14)

        db = 10 * np.log10(spectrum(wet) / spectrum(z))
        return z * 10 ** (db.clip(-12, 12)[:, None] / 20)

    energy = 10 * np.log10(power(source))
    active = np.clip((energy - np.percentile(energy, 90) + 45) / 20, 0, 1)
    unvoiced = gaussian_filter1d((1 - voiced) * active, 1.2)
    bypass = np.interp(f, [0, 300, 900, 8000], [0, 0.25, 1, 1])[:, None] * unvoiced
    # Leave voiced fundamentals on the original converted pitch path.
    upper = np.interp(f, [0, 450, 1100, 2100, 8000], [0, 0, 0.35, 0.78, 0.78])[:, None]
    mix = upper * gaussian_filter1d(voiced * active, 1.1)
    dry = matched(shifted, voiced * active)
    source = matched(source, unvoiced)
    results = [control]
    for spec in (wet, wet * (1 - mix) + dry * mix):
        out = spec * (1 - bypass) + source * bypass
        results.append(signal.istft(out, **opts)[1][: len(y)])
    return results
