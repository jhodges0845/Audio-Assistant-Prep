"""Use profile-only resynthesis as a spectral guide, preserving waveform phase."""

import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from refine import refine
from profile_infer import convert
from buzz import candidates

OPTS = dict(fs=16000, nperseg=640, noverlap=480, nfft=2048)


def analyze(x):
    freq, t, z = signal.stft(x, **OPTS)
    db = 20 * np.log10(abs(z).clip(1e-7))
    cep = np.fft.irfft(db, axis=0)
    q = np.minimum(np.arange(2048), 2048 - np.arange(2048)) / 16000
    env = np.fft.rfft(cep * np.clip((0.003 - q) / 0.001, 0, 1)[:, None], axis=0).real
    level = 10 * np.log10(np.sum(abs(z) ** 2, axis=0).clip(1e-14))
    return freq, t, z, env, level


def variants(y, model, bright):
    base, _, p = refine(y, model, capture=True)[1]
    filtered = candidates(base, p, bright)[0]
    guide = convert(y, model)
    freq, t, original, env, level = analyze(filtered)
    _, _, _, goal, desired = analyze(guide)
    gate = gaussian_filter1d(
        np.clip((level - np.percentile(level, 90) + 40) / 22, 0, 1), 0.8
    )
    voiced = np.interp(
        t, np.arange(len(p)) * 0.01, gaussian_filter1d((p > 0).astype(float), 1)
    )
    band = np.interp(
        freq,
        [0, 60 if bright else 35, 140 if bright else 75, 6200, 7900],
        [0, 0, 1, 1, 0.25],
    )
    mix = band[:, None] * gate * (0.5 + 0.5 * voiced)
    gain = np.zeros_like(env)
    results = [filtered]
    for step in range(2):
        delta = gaussian_filter((goal - desired) - (env - level), (5, 1.1))
        energy = gaussian_filter1d(desired - level, 1.8).clip(-4, 4)
        gain += mix * (0.78 * delta + 0.45 * energy)
        limit = 9 if step == 0 else 15
        applied = limit * np.tanh(gain / limit)
        # Always apply to the original complex spectrum to avoid repeated resampling.
        new = signal.istft(original * 10 ** (applied / 20), **OPTS)[1][: len(y)]
        results.append(new)
        _, _, _, env, level = analyze(new)
    return results
