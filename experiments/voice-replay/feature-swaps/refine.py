"""Two recorded-waveform variants. Keep both trained profiles frozen."""

import numpy as np
import parselmouth as pm
from parselmouth.praat import call
import pyworld as pw
from scipy import signal
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from profile_infer import parameters


def refine(y, profile, *, capture=False):
    predicted, target, _, p, _ = parameters(y, profile)
    voiced = p > 0
    grid = np.arange(len(p)) * 0.01
    ratio = np.exp(profile["y1"][84]) / np.median(p[voiced])
    common = (predicted > 0) & voiced
    if not common.any():
        raise ValueError("No overlapping pitch estimates")
    delta = np.interp(
        grid, grid[common], np.log(predicted[common] / (p[common] * ratio))
    )
    delta = gaussian_filter1d(delta, 2)
    correction = np.exp(0.55 * np.clip(delta - np.median(delta[voiced]), -0.32, 0.32))
    sound = pm.Sound(y, sampling_frequency=16000)
    results = []
    for adjust in [False, True]:
        manipulation = call(sound, "To Manipulation", 0.005, 55, 380)
        tier = call(manipulation, "Extract pitch tier")
        call(tier, "Multiply frequencies", 0, sound.duration, ratio)
        if adjust:
            # Preserve the original pitch marks and fast inflections.
            count = call(tier, "Get number of points")
            times = [call(tier, "Get time from index", i + 1) for i in range(count)]
            values = [call(tier, "Get value at index", i + 1) for i in range(count)]
            call(tier, "Remove points between", 0, sound.duration)
            for time, value in zip(times, values * np.interp(times, grid, correction)):
                call(tier, "Add point", time, value)
        call([tier, manipulation], "Replace pitch tier")
        carrier = (
            call(manipulation, "Get resynthesis (overlap-add)")
            .values[0]
            .copy()[: len(y)]
        )
        f0 = np.where(
            voiced, (p * ratio * (correction if adjust else 1)).clip(55, 390), 0
        )
        # Restrict level changes and prevent large boosts in quiet frames.
        current = pw.cheaptrick(carrier, f0, grid, 16000, fft_size=1024)
        energy = current.sum(1)
        level = 10 * np.log10(energy.clip(1e-12))
        gate = gaussian_filter1d(
            ((level - np.percentile(level, 90) + 42) / 22).clip(0, 1), 0.8
        )
        amount = gaussian_filter1d(voiced.astype(float), 0.85)
        db = 10 * np.log10(target.clip(1e-12) / current.clip(1e-12))
        level_delta = 10 * np.log10(target.sum(1).clip(1e-12) / energy.clip(1e-12))
        shape = gaussian_filter(db - level_delta[:, None], (0.8, 2.4))
        gain = (0.32 + 0.68 * amount[:, None]) * 20 * np.tanh(shape / 18)
        gain += 0.55 * gaussian_filter1d(level_delta, 1.5).clip(-5, 5)[:, None]
        gain *= gate[:, None]
        opts = dict(fs=16000, nperseg=640, noverlap=480, nfft=1024)
        _, times, z = signal.stft(carrier, **opts)
        gain = np.pad(gain, ((0, len(times) - len(grid)), (0, 0)), mode="edge")
        _, eq = signal.istft(z * 10 ** (gain.T / 20), **opts)
        results.append((eq[: len(y)], carrier, f0) if capture else eq[: len(y)])
    return results
