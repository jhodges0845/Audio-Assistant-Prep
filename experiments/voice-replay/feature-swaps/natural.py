"""Source-only rendering comparisons. Use the frozen acoustic profile."""

import parselmouth as pm
from parselmouth.praat import call
import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter, gaussian_filter1d
import pyworld as pw
from profile_infer import parameters


def alternatives(y, profile):
    f, spec, _, p, ap = parameters(y, profile)
    voiced = p > 0
    destination = np.exp(profile["y1"][84])
    ratio = destination / np.median(p[voiced])
    # Keep source pitch motion and voiced boundaries, shift the center.
    shifted = np.where(voiced, (p * ratio).clip(55, 390), 0)
    world = pw.synthesize(
        shifted, np.ascontiguousarray(spec), ap, 16000, frame_period=10
    )[: len(y)]
    snd = pm.Sound(y, sampling_frequency=16000)
    manip = call(snd, "To Manipulation", 0.005, 55, 380)
    tier = call(manip, "Extract pitch tier")
    call(tier, "Multiply frequencies", 0, snd.duration, ratio)
    call([tier, manip], "Replace pitch tier")
    carrier = call(manip, "Get resynthesis (overlap-add)").values[0].copy()[: len(y)]
    grid = np.arange(len(p)) * 0.01
    current = pw.cheaptrick(carrier, shifted, grid, 16000, fft_size=1024)
    # Apply a broad, soft-limited EQ to the pitch-shifted recording.
    diff = 10 * np.log10(spec.clip(1e-12) / current.clip(1e-12))
    diff = gaussian_filter(diff, (1.2, 4))
    amount = gaussian_filter1d(voiced.astype(float), 1.2)
    gain = (0.2 + 0.8 * amount[:, None]) * 15 * np.tanh(diff / 15)
    opts = dict(fs=16000, nperseg=640, noverlap=480, nfft=1024)
    _, t, z = signal.stft(carrier, **opts)
    if len(t) > len(gain):
        gain = np.pad(gain, ((0, len(t) - len(gain)), (0, 0)), mode="edge")
    _, eq = signal.istft(z * 10 ** (gain.T / 20), **opts)
    return world, eq[: len(y)]
