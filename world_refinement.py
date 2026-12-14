"""Optional WORLD pitch stabilization and band-limited consonant preservation."""
import numpy as np
from scipy import ndimage, signal


def stabilize_pitch(raw, refined):
    """Correct local octave outliers, then smooth within voiced segments only."""
    raw = np.asarray(raw, dtype=np.float64)
    refined = np.asarray(refined, dtype=np.float64)
    result = raw.copy()
    voiced = raw > 0
    edges = np.flatnonzero(np.diff(np.r_[False, voiced, False]))
    for lo, hi in zip(edges[::2], edges[1::2]):
        z = np.log2(raw[lo:hi])
        # Limit StoneMask changes to a fraction of a semitone.
        delta = np.log2(np.maximum(refined[lo:hi], 1) / raw[lo:hi])
        z += .35 * np.clip(delta, -1 / 12, 1 / 12)
        local = ndimage.median_filter(z, size=15, mode="nearest")
        offset = z - local
        octave = np.rint(offset)
        correction = (np.abs(octave) >= 1) & (np.abs(offset - octave) < .25)
        z[correction] -= octave[correction]
        z = ndimage.median_filter(z, size=5, mode="nearest")
        z = ndimage.gaussian_filter1d(z, sigma=2.5, mode="nearest")
        result[lo:hi] = 2 ** z
    return result


def preserve_consonants(original, converted, sample_rate, times, f0):
    """Replace only high-band noise during confidently unvoiced intervals.

    Never copy the original full-band waveform. Suppress blending near
    voiced frames and when low-band energy suggests a missed voiced sound.
    """
    if not np.any(f0 > 0):
        return converted.copy()
    sos = signal.butter(6, 3500, btype="highpass", fs=sample_rate, output="sos")
    high_original = signal.sosfiltfilt(sos, original)
    high_converted = signal.sosfiltfilt(sos, converted)
    low_original = original - high_original
    window = max(1, int(sample_rate * .015))
    energy = lambda a: ndimage.uniform_filter1d(a * a, size=window, mode="nearest")
    high_energy = np.maximum(energy(high_original), 0)
    low_energy = np.maximum(energy(low_original), 0)
    ratio = high_energy / (high_energy + low_energy + 1e-12)
    confidence = np.clip((ratio - .45) / .35, 0, 1)
    # Exclude at least 15 ms on either side of detected voicing.
    guarded = ndimage.maximum_filter1d((f0 > 0).astype(float), size=7)
    unvoiced = np.interp(np.arange(len(original)) / sample_rate, times,
                         1 - guarded, left=0, right=0)
    mask = .85 * ndimage.gaussian_filter1d(unvoiced * confidence,
                                           sigma=sample_rate * .002)
    mask *= unvoiced
    return converted + mask * (high_original - high_converted)
