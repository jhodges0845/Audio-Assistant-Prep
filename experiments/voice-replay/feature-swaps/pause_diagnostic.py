"""Research-only measurement of a declared internal pause in synthetic 16 kHz PCM.

No automatic silence detection, audio I/O, model changes, pass/fail threshold,
or change to the prospective diagnostic's locked metrics. Level is measured
in the renderer's existing output PCM16 units (its whole-clip peak is scaled).
"""
import numpy as np


_GUARD = 320  # Discard 20 ms at each end; never score transition ringing here.


def measure_declared_pause(source_pcm, rendered_pcm, start, stop):
    """Return interior sample count, absolute peak and RMS (integer PCM units).

    `[start, stop)` is a caller-declared, exactly silent internal source span;
    require active samples in both adjacent 20-ms windows. Do not infer that
    real speech pauses ought to be zero or that these values imply audibility.
    """
    if (type(source_pcm) is not bytes or type(rendered_pcm) is not bytes
            or len(source_pcm) != len(rendered_pcm) or len(source_pcm) % 2
            or not 1280 <= len(source_pcm) <= 960000):
        raise ValueError("expected matched immutable bounded mono PCM16")
    n = len(source_pcm) // 2
    if (type(start) is not int or type(stop) is not int
            or not _GUARD <= start < stop <= n - _GUARD
            or stop - start <= 2 * _GUARD):
        raise ValueError("expected a strictly internal pause with guarded interior")
    source = np.frombuffer(source_pcm, dtype="<i2")
    if (np.any(source[start:stop]) or not np.any(source[start-_GUARD:start])
            or not np.any(source[stop:stop+_GUARD])):
        raise ValueError("pause must be silent between two active source windows")
    interior = np.frombuffer(rendered_pcm, dtype="<i2")[start+_GUARD:stop-_GUARD]
    # 480,000 samples * 32768**2 fits exactly in int64 and float64; promote
    # before abs or multiplication (PCM16's negative full scale is asymmetric).
    x = interior.astype(np.int64)
    return {"samples": int(x.size), "peak_pcm16": int(np.abs(x).max()),
            "rms_pcm16": float(np.sqrt(np.sum(x*x, dtype=np.int64) / x.size))}
