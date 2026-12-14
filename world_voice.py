"""Experimental non-neural WORLD speech analysis/resynthesis provider.

No host or Pedalboard imports. All edits are applied to parameter arrays,
not the source recording. Mono dialogue is the intended input.
"""
from dataclasses import dataclass
from pathlib import Path
import math

import numpy as np


@dataclass(frozen=True)
class WorldProfile:
    name: str
    engine: str = "world"
    version: int = 1
    stabilized: bool = False
    pitch_semitones: float = 0
    target_pitch_hz: float | None = None
    formant_scale: float = 1.0
    intonation_scale: float = 1.0
    breathiness: float = 0.0
    spectral_tilt_db_octave: float = 0.0
    peak_dbfs: float = -3.0

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Profile name is required")
        if self.engine != "world" or type(self.version) is not int or self.version != 1:
            raise ValueError("Unsupported WORLD profile")
        if type(self.stabilized) is not bool:
            raise ValueError("stabilized must be boolean")
        for key, low, high in (
            ("pitch_semitones", -12, 12), ("formant_scale", .75, 1.35),
            ("intonation_scale", .5, 1.5), ("breathiness", -.3, .3),
            ("spectral_tilt_db_octave", -3, 3), ("peak_dbfs", -24, -1),
            ("target_pitch_hz", 75, 350),
        ):
            value = getattr(self, key)
            if key == "target_pitch_hz" and value is None:
                continue
            if type(value) not in (float, int) or not math.isfinite(value) or not low <= value <= high:
                raise ValueError(f"{key} must be between {low} and {high}")
        if self.target_pitch_hz is not None and self.pitch_semitones != 0:
            raise ValueError("Choose target pitch OR relative pitch shift")


def transform_parameters(f0, spectrum, aperiodicity, sample_rate, profile):
    """Independent pitch, smooth spectral-envelope warp and noise adjustment."""
    f0 = np.array(f0, dtype=np.float64, copy=True, order="C")
    sp = np.array(spectrum, dtype=np.float64, copy=True, order="C")
    ap = np.array(aperiodicity, dtype=np.float64, copy=True, order="C")
    voiced = f0 > 0
    if not voiced.any():
        return f0, sp, ap
    median = np.median(f0[voiced])
    center = profile.target_pitch_hz or median * 2 ** (profile.pitch_semitones / 12)
    f0[voiced] = np.clip(center * (f0[voiced] / median) ** profile.intonation_scale, 50, 600)
    frequencies = np.linspace(0, sample_rate / 2, sp.shape[1])
    # Warp envelope only on voiced frames; preserve unvoiced consonants.
    # Taper the displacement near Nyquist so no bins need extrapolation.
    if profile.formant_scale != 1:
        taper = np.clip((frequencies[-1] - frequencies) / (frequencies[-1] * .35), 0, 1)
        source_bins = frequencies * (1 + (1 / profile.formant_scale - 1) * taper)
        source_bins = np.clip(source_bins, 0, frequencies[-1])
        for i in np.flatnonzero(voiced):
            sp[i] = np.exp(np.interp(source_bins, frequencies, np.log(np.maximum(sp[i], 1e-16))))
    if profile.spectral_tilt_db_octave:
        octaves = np.log2(np.maximum(frequencies, 250) / 1000)
        gain = 10 ** (profile.spectral_tilt_db_octave * octaves / 10)
        sp[voiced] *= gain
    if profile.breathiness:
        # Adjust the harmonic/noise balance, principally above 1 kHz.
        weight = np.clip((frequencies - 1000) / 4000, 0, 1)
        b = profile.breathiness * weight
        existing = ap[voiced]
        ap[voiced] = np.clip(existing + np.where(b >= 0, (1 - existing) * b, existing * b), 1e-6, 1 - 1e-6)
    return f0, sp, ap


def render_world(samples, sample_rate, profile):
    """Render mono float64 speech with the original sample count."""
    x = np.array(samples, dtype=np.float64, copy=True, order="C")
    if x.ndim != 1 or x.size < sample_rate // 10 or not np.isfinite(x).all():
        raise ValueError("Provide at least 0.1 seconds of finite mono audio")
    if sample_rate not in (16000, 22050, 24000, 32000, 44100, 48000):
        raise ValueError("Use a supported sample rate (16–48 kHz)")
    if not np.any(x):
        return x
    try:
        import pyworld as pw
    except ImportError as exc:
        raise RuntimeError("Install the WORLD dependencies: pip install -r requirements-world.txt") from exc
    frame_period = 5.0
    f0, t = pw.dio(x, sample_rate, f0_floor=55, f0_ceil=600, frame_period=frame_period)
    refined = pw.stonemask(x, f0, t, sample_rate)
    if profile.stabilized:
        from world_refinement import stabilize_pitch, preserve_consonants
        f0 = stabilize_pitch(f0, refined)
    else:
        f0 = refined
    source_f0 = f0.copy()
    sp = pw.cheaptrick(x, f0, t, sample_rate, f0_floor=55)
    ap = pw.d4c(x, f0, t, sample_rate, fft_size=2 * (sp.shape[1] - 1))
    f0, sp, ap = transform_parameters(f0, sp, ap, sample_rate, profile)
    y = pw.synthesize(f0, sp, ap, sample_rate, frame_period=frame_period)
    y = np.pad(y[:x.size], (0, max(0, x.size - y.size)))
    if profile.stabilized:
        y = preserve_consonants(x, y, sample_rate, t, source_f0)
    if not np.isfinite(y).all():
        raise RuntimeError("WORLD returned nonfinite samples")
    peak = np.max(np.abs(y))
    if peak:
        y *= 10 ** (profile.peak_dbfs / 20) / peak
    return y


def process_world_wav(source, destination, profile):
    """Read PCM/float WAV using SciPy; export a new mono PCM16 WAV."""
    from scipy.io import wavfile

    source, destination = Path(source), Path(destination)
    if source.suffix.lower() != ".wav" or destination.suffix.lower() != ".wav":
        raise ValueError("Only WAV files are supported")
    if source.resolve() == destination.resolve() or destination.exists():
        raise FileExistsError("Choose a new output path")
    rate, data = wavfile.read(source)
    if data.dtype.kind == "u":
        midpoint = 2 ** (data.dtype.itemsize * 8 - 1)
        x = (data.astype(np.float64) - midpoint) / midpoint
    elif data.dtype.kind == "i":
        x = data.astype(np.float64) / 2 ** (data.dtype.itemsize * 8 - 1)
    elif data.dtype.kind == "f":
        x = data.astype(np.float64)
    else:
        raise ValueError("Unsupported WAV encoding")
    if x.ndim == 2 and x.shape[1] in (1, 2):
        x = x.mean(axis=1)
    y = render_world(x, rate, profile)
    pcm = np.rint(np.clip(y, -1, 1) * 32767).astype("<i2")
    with destination.open("xb") as stream:
        wavfile.write(stream, rate, pcm)
    return destination
