"""Host-independent dialogue rendering prototype."""
from dataclasses import dataclass
from pathlib import Path
import json
import math
import wave

import numpy as np
from pedalboard import Pedalboard, PitchShift, HighpassFilter, Compressor
from pedalboard.io import AudioFile


@dataclass(frozen=True)
class VoiceProfile:
    name: str
    pitch_semitones: float = 0
    highpass_hz: float = 70
    compression: bool = False
    peak_dbfs: float = -3
    version: int = 1

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Profile name is required")
        if type(self.version) is not int or self.version != 1:
            raise ValueError("Unsupported profile version")
        if type(self.compression) is not bool:
            raise ValueError("compression must be boolean")
        for key, low, high in (("pitch_semitones", -12, 12),
                               ("highpass_hz", 0, 300),
                               ("peak_dbfs", -24, -1)):
            value = getattr(self, key)
            if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
                raise ValueError(f"{key} must be between {low} and {high}")

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


def render_voice(samples, sample_rate, profile):
    """Return processed float32 audio (channels x frames), preserving length."""
    audio = np.array(samples, dtype=np.float32, copy=True)
    if audio.ndim != 2 or audio.shape[0] not in (1, 2) or not audio.shape[1]:
        raise ValueError("Expected nonempty mono or stereo audio")
    if not np.isfinite(audio).all() or not 8000 <= sample_rate <= 192000:
        raise ValueError("Invalid samples or unsupported sample rate")
    effects = []
    if profile.highpass_hz:
        effects.append(HighpassFilter(cutoff_frequency_hz=profile.highpass_hz))
    if profile.pitch_semitones:
        effects.append(PitchShift(semitones=profile.pitch_semitones))
    if profile.compression:
        effects.append(Compressor(threshold_db=-18, ratio=3))
    if effects:
        audio = Pedalboard(effects)(audio, sample_rate)
    peak = float(np.max(np.abs(audio)))
    if peak:
        audio *= 10 ** (profile.peak_dbfs / 20) / peak
    return audio


def process_wav(source, destination, profile):
    """Write a new PCM16 WAV; never replace an input or existing output."""
    source, destination = Path(source), Path(destination)
    if source.suffix.lower() != ".wav" or destination.suffix.lower() != ".wav":
        raise ValueError("Only WAV files are supported in this prototype")
    if source.resolve() == destination.resolve() or destination.exists():
        raise FileExistsError("Choose a new output path")
    with AudioFile(str(source)) as reader:
        if reader.num_channels not in (1, 2):
            raise ValueError("Only mono or stereo recordings are supported")
        rate = int(reader.samplerate)
        audio = reader.read(reader.frames)
    rendered = render_voice(audio, rate, profile)
    pcm = np.rint(np.clip(rendered.T, -1, 1) * 32767).astype("<i2")
    with destination.open("xb") as stream:
        with wave.open(stream, "wb") as writer:
            writer.setnchannels(rendered.shape[0])
            writer.setsampwidth(2)
            writer.setframerate(rate)
            writer.writeframes(pcm.tobytes())
    return destination
