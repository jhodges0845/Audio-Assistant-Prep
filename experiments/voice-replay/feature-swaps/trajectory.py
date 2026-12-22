"""Non-neural, source-only spectral trajectory mapping (research candidate).

The carrier retains the recorded waveform and timing using Praat PSOLA.
Training uses aligned paired speech; inference needs only source and numeric
profile. No neural network, target recording, transcript, or retrieval index.
"""

from pathlib import Path
import sys

import numpy as np
import parselmouth as pm
from parselmouth.praat import call
from scipy import signal, ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "r17"))
import previous as acoustic

FS = 16000
BANDS = acoustic.BANDS


def pitch_center(y):
    pitch = (
        pm.Sound(y, sampling_frequency=FS)
        .to_pitch(time_step=0.01, pitch_floor=55, pitch_ceiling=400)
        .selected_array["frequency"]
    )
    if not np.any(pitch > 0):
        raise ValueError("Expected voiced speech")
    return np.median(pitch[pitch > 0])


def carrier(y, ratio, cutoff):
    y = np.asarray(y, dtype=float)
    if y.ndim != 1 or len(y) < 640 or not np.isfinite(y).all():
        raise ValueError("Expected finite mono speech of at least 40 ms")
    if not 0.4 <= ratio <= 2.5 or not 20 <= cutoff <= 120:
        raise ValueError("Invalid pitch or filter settings")
    snd = pm.Sound(y, sampling_frequency=FS)
    manip = call(snd, "To Manipulation", 0.005, 55, 400)
    tier = call(manip, "Extract pitch tier")
    call(tier, "Multiply frequencies", 0, snd.duration, ratio)
    call([tier, manip], "Replace pitch tier")
    out = call(manip, "Get resynthesis (overlap-add)").values[0].copy()
    if len(out) != len(y):
        raise ValueError("Unexpected carrier length")
    return signal.sosfiltfilt(
        signal.butter(4, cutoff, "highpass", fs=FS, output="sos"), out
    )


def features(y, base):
    env, _, level = acoustic.features(y, FS)
    base_env = acoustic.features(base, FS)[0]
    level = 20 * np.log10(level.clip(1e-8))
    level -= np.percentile(level, 90)
    frame = np.c_[env[:, ::2], base_env[:, ::2], level]
    pad = np.pad(frame, ((8, 8), (0, 0)), mode="edge")
    context = np.column_stack(
        [frame]
        + [pad[8 + i : 8 + i + len(frame), :26] - frame[:, :26] for i in (-8, -3, 3, 8)]
    )
    return base_env, level, frame, context


def normalize(x, mean, scale):
    return ((x - mean) / scale).clip(-5, 5)


def membership(x, centers):
    distance = np.maximum(
        (x * x).sum(1)[:, None] + (centers * centers).sum(1) - 2 * x @ centers.T, 0
    )
    logits = -distance / 12
    probs = np.exp(logits - logits.max(1, keepdims=True))
    return probs / probs.sum(1, keepdims=True)


def predict(frame, context, model, variant):
    if variant == "pooled":
        return np.broadcast_to(model["pooled"], (len(frame), len(BANDS))).copy()
    x = frame if variant == "frame" else context
    if variant == "kernel":
        z = normalize(x, model["trajectory_mean"], model["trajectory_scale"])
        return predict(frame, context, model, "trajectory") + (
            np.cos(z @ model["projection"] + model["phase"]) @ model["kernel_coef"]
            + model["kernel_bias"]
        )
    z = normalize(x, model[variant + "_mean"], model[variant + "_scale"])
    out = z @ model[variant + "_coef"] + model[variant + "_bias"]
    if variant == "trajectory":
        out += membership(z[:, :26], model["centers"]) @ model["residual"]
    return np.ascontiguousarray(out)


def apply(base, level, change):
    freq, _, z = acoustic.spectrum(base, FS)
    # Bound both the gain and its temporal/frequency variation; preserve carrier
    # phase and frame energy, and fade corrections out on low-energy frames.
    gate = ndimage.gaussian_filter1d(np.clip((level + 40) / 20, 0, 1), 0.8)
    delta = 12 * np.tanh(ndimage.gaussian_filter(change, (0.85, 0.65)) / 12)
    gain = np.array([np.interp(freq, BANDS, row) for row in delta]).T
    gain *= gate * np.interp(freq, [0, 85, 170, 7000, 8000], [0, 0, 1, 1, 0])[:, None]
    adjusted = z * 10 ** (gain / 20)
    rms = np.sqrt(
        (abs(z) ** 2).sum(0).clip(1e-14) / (abs(adjusted) ** 2).sum(0).clip(1e-14)
    )
    adjusted *= ndimage.gaussian_filter1d(rms, 0.75)
    out = signal.istft(adjusted, FS, nperseg=640, noverlap=480, nfft=2048)[1][
        : len(base)
    ]
    if len(out) != len(base) or not np.isfinite(out).all():
        raise ValueError("Invalid render")
    return np.ascontiguousarray(out)


def convert(y, model):
    base = carrier(y, float(model["ratio"]), float(model["cutoff"]))
    _, level, frame, context = features(y, base)
    return {
        "pitch": base,
        **{
            variant: apply(base, level, predict(frame, context, model, variant))
            for variant in (
                ("pooled", "frame", "trajectory", "kernel")
                if "projection" in model
                else ("pooled", "frame", "trajectory")
            )
        },
    }


if __name__ == "__main__":
    import argparse
    from scipy.io import wavfile

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("profile", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--variant",
        choices=("pitch", "pooled", "frame", "trajectory", "kernel"),
        default="trajectory",
    )
    args = p.parse_args()
    rate, pcm = wavfile.read(args.source)
    if rate != FS or pcm.ndim != 1 or pcm.dtype != np.int16:
        p.error("Expected 16 kHz mono PCM16")
    with np.load(args.profile, allow_pickle=False) as model:
        out = convert(pcm.astype(float) / 32768, model)[args.variant]
    peak = abs(out).max()
    if peak == 0:
        raise ValueError("Silent output")
    with args.output.open("xb") as f:
        wavfile.write(f, FS, np.rint(out * 30000 / peak).astype("int16"))
