"""Guarded waveform blend; the reverse strength is learned only from validation."""

import argparse, csv, json
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from highband_gate import FS, base_render, residual_render, correct


def choose_budget(rows):
    choices = (0, 0.25, 0.5, 0.75, 1)
    ids = {r["id"] for r in rows}
    keys = {(r["id"], float(r["variant"])) for r in rows}
    if (
        len(ids) != 24
        or len(rows) != 120
        or keys != {(i, g) for i in ids for g in choices}
        or any(str(r["direction"]) != "1" for r in rows)
    ):
        raise ValueError("Expected complete 24-sentence reverse validation matrix")

    def means(g):
        rs = [r for r in rows if float(r["variant"]) == g]
        return np.asarray(
            [
                np.mean([float(r[k]) for r in rs if r[k] != ""])
                for k in [
                    "envelope_db",
                    "periodicity_gap",
                    "voiced_upper_db",
                    "frication_db",
                ]
            ]
        )

    baseline = means(0)
    valid = []
    for g in choices[1:]:
        d = means(g) - baseline
        if (
            np.isfinite(d).all()
            and d[0] <= 0.05
            and d[1] <= 0
            and d[2] <= -0.15
            and d[3] <= 0
        ):
            valid.append((d[2], g))
    return min(valid)[1] if valid else 0


def interpolate(original, wet, fraction):
    if fraction not in (0, 0.25, 0.5, 0.75, 1):
        raise ValueError("Unsupported locked budget")
    if np.shape(original) != np.shape(wet):
        raise ValueError("Frame mismatch")
    if fraction == 0:
        return original
    if fraction == 1:
        return wet
    return np.ascontiguousarray(original + fraction * (wet - original))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "kernel", "residual", "highband", "lock", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    sr, pcm = wavfile.read(a.source)
    if sr != FS or pcm.ndim != 1 or pcm.dtype != np.int16:
        p.error("Expected mono 16 kHz PCM16")
    with open(a.lock) as f:
        lock = json.load(f)
    if (
        lock.get("schema") != 1
        or lock.get("forward") != 0
        or lock.get("reverse") not in (0, 0.25, 0.5, 0.75, 1)
    ):
        p.error("Invalid study selection")
    y = pcm.astype(float) / 32768
    with np.load(a.kernel, allow_pickle=False) as km, np.load(
        a.residual, allow_pickle=False
    ) as rm, np.load(a.highband, allow_pickle=False) as hm:
        ratio = float(km["ratio"])
        if not all(np.isclose(ratio, float(x["ratio"])) for x in (rm, hm)):
            p.error("Mismatch in profile direction")
        joint = residual_render(y, base_render(y, km)[1], rm, "joint")
        g = lock["forward"] if ratio > 1 else lock["reverse"]
        v = interpolate(joint, correct(joint, hm, "both"), g) if g else joint
    peak = abs(v).max()
    if not np.isfinite(peak) or peak <= 0:
        p.error("No finite nonzero output")
    with a.output.open("xb") as f:
        wavfile.write(f, FS, np.rint(30000 * v / peak).astype(np.int16))


if __name__ == "__main__":
    main()
