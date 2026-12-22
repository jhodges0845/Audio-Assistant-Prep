"""Shuffle the expanded and balance reels for a later private acceptance pass.

Run from expanded-work after both studies. The source is used only to recover
clip lengths; this script never changes the renditions. Never commit the output.
"""

import json
from pathlib import Path
import secrets
import numpy as np
from scipy.io import wavfile
import study as s

ROOT = Path("trajectory-audition-private")
GAP = 11200
rng = secrets.SystemRandom()


def shuffle(path, k, i, names):
    rate, pcm = wavfile.read(path)
    n = len(s.wav((s.source, s.target)[k][i]))
    target_n = len(s.wav((s.target, s.source)[k][i]))
    lengths = [n] * (len(names) - 1) + [target_n]
    if (
        rate != 16000
        or pcm.dtype != np.int16
        or pcm.ndim != 1
        or len(pcm) != sum(lengths) + len(names) * GAP
    ):
        raise ValueError(f"Unexpected reel format: {path}")
    clips = []
    pos = 0
    for length in lengths:
        clips.append(pcm[pos : pos + length])
        pos += length + GAP
    order = list(range(len(clips)))
    rng.shuffle(order)
    out = np.concatenate(
        [part for j in order for part in (clips[j], np.zeros(GAP, dtype=np.int16))]
    )
    dest = ROOT / path.name
    with dest.open("xb") as f:
        wavfile.write(f, rate, out)
    return {
        "file": dest.name,
        "direction": k,
        "id": i,
        "order": [names[j] for j in order],
    }


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=False)
    records = []
    for kind, names in (
        ("trajectory", ["source", "legacy", "pitch", "kernel", "natural target"]),
        ("balance", ["source", "kernel", "balanced", "natural target"]),
    ):
        paths = sorted(Path(".").glob(f"{kind}-[01]-*.wav"))
        if len(paths) != (4 if kind == "trajectory" else 2):
            raise ValueError(f"Expected complete {kind} reel matrix")
        for path in paths:
            _, k, i = path.stem.split("-")
            records.append(shuffle(path, int(k), i, names))
    with (ROOT / "private-key.json").open("x") as f:
        json.dump(records, f, indent=2)
    print(
        "Prepared shuffled private reels; keep private-key.json hidden until ratings."
    )
