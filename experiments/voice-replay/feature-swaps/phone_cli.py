"""Use only the fitted arrays, balance settings and one mono PCM16 WAV."""

import argparse
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from phone_model import convert


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("direction", choices=["deep-to-bright", "bright-to-deep"])
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--variant",
        choices=["control", "global", "phone", "context"],
        default="context",
    )
    args = parser.parse_args()
    k = int(args.direction == "bright-to-deep")
    root = Path(__file__).resolve().parent
    rate, y = wavfile.read(args.source)
    if rate != 16000 or y.ndim != 1 or y.dtype != np.int16:
        parser.error("Use 16 kHz mono PCM16 speech")
    with np.load(root / f"profile{k}.npz", allow_pickle=False) as profile, np.load(
        root / f"phones{k}.npz", allow_pickle=False
    ) as model:
        clips = convert(
            y.astype(float) / 32768,
            profile,
            k,
            np.loadtxt(root / f"balance{k}.txt"),
            model,
        )
    out = clips[["control", "global", "phone", "context"].index(args.variant)]
    if len(out) != len(y) or not np.isfinite(out).all() or out.std() == 0:
        raise ValueError("Invalid render")
    with args.output.open("xb") as f:
        wavfile.write(f, 16000, np.rint(out * (30000 / abs(out).max())).astype("int16"))


if __name__ == "__main__":
    main()
