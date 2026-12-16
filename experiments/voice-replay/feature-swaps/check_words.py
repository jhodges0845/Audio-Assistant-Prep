"""Check the key claims against approximate boundaries and the saved measurements."""

import io, base64, json, csv
from pathlib import Path
from scipy.io import wavfile
from scipy import signal
import numpy as np


def ranges(take, index):
    x = wavfile.read(io.BytesIO(base64.b64decode(take["audio"])))[1] / 32768.0
    start, end = take["bounds"][index - 1 : index + 1]
    values = []
    for a in [-4, 0, 4]:
        for b in [-4, 0, 4]:
            f, _, z = signal.stft(
                x[(start + a) * 160 : (end + b) * 160],
                16000,
                nperseg=400,
                noverlap=320,
                nfft=512,
            )
            power = (abs(z) ** 2).sum(1)
            values.append(
                10 * np.log10(power[(f >= 3200) & (f < 5200)].sum() / power.sum())
            )
    return min(values), max(values)


with open("word_bands.csv") as f:
    rows = list(csv.DictReader(f))
assert len(rows) == 312
for d in ["Deep-to-bright", "Bright-to-deep"]:
    group = [r for r in rows if r["direction"] == d]
    assert len({(r["version"], r["word_index"]) for r in group}) == 156
    for row in group:
        delta = [float(v) for k, v in row.items() if k.startswith("delta_")]
        assert abs(np.mean(np.abs(delta)) - float(row["mean_abs_gap_db"])) < 0.00051
        if row["version"] == "Target":
            assert not any(delta)
if Path("word_data.json").exists():
    for group in json.loads(Path("word_data.json").read_text())["data"]:
        for idx in [4, 5, 6, 10, 11]:
            lo, hi = ranges(group[0], idx)
            a, b = ranges(group[4], idx)
            print(idx, round(lo - b, 1), round(hi - a, 1))
            if idx in (6, 10, 11):
                assert (lo - b) * (hi - a) > 0
