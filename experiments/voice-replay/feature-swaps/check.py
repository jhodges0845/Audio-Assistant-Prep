"""Check the result matrix and compare each swap with the learned baseline."""

from pathlib import Path
import csv
from statistics import mean
from math import isfinite
from hashlib import sha256


def summarize(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 176
    variants = "learned pitch voicing_pitch noise energy voiced_shape unvoiced_shape shape shape_energy shape_energy_pitch all_aligned".split()
    for direction in ("Deep-to-bright", "Bright-to-deep"):
        group = {
            (r["id"], r["variant"]): r for r in rows if r["direction"] == direction
        }
        ids = sorted({i for i, _ in group})
        assert len(ids) == 8 and len(group) == 88
        print(direction)
        for name in variants:

            def values(key):
                return [float(group[i, name][key]) for i in ids]

            means = [mean(values(key)) for key in list(rows[0])[3:]]
            assert all(isfinite(x) and x >= 0 for x in means)
            wins = sum(
                float(group[i, name]["envelope_db"])
                < float(group[i, "learned"]["envelope_db"])
                for i in ids
            )
            print(f"{name:20}", *(f"{x:6.2f}" for x in means), wins)


if __name__ == "__main__":
    summarize("swaps.csv")
    for direction, digest in [
        (
            "Deep-to-bright",
            "d61527c4160321608739aac05801af7269d20896a040f7c611aaca924421022a",
        ),
        (
            "Bright-to-deep",
            "940ff9f562c326cf5090d68ec80ec53c705948e6f81fdd060f1eac678f84fd91",
        ),
    ]:
        path = Path(direction + "-ML-check.wav")
        if path.exists():
            assert sha256(path.read_bytes()).hexdigest() == digest, path
            print(path, "matches the reviewed ML reel")
