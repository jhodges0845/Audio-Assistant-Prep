"""Report paired diagnostics with no third-party dependencies."""

import csv
from statistics import mean
from math import isfinite
from pathlib import Path
from hashlib import sha256

with open("clarity.csv") as f:
    rows = list(csv.DictReader(f))
assert len(rows) == 144
for name, digest in [
    (
        "Deep-to-bright",
        "f562c04efcfe3454979ab36962f5809e32c02b1ee7f144466b2cefc5ca717103",
    ),
    (
        "Bright-to-deep",
        "c5501a81f8c4eb9b4a5c8323f076c2840e7c66e4f6bc0730057ac757243812bb",
    ),
]:
    path = Path(name + "-recheck.wav")
    if path.exists():
        assert sha256(path.read_bytes()).hexdigest() == digest
    for take in "234":
        for version in ["original", "continuous", "shelf"]:
            group = [
                r
                for r in rows
                if r["direction"] == name
                and r["take"] == take
                and r["version"] == version
            ]
            assert len(group) == len(set(r["id"] for r in group)) == 8
            scores = [
                mean(float(r[key]) for r in group)
                for key in ["step95_db", "high_balance_delta_db", "envelope_db"]
            ]
            assert all(map(isfinite, scores))
            print(name, take, version, *[round(x, 2) for x in scores])
