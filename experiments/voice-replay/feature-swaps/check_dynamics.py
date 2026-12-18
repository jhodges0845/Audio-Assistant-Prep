"""Check coverage, decomposition and directional means."""

import csv
from statistics import mean
from math import isfinite


def load(name):
    with open(name) as f:
        return list(csv.DictReader(f))


rows = load("dynamics.csv")
exc = load("excitation.csv")
assert len(exc) == 56
for r in rows:
    assert (
        abs(sum(float(r[t + "_pct"]) for t in ("mean", "spread", "trajectory")) - 100)
        < 0.00001
    )
    assert all(isfinite(float(v)) for v in list(r.values())[4:])
for direction in ["Deep-to-bright", "Bright-to-deep"]:
    for target in ["raw", "mapped"]:
        for frames in ["all", "voiced", "interior"]:
            g = [
                r
                for r in rows
                if (r["direction"], r["target"], r["frames"])
                == (direction, target, frames)
            ]
            if frames == "all":
                assert len(g) == len(set(r["id"] for r in g)) == 28
            print(
                direction,
                target,
                frames,
                len(g),
                *[round(mean(float(r[c]) for r in g), 3) for c in list(rows[0])[5:]]
            )
    g = [r for r in exc if r["direction"] == direction]
    assert len(g) == len(set(r["id"] for r in g)) == 28
    print(
        direction,
        "excitation",
        *[round(mean(float(r[c]) for r in g), 3) for c in list(exc[0])[2:]]
    )
