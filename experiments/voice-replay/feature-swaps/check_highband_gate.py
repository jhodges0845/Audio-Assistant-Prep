"""Validate all candidate-control pairings, disjoint IDs and fixed acoustic guards."""

from pathlib import Path
from statistics import mean
import math
from check_excitation_residual import load

HERE = Path(__file__).resolve().parent
METRICS = (
    "envelope_db",
    "periodicity_gap",
    "voiced_upper_db",
    "frication_db",
    "delta_db",
)
VARIANTS = (
    "pitch",
    "legacy",
    "kernel",
    "envelope",
    "excitation",
    "joint",
    "voiced",
    "fricative",
    "both",
)


def main():
    rows = load(HERE / "highband_gate.csv")
    ids = {r["id"] for r in rows}
    assert len(ids) == 24 and len(rows) == 432
    index = {(r["direction"], r["id"], r["variant"]): r for r in rows}
    assert set(index) == {(k, i, v) for k in ("0", "1") for i in ids for v in VARIANTS}
    prior = [
        "trajectory_pilot",
        "trajectory_expanded",
        "trajectory_balance",
        "excitation_residual",
    ]
    assert not ids & {r["id"] for p in prior for r in load(HERE / (p + ".csv"))}
    for k in ("0", "1"):
        for i in ids:
            frame_counts = {int(index[k, i, v]["frication_frames"]) for v in VARIANTS}
            assert len(frame_counts) == 1 and min(frame_counts) > 0
        means = {}
        for v in VARIANTS:
            values = [[float(index[k, i, v][m]) for i in sorted(ids)] for m in METRICS]
            assert all(math.isfinite(z) and z >= 0 for xs in values for z in xs)
            means[v] = list(map(mean, values))
            print(k, v, *(round(n, 4) for n in means[v]))
        d = [x - b for x, b in zip(means["both"], means["joint"])]
        # Predeclared objective gate, not a requirement for storing negative evidence.
        print(
            k,
            "both vs joint",
            *(round(n, 4) for n in d),
            "passes proxy gate:",
            d[0] <= 0.05 and d[1] <= 0.005 and d[2] < 0 and d[3] < 0
        )


if __name__ == "__main__":
    main()
