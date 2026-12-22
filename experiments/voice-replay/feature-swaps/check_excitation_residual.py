"""Check the full held-out matrix, overlap, and print sentence-weighted means."""

import csv
import math
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
METRICS = ["envelope_db", "periodicity_gap", "upper_band_gap_db", "delta_db"]
VARIANTS = ("pitch", "legacy", "kernel", "envelope", "excitation", "joint")


def load(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def main():
    rows = load(HERE / "excitation_residual.csv")
    ids = {r["id"] for r in rows}
    assert len(ids) == 24 and len(rows) == 288
    keys = {(r["direction"], r["id"], r["variant"]) for r in rows}
    assert keys == {(k, i, v) for k in ("0", "1") for i in ids for v in VARIANTS}
    previous = {
        r["id"]
        for stage in ("pilot", "expanded", "balance")
        for r in load(HERE / f"trajectory_{stage}.csv")
    }
    assert not ids & previous
    for k in ("0", "1"):
        for v in VARIANTS:
            values = [
                [float(r[c]) for c in METRICS]
                for r in rows
                if r["direction"] == k and r["variant"] == v
            ]
            assert all(math.isfinite(x) and x >= 0 for line in values for x in line)
            print(k, v, *(round(mean(col), 4) for col in zip(*values)))


if __name__ == "__main__":
    main()
