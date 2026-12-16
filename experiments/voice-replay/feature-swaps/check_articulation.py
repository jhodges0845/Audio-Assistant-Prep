"""Verify the previous control and summarize band balance."""

import csv
from statistics import mean

with open("articulation.csv") as f:
    rows = list(csv.DictReader(f))
with open("presence.csv") as f:
    prev = {
        (r["direction"], r["id"]): float(r["envelope_db"])
        for r in csv.DictReader(f)
        if r["take"] == "balance"
    }
assert len(rows) == 128 and len(prev) == 32
for direction in ["Deep-to-bright", "Bright-to-deep"]:
    for label in ["balance", "unvoiced", "upper", "reference"]:
        group = [r for r in rows if r["direction"] == direction and r["take"] == label]
        assert len(group) == len({r["id"] for r in group}) == 16
        if label == "balance":
            assert all(
                prev[direction, r["id"]] == float(r["envelope_db"]) for r in group
            )
        print(
            direction,
            label,
            *[
                round(mean(float(r[k]) for r in group), 2)
                for k in ["envelope_db", "band_mae_db", "delta_900", "delta_1800"]
            ]
        )
        if label in ["unvoiced", "upper"]:
            print(
                "Lower envelope error",
                sum(float(r["envelope_db"]) < prev[direction, r["id"]] for r in group),
            )
