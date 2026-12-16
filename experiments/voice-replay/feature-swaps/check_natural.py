"""Compare candidate accuracy against the prior run and summarize pitch motion."""

import csv
from statistics import mean

with open("natural.csv") as f:
    rows = list(csv.DictReader(f))
with open("profile.csv") as f:
    prev = {
        (r["direction"], r["id"]): float(r["envelope_db"])
        for r in csv.DictReader(f)
        if r["reference"] == "timing3" and r["model"] == "candidate"
    }
assert len(rows) == 128 and len(prev) == 32
for direction in ["Deep-to-bright", "Bright-to-deep"]:
    for label in ["profile", "source_motion", "overlap_add", "reference"]:
        group = [r for r in rows if r["direction"] == direction and r["take"] == label]
        assert len(group) == len({r["id"] for r in group}) == 16
        if label == "profile":
            assert all(
                prev[direction, r["id"]] == float(r["envelope_db"]) for r in group
            )
        print(
            direction,
            label,
            *[round(mean(float(r[k]) for r in group), 2) for k in list(rows[0])[3:]]
        )
