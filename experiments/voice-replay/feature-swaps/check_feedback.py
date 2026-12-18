"""Verify the previous control and summarize energy and periodicity."""

import csv
from statistics import mean

with open("feedback.csv") as f:
    rows = list(csv.DictReader(f))
with open("buzz.csv") as f:
    prev = {
        (r["direction"], r["id"]): float(r["envelope_db"])
        for r in csv.DictReader(f)
        if r["take"] == "filter"
    }
assert len(rows) == 128 and len(prev) == 32
for direction in ["Deep-to-bright", "Bright-to-deep"]:
    for label in ["filter", "first", "second", "reference"]:
        group = [r for r in rows if r["direction"] == direction and r["take"] == label]
        assert len(group) == len({r["id"] for r in group}) == 16
        if label == "filter":
            assert all(
                prev[direction, r["id"]] == float(r["envelope_db"]) for r in group
            )
        print(
            direction,
            label,
            *[
                round(mean(float(r[k]) for r in group), 2)
                for k in ["envelope_db", "db_0", "periodicity_400", "periodicity_1500"]
            ]
        )
        if label in ["first", "second"]:
            print(
                "Lower envelope error",
                sum(float(r["envelope_db"]) < prev[direction, r["id"]] for r in group),
            )
