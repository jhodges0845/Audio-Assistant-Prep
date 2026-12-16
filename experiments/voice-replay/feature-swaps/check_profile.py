"""Validate paired test coverage and report unweighted sentence means."""

import csv
from statistics import mean
from math import isfinite

with open("profile.csv") as f:
    rows = list(csv.DictReader(f))
assert len(rows) == 128
for ref in ["timing3", "raw"]:
    for direction in ["Deep-to-bright", "Bright-to-deep"]:
        for split in ["fresh", "development"]:
            pair = {}
            for model in ["prior", "candidate"]:
                group = {
                    r["id"]: r
                    for r in rows
                    if (r["reference"], r["direction"], r["split"], r["model"])
                    == (ref, direction, split, model)
                }
                assert len(group) == 8
                pair[model] = group
                metrics = [
                    mean(float(r[key]) for r in group.values())
                    for key in list(rows[0])[5:]
                ]
                assert all(map(isfinite, metrics))
                print(ref, direction, split, model, *[round(x, 3) for x in metrics])
            assert pair["prior"].keys() == pair["candidate"].keys()
            print(
                "Envelope wins",
                sum(
                    float(pair["candidate"][i]["envelope_db"]) < float(r["envelope_db"])
                    for i, r in pair["prior"].items()
                ),
            )
