"""Validate all paired scores and reproduce the development and unseen comparisons."""

import csv
from statistics import mean
from math import isfinite


def read(name):
    with open(name + ".csv") as f:
        return list(csv.DictReader(f))


rows = read("phone_scores")
words = read("phone_words")
training = read("phone_train")
assert len(training) == 120 and len(rows) == 224
assert not {r["id"] for r in training} & {r["id"] for r in rows}
assert all(isfinite(float(v)) for r in rows for v in list(r.values())[4:])
for k, name in enumerate(["Deep-to-bright", "Bright-to-deep"]):
    for split, n in [("development", 16), ("unseen", 12)]:
        groups = {}
        for variant in ("control", "global", "phone", "context"):
            group = {
                r["id"]: r
                for r in rows
                if (r["direction"], r["split"], r["variant"]) == (name, split, variant)
            }
            assert len(group) == n
            groups[variant] = group
            assert group.keys() == groups["control"].keys()
            wins = sum(
                float(r["raw_db"]) < float(groups["control"][i]["raw_db"])
                for i, r in group.items()
            )
            print(
                name,
                split,
                variant,
                round(mean(float(r["raw_db"]) for r in group.values()), 3),
                wins,
            )
    w = [r for r in words if int(r["k"]) == k and r["id"] in group]
    assert {r["id"] for r in w} == set(group)
    for variant in groups:
        errors = [abs(float(r["delta_" + variant])) for r in w]
        wins = sum(e < abs(float(r["delta_control"])) for e, r in zip(errors, w))
        print(name, variant, len(w), round(mean(errors), 3), wins)
