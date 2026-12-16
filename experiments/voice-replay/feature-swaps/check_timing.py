"""Validate timing runs and summarize active intervals and acoustic trade-offs."""

import csv
from statistics import mean
from math import isfinite

with open("timing.csv") as f:
    rows = list(csv.DictReader(f))
assert len(rows) == 48
for direction in ("Deep-to-bright", "Bright-to-deep"):
    ids = {r["id"] for r in rows if r["direction"] == direction}
    assert len(ids) == 8
    for variant in ("continuous", "bounded", "strong"):
        group = [
            r for r in rows if r["direction"] == direction and r["variant"] == variant
        ]
        assert len(group) == 8 and {r["id"] for r in group} == ids
        stats = [mean(float(r[key]) for r in group) for key in list(rows[0])[3:]]
        assert all(map(isfinite, stats))
        print(direction, variant, *[round(x, 3) for x in stats])
