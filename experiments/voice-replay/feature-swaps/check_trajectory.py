"""Validate the committed experiment matrices without audio or dependencies."""

from collections import defaultdict
import csv
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent


def check(name, variants):
    groups = defaultdict(dict)
    with (ROOT / name).open(newline="") as f:
        for row in csv.DictReader(f):
            k, i, v = row.pop("direction"), row.pop("id"), row.pop("variant")
            numbers = {key: float(n) for key, n in row.items()}
            assert k in ("0", "1") and v in variants
            assert v not in groups[k, i] and all(map(math.isfinite, numbers.values()))
            groups[k, i][v] = numbers
    assert len(groups) == 48
    assert all(set(g) == set(variants) for g in groups.values())
    ids = [{i for k, i in groups if k == direction} for direction in ("0", "1")]
    assert len(ids[0]) == 24 and ids[0] == ids[1]
    for k in ("0", "1"):
        for v in variants:
            data = [g[v] for (d, _), g in groups.items() if d == k]
            print(name, k, v, {c: round(mean(r[c] for r in data), 3) for c in data[0]})
    return ids[0]


if __name__ == "__main__":
    pilot = check(
        "trajectory_pilot.csv", ("pitch", "pooled", "frame", "trajectory", "legacy")
    )
    expanded = check(
        "trajectory_expanded.csv",
        ("pitch", "pooled", "frame", "trajectory", "kernel", "legacy"),
    )
    balanced = check("trajectory_balance.csv", ("kernel", "balanced"))
    assert not pilot & expanded and not pilot & balanced and not expanded & balanced
