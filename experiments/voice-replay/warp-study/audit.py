"""Replay the neutral-fallback decision from numeric per-text errors."""
import csv
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
METRICS = ("hnr", "periodicity", "envelope", "frication", "clip")


def matrix(stage):
    groups = {}
    controls = ("previous", "0.5", "1.0") if stage == "validation" else ("previous", "0", "legacy", "pitch")
    prefix = "v" if stage == "validation" else "t"
    expected = {f"{prefix}{i:02}" for i in range(1, 25)}
    with (HERE / f"{stage}.csv").open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["id", "dir", "variant", *METRICS]:
            raise ValueError("Unexpected evidence schema")
        for row in reader:
            key = (int(row["dir"]), row["variant"], row["id"])
            values = [float(row[name]) for name in METRICS]
            if key in groups or not np.isfinite(values).all() or min(values) < 0 or not values[-1].is_integer():
                raise ValueError("Invalid or duplicate evidence")
            groups[key] = values
    if set(groups) != {(k, c, i) for k in range(2) for c in controls for i in expected}:
        raise ValueError("Incomplete paired design")
    return {(k, c): np.asarray([groups[k, c, i] for i in sorted(expected)]) for k in range(2) for c in controls}


def main():
    val, test = matrix("validation"), matrix("test")
    draws = np.random.default_rng(984).integers(0, 24, (10000, 24))
    for k in range(2):
        feasible = []
        for amount in ("0.5", "1.0"):
            d = val[k, amount] - val[k, "previous"]
            u = np.quantile(d[draws].mean(axis=1), 0.975, axis=0)
            if u[0] <= .1 and u[1] <= .002 and u[2] < 0 and u[3] <= .1 and np.max(d[:,4]) <= 0:
                feasible.append((d[:,2].mean(), float(amount)))
            print(k, amount, "mean", np.round(d.mean(axis=0), 5), "upper", np.round(u, 5))
        if feasible or not np.array_equal(test[k, "previous"], test[k, "0"]):
            raise ValueError("Evidence no longer supports the published neutral decision")
        for control in ("legacy", "pitch"):
            print(k, control, "test means", np.round(test[k, control].mean(axis=0), 5))
    print("Both directions selected bypass on validation. No nonzero held-out effect estimated.")


if __name__ == "__main__":
    main()
