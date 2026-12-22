"""Validate complete validation/test matrices and summarize sentence-level differences."""

from pathlib import Path
import csv, json
from statistics import mean
from check_highband_gate import METRICS
from budget_gate import choose_budget

HERE = Path(__file__).resolve().parent


def load(n):
    with (HERE / n).open() as f:
        return list(csv.DictReader(f))


def main():
    val = load("budget_validation.csv")
    test = load("budget_test.csv")
    lock = json.loads((HERE / "budget_lock.json").read_text())
    assert choose_budget(val) == lock["reverse"] and lock["forward"] == 0
    vi = {r["id"] for r in val}
    ti = {r["id"] for r in test}
    past = {
        r["id"]
        for name in (
            "trajectory_pilot",
            "trajectory_expanded",
            "trajectory_balance",
            "excitation_residual",
            "highband_gate",
        )
        for r in load(name + ".csv")
    }
    assert (
        vi == set(lock["validation_ids"])
        and len(vi) == len(ti) == 24
        and not vi & ti
        and not (vi | ti) & past
    )
    vs = ("pitch", "legacy", "kernel", "joint", "full", "selected")
    index = {(r["direction"], r["id"], r["variant"]): r for r in test}
    assert len(test) == 288 and set(index) == {
        (k, i, v) for k in ("0", "1") for i in ti for v in vs
    }
    for k in ("0", "1"):
        for v in vs:
            rs = [index[k, i, v] for i in sorted(ti)]
            print(
                k,
                v,
                *[
                    round(mean(float(r[m]) for r in rs if r[m] != ""), 5)
                    for m in METRICS
                ]
            )
        for i in ti:
            assert len({index[k, i, v]["frication_frames"] for v in vs}) == 1
            for v in vs:
                r = index[k, i, v]
                assert (r["frication_db"] == "") == (int(r["frication_frames"]) == 0)
            if k == "0":
                assert all(
                    index[k, i, "selected"][m] == index[k, i, "joint"][m]
                    for m in METRICS
                )
        for m in METRICS:
            ds = [
                float(index[k, i, "selected"][m]) - float(index[k, i, "joint"][m])
                for i in sorted(ti)
                if index[k, i, "joint"][m] != ""
            ]
            print(
                k,
                m,
                "delta / improved / eligible",
                round(mean(ds), 5),
                sum(x < 0 for x in ds),
                len(ds),
            )


if __name__ == "__main__":
    main()
