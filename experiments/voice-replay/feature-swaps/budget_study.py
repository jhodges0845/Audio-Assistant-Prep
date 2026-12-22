"""Select a reverse-only gate on validation; evaluate exactly once on disjoint test texts."""

import argparse, csv, json
from pathlib import Path
from multiprocessing import Pool
import numpy as np

from highband_gate_study import (
    s,
    known,
    pilot,
    expanded,
    third,
    fourth,
    holdout as fifth,
    select_holdout,
    legacy,
    base_render,
    render,
    correct,
    observations,
    measure,
    acoustic,
    FS,
    metrics,
)
from budget_gate import choose_budget, interpolate

excluded = known | set(pilot) | set(expanded) | set(third) | set(fourth) | set(fifth)
validation = select_holdout(20261227, excluded)
sixth = select_holdout(20261228, excluded | set(validation))
CANDIDATES = (0, 0.25, 0.5, 0.75, 1)
HEADER = ["direction", "id", "variant", "frication_frames", *metrics]


def one(task):
    k, i, stage, amount = task
    src, dst = (s.source, s.target) if k == 0 else (s.target, s.source)
    y = s.wav(src[i])
    with np.load(f"trajectory{k}.npz", allow_pickle=False) as km:
        pitch, kernel = base_render(y, km)
    with np.load(f"excitation{k}.npz", allow_pickle=False) as rm:
        joint = render(y, kernel, rm, "joint")
    with np.load(f"highband{k}.npz", allow_pickle=False) as hm:
        full = correct(joint, hm, "both")
    if stage == "validate":
        vs = {str(g): interpolate(joint, full, g) for g in CANDIDATES}
    else:
        with np.load(f"profile{k}.npz", allow_pickle=False) as p, np.load(
            f"phones{k}.npz", allow_pickle=False
        ) as ph:
            old = legacy(y, p, k, np.loadtxt(f"balance{k}.txt"), ph)[3]
        vs = {
            "pitch": pitch,
            "legacy": old,
            "kernel": kernel,
            "joint": joint,
            "full": full,
            "selected": interpolate(joint, full, amount),
        }
    # Alignment, masks and reference features are evaluation-only.
    ref = s.wav(dst[i])
    a, b = acoustic.features(y, FS), acoustic.features(ref, FS)
    hi = observations(ref)[1]
    goal = s.align(a, (np.c_[b[0], hi], b[1]))
    active = a[2] > 0.035 * a[2].max()
    adj = active[1:] & active[:-1]
    _, _, level, _, fr, _, _ = observations(joint)
    sig = active & (level > -34) & (fr > 0.25)
    raw = measure(ref)
    rows = []
    for name, v in vs.items():
        assert len(v) == len(y) and np.isfinite(v).all() and v.std() > 0
        out = acoustic.features(v, FS)[0]
        stats = measure(np.ascontiguousarray(v))
        rh = observations(v)[1]
        vals = [
            abs(out[active] - goal[active, :52]).mean(),
            abs(stats[7] - raw[7]),
            abs(stats[8] - raw[8]),
            abs(rh[sig] - goal[sig, -1]).mean() if sig.any() else None,
            abs(np.diff(out - goal[:, :52], axis=0)[adj]).mean(),
        ]
        rows.append(
            [k, i, name, int(sig.sum())]
            + [round(float(v), 6) if v is not None else "" for v in vals]
        )
    return rows


def save(path, groups):
    with Path(path).open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(HEADER)
        for g in groups:
            writer.writerows(g)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["validate", "test"])
    stage = p.parse_args().stage
    if stage == "validate":
        with Pool(3) as pool:
            rows = pool.map(one, [(1, i, "validate", 0) for i in validation])
        save("budget_validation.csv", rows)
        with open("budget_validation.csv", newline="") as f:
            records = list(csv.DictReader(f))
        chosen = choose_budget(records)
        lock = {
            "schema": 1,
            "forward": 0,
            "reverse": chosen,
            "validation_ids": validation,
            "validation_seed": 20261227,
            "test_seed": 20261228,
        }
        with open("budget_lock.json", "x") as f:
            json.dump(lock, f, indent=2)
            f.write("\n")
        print("Locked", chosen, flush=True)
    else:
        with open("budget_lock.json") as f:
            lock = json.load(f)
        with open("budget_validation.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        if (
            lock["forward"] != 0
            or lock["reverse"] != choose_budget(rows)
            or lock["validation_ids"] != validation
        ):
            raise ValueError("Selection lock does not match validation evidence")
        with Pool(3) as pool:
            rows = pool.map(
                one,
                [
                    (k, i, "test", lock["reverse"] if k else 0)
                    for k in (0, 1)
                    for i in sixth
                ],
            )
        save("budget_test.csv", rows)


if __name__ == "__main__":
    main()
