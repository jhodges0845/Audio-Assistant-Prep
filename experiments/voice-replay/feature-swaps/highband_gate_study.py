"""Fixed high-band ablations; no target-side input until rendering completes."""

import csv
from multiprocessing import Pool
import numpy as np
from sklearn.linear_model import Ridge
from trajectory import normalize, acoustic, FS
from excitation_residual_study import (
    s,
    known,
    pilot,
    expanded,
    third,
    holdout as fourth,
    training,
    select_holdout,
    legacy,
)
from excitation_residual import base_render, render
from highband_gate import observations, correct
from buzz import measure

holdout = select_holdout(
    20261226, known | set(pilot) | set(expanded) | set(third) | set(fourth)
)
metrics = (
    "envelope_db",
    "periodicity_gap",
    "voiced_upper_db",
    "frication_db",
    "delta_db",
)
variants = (
    "pitch",
    "legacy",
    "kernel",
    "envelope",
    "excitation",
    "joint",
    "voiced",
    "fricative",
    "both",
)


def one(task):
    k, i, fit = task
    src, dst = (s.source, s.target) if k == 0 else (s.target, s.source)
    y = s.wav(src[i])
    with np.load(f"trajectory{k}.npz", allow_pickle=False) as m:
        pitch, base = base_render(y, m)
    with np.load(f"excitation{k}.npz", allow_pickle=False) as m:
        joint = render(y, base, m, "joint")
        if not fit:
            vs = {n: render(y, base, m, n) for n in ("envelope", "excitation")}
    if not fit:
        with np.load(f"highband{k}.npz", allow_pickle=False) as m:
            vs.update(
                {n: correct(joint, m, n) for n in ("voiced", "fricative", "both")}
            )
        with np.load(f"profile{k}.npz", allow_pickle=False) as p, np.load(
            f"phones{k}.npz", allow_pickle=False
        ) as ph:
            vs.update(
                pitch=pitch,
                kernel=base,
                joint=joint,
                legacy=legacy(y, p, k, np.loadtxt(f"balance{k}.txt"), ph)[3],
            )
    ref = s.wav(dst[i])
    a, b = acoustic.features(y, FS), acoustic.features(ref, FS)
    _, hi, _, _, _, _, _ = observations(ref)
    goal = s.align(a, (np.c_[b[0], hi], b[1]))
    active = a[2] > 0.035 * a[2].max()
    x, hj, level, voiced, fr, _, _ = observations(joint)
    sig = active & (level > -34) & (fr > 0.25)
    raw = measure(ref)
    if fit:
        return (
            x[sig],
            (goal[sig, -1] - hj[sig]).clip(-12, 12),
            raw[8] - measure(joint)[8],
        )
    if not sig.any():
        # Explicit coverage: no silence substitution / missing-value scoring.
        raise ValueError(f"No frication-proxy frames on held-out ID {i}")
    adj = active[1:] & active[:-1]
    rows = []
    for name in variants:
        v = vs[name]
        assert len(v) == len(y) and np.isfinite(v).all() and v.std() > 0
        out = acoustic.features(v, FS)[0]
        stats = measure(np.ascontiguousarray(v))
        rh = observations(v)[1]
        vals = [
            abs(out[active] - goal[active, :52]).mean(),
            abs(stats[7] - raw[7]),
            abs(stats[8] - raw[8]),
            abs(rh[sig] - goal[sig, -1]).mean(),
            abs(np.diff(out - goal[:, :52], axis=0)[adj]).mean(),
        ]
        rows.append([k, i, name, int(sig.sum())] + [round(float(z), 6) for z in vals])
    return rows


def main():
    with Pool(3) as pool:
        for k in (0, 1):
            data = pool.map(one, [(k, i, True) for i in training])
            x, y, offset = zip(*data)
            x, y = np.concatenate(x), np.concatenate(y)
            mean, scale = x.mean(0), x.std(0).clip(0.01)
            ridge = Ridge(alpha=350).fit(normalize(x, mean, scale), y)
            with np.load(f"trajectory{k}.npz", allow_pickle=False) as m:
                ratio = float(m["ratio"])
            np.savez(
                f"highband{k}.npz",
                ratio=ratio,
                mean=mean,
                scale=scale,
                coef=ridge.coef_,
                bias=ridge.intercept_,
                voiced_db=np.median(offset),
            )
            print(k, len(y), float(np.median(offset)), flush=True)
        groups = pool.map(one, [(k, i, False) for k in (0, 1) for i in holdout])
    with open("highband_gate.csv", "x", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["direction", "id", "variant", "frication_frames", *metrics])
        for rows in groups:
            w.writerows(rows)


if __name__ == "__main__":
    main()
