"""Fit a small residual on existing training data; score a fresh predeclared holdout."""

import csv
from multiprocessing import Pool
import numpy as np
from sklearn.linear_model import Ridge
from trajectory_study import s, known, pilot, expanded, select_holdout, legacy
from trajectory import FS, acoustic, normalize
from trajectory_balance_study import holdout as third
from excitation_residual import base_render, inputs, contrast, render
from buzz import measure

holdout = select_holdout(20261225, known | set(pilot) | set(expanded) | set(third))
training = sorted(
    np.random.default_rng(1181).choice(sorted(s.train), 64, replace=False)
)


def make(task):
    k, i, fit = task
    src, dst = [s.source, s.target][:: 1 if k == 0 else -1]
    y = s.wav(src[i])
    with np.load(f"trajectory{k}.npz", allow_pickle=False) as m:
        pitch, base = base_render(y, m)
    if not fit:
        with np.load(f"excitation{k}.npz", allow_pickle=False) as m:
            variants = {
                v: render(y, base, m, v) for v in ("envelope", "excitation", "joint")
            }
        with np.load(f"profile{k}.npz", allow_pickle=False) as p, np.load(
            f"phones{k}.npz", allow_pickle=False
        ) as ph:
            variants.update(
                pitch=pitch,
                kernel=base,
                legacy=legacy(y, p, k, np.loadtxt(f"balance{k}.txt"), ph)[3],
            )
    # Targets are allocated only after all inference. No target path, time,
    # utterance ID or target-aligned features are accepted by the renderer.
    ref = s.wav(dst[i])
    a, b = acoustic.features(y, FS), acoustic.features(ref, FS)
    h, voiced, *_ = contrast(ref)
    goal = s.align(a, (np.c_[b[0], h, voiced], b[1]))
    active = a[2] > 0.035 * a[2].max()
    if fit:
        x, env, level, (ratio, ok, *_) = inputs(y, base)
        active &= level > -34
        both = active & ok & (goal[:, -1] > 0.95)
        return (
            x[active],
            (goal[:, :52] - env)[active].clip(-12, 12),
            x[both],
            (goal[:, 52:56] - ratio)[both].clip(-12, 12),
        )
    target = measure(ref)
    rows = []
    for name, v in variants.items():
        assert len(v) == len(y) and np.isfinite(v).all() and v.std() > 0
        stats = measure(np.ascontiguousarray(v))
        env = acoustic.features(v, FS)[0]
        rows.append(
            [
                k,
                i,
                name,
                abs(env[active] - goal[active, :52]).mean(),
                abs(stats[7] - target[7]),
                abs(stats[8] - target[8]),
                np.abs(np.diff(env - goal[:, :52], axis=0))[
                    active[:-1] & active[1:]
                ].mean(),
            ]
        )
    return rows


def main():
    with Pool(3) as pool:
        for k in (0, 1):
            data = pool.map(make, [(k, i, True) for i in training])
            x, e, xh, h = map(np.concatenate, zip(*data))
            with np.load(f"trajectory{k}.npz", allow_pickle=False) as m:
                model = {"ratio": float(m["ratio"])}
            for prefix, features, targets in [("env", x, e), ("hr", xh, h)]:
                mean, scale = features.mean(0), features.std(0).clip(0.01)
                r = Ridge(alpha=900).fit(normalize(features, mean, scale), targets)
                for key, value in [
                    ("mean", mean),
                    ("scale", scale),
                    ("coef", r.coef_.T),
                    ("bias", r.intercept_),
                ]:
                    model[prefix + key] = value
            np.savez(f"excitation{k}.npz", **model)
            print(
                "trained direction",
                k,
                "active/voiced frames",
                len(x),
                len(xh),
                flush=True,
            )
        groups = pool.map(make, [(k, i, False) for k in (0, 1) for i in holdout])
    with open("excitation_residual.csv", "x", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "direction",
                "id",
                "variant",
                "envelope_db",
                "periodicity_gap",
                "upper_band_gap_db",
                "delta_db",
            ]
        )
        for rows in groups:
            for row in rows:
                assert np.isfinite(row[3:]).all()
                w.writerow(row[:3] + [round(float(z), 6) for z in row[3:]])


if __name__ == "__main__":
    main()
