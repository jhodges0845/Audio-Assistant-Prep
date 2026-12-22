"""Fit upper-band balance on training-only pairs and evaluate a third holdout."""

import csv
from multiprocessing import Pool
import numpy as np
from sklearn.linear_model import Ridge
from trajectory import convert, normalize, FS, acoustic
from trajectory_study import s, known, pilot, expanded, select_holdout
from trajectory_balance import bands, inputs, correct
from buzz import measure

holdout = select_holdout(20261224, known | set(pilot) | set(expanded))


def data(k, i):
    src, tgt = (s.source, s.target) if k == 0 else (s.target, s.source)
    y = s.wav(src[i])
    with np.load(f"trajectory{k}.npz", allow_pickle=False) as m:
        base = convert(y, m)["kernel"]
    ref = s.wav(tgt[i])
    a, b = acoustic.features(y, FS), acoustic.features(ref, FS)
    target = s.align(a, (bands(ref), b[1]))
    level, x = inputs(y, base)
    active = level > -34
    return x[active], (target - bands(base))[active].clip(-12, 12)


def train(task):
    return data(*task)


def evaluate(task):
    k, i = task
    src, tgt = (s.source, s.target) if k == 0 else (s.target, s.source)
    y = s.wav(src[i])
    with np.load(f"trajectory{k}.npz", allow_pickle=False) as m:
        base = convert(y, m)["kernel"]
    with np.load(f"band{k}.npz", allow_pickle=False) as m:
        out = correct(y, base, m)
    ref = s.wav(tgt[i])
    a, b = acoustic.features(y, FS), acoustic.features(ref, FS)
    target = s.align(a, b)
    active = a[2] > 0.035 * a[2].max()
    raw = measure(ref)
    result = []
    for name, v in (("kernel", base), ("balanced", out)):
        env = acoustic.features(v, FS)[0]
        stats = measure(v)
        result.append(
            [
                k,
                i,
                name,
                abs(env - target)[active].mean(),
                abs(stats[8] - raw[8]),
                abs(stats[7] - raw[7]),
                stats[0],
            ]
        )
    if i == holdout[0]:
        s.reel(f"balance-{k}-{i}", [y, base, out, ref])
    return result


if __name__ == "__main__":
    print("held-out", holdout, flush=True)
    with Pool(5) as pool:
        for k in (0, 1):
            rows = pool.map(train, [(k, i) for i in s.train])
            x, y = map(np.concatenate, zip(*rows))
            mean, scale = x.mean(0), x.std(0).clip(0.01)
            m = Ridge(alpha=1500).fit(normalize(x, mean, scale), y)
            np.savez(
                f"band{k}.npz",
                mean=mean,
                scale=scale,
                coef=m.coef_.T,
                bias=m.intercept_,
            )
            print("fit", k, len(x), flush=True)
        groups = pool.map(evaluate, [(k, i) for k in (0, 1) for i in holdout])
    with open("trajectory_balance.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "direction",
                "id",
                "variant",
                "envelope_db",
                "upper_band_gap_db",
                "periodicity_gap",
                "sub65_db",
            ]
        )
        for group in groups:
            for row in group:
                assert np.isfinite(row[3:]).all()
                w.writerow(row[:3] + [round(x, 6) for x in row[3:]])
