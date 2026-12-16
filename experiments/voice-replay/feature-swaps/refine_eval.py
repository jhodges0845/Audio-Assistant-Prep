from multiprocessing import Pool
import csv
import numpy as np
from profile_eval import fresh, limit, interpolate, s
from natural import alternatives
from refine import refine


def evaluate(task):
    k, i = task
    name = ["Deep-to-bright", "Bright-to-deep"][k]
    src, tgt = (s.source, s.target) if k == 0 else (s.target, s.source)
    y = s.wav(src[i])
    with np.load(f"profile{k}.npz", allow_pickle=False) as model:
        items = [alternatives(y, model)[1], *refine(y, model)]
    assert all(len(v) == len(y) and np.isfinite(v).all() and v.std() > 0 for v in items)
    ref = s.wav(tgt[i])
    a = s.extract(y)[0]
    b, sp, ap, p = s.extract(ref)
    path = s.align(a, (np.arange(len(p))[:, None], b[1]))[:, 0]
    bench = s.synth(*interpolate(limit(path, 0.75, 1.4), p, sp, ap), len(y))
    if i in ["b0460", fresh[0]]:
        s.reel(name + "-" + i + "-refined", items + [bench])
    env, pitch, _ = s.measure(bench)
    active = a[2] > 0.035 * a[2].max()
    rows = []
    for label, v in zip(
        ["overlap_add", "resonance", "motion", "reference"], items + [bench]
    ):
        e, f, _ = s.measure(v)
        voiced = active & (f > 0)
        width = np.diff(np.percentile(12 * np.log2(f[voiced]), [10, 90]))[0]
        rows.append(
            [
                name,
                i,
                label,
                abs(e - env)[active].mean(),
                np.median(f[voiced]),
                width,
                100 * ((f > 0) != (pitch > 0))[active].mean(),
            ]
        )
    return rows


if __name__ == "__main__":
    with Pool(4) as pool:
        groups = pool.map(evaluate, [(k, i) for k in range(2) for i in s.held + fresh])
    with open("refine.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "direction",
                "id",
                "take",
                "envelope_db",
                "median_hz",
                "spread_semitones",
                "voicing_error_pct",
            ]
        )
        for group in groups:
            for r in group:
                assert np.isfinite(r[3:]).all()
                w.writerow(r[:3] + [round(x, 5) for x in r[3:]])
