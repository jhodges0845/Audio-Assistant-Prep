from multiprocessing import Pool
import csv
import numpy as np
from profile_eval import fresh, limit, interpolate, s
from refine import refine
from buzz import measure, candidates


def evaluate(task):
    k, i = task
    name = ["Deep-to-bright", "Bright-to-deep"][k]
    src, tgt = (s.source, s.target) if k == 0 else (s.target, s.source)
    y = s.wav(src[i])
    with np.load(f"profile{k}.npz", allow_pickle=False) as model:
        base, carrier, p = refine(y, model, capture=True)[1]
        filtered, detail = candidates(base, p, k == 0)
    ref = s.wav(tgt[i])
    a = s.extract(y)[0]
    b, sp, ap, p = s.extract(ref)
    path = s.align(a, (np.arange(len(p))[:, None], b[1]))[:, 0]
    bench = s.synth(*interpolate(limit(path, 0.75, 1.4), p, sp, ap), len(y))
    if i in ["b0460", fresh[0]]:
        s.reel(name + "-" + i + "-buzz", [base, filtered, detail, bench])
    env = s.measure(bench)[0]
    active = a[2] > 0.035 * a[2].max()
    rows = []
    for label, v in zip(
        ["source", "carrier", "motion", "filter", "detail", "reference"],
        [y, carrier, base, filtered, detail, bench],
    ):
        assert len(v) == len(y) and np.isfinite(v).all() and v.std() > 0
        error = abs(s.measure(v)[0] - env)[active].mean()
        rows.append([name, i, label, error, *measure(v)])
    return rows


if __name__ == "__main__":
    with Pool(4) as pool:
        groups = pool.map(evaluate, [(k, i) for k in range(2) for i in s.held + fresh])
    with open("buzz.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            ["direction", "id", "take", "envelope_db"]
            + [
                f"{label}_{lo}"
                for lo in [0, 65, 400, 1500, 3500]
                for label in ["db", "periodicity"]
            ]
        )
        for group in groups:
            for r in group:
                assert np.isfinite(r[3:]).all()
                w.writerow(r[:3] + [round(x, 5) for x in r[3:]])
