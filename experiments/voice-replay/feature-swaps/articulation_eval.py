from multiprocessing import Pool
import csv
import numpy as np
from profile_eval import fresh, limit, interpolate, s
from presence import balance
from articulation import compare


def evaluate(task):
    k, i = task
    name = ["Deep-to-bright", "Bright-to-deep"][k]
    src, tgt = (s.source, s.target) if k == 0 else (s.target, s.source)
    y = s.wav(src[i])
    with np.load(f"profile{k}.npz", allow_pickle=False) as model:
        items = compare(y, model, k, np.loadtxt(f"balance{k}.txt"))
    ref = s.wav(tgt[i])
    a = s.extract(y)[0]
    b, sp, ap, p = s.extract(ref)
    path = s.align(a, (np.arange(len(p))[:, None], b[1]))[:, 0]
    bench = s.synth(*interpolate(limit(path, 0.75, 1.4), p, sp, ap), len(y))
    if i in ["b0460", fresh[0]]:
        s.reel(name + "-" + i + "-articulation", items + [bench, ref])
    env = s.measure(bench)[0]
    active = a[2] > 0.035 * a[2].max()
    rows = []
    for label, v in zip(
        ["balance", "unvoiced", "upper", "reference"],
        items + [bench],
    ):
        assert len(v) == len(y) and np.isfinite(v).all() and v.std() > 0
        error = abs(s.measure(v)[0] - env)[active].mean()
        delta = balance(v) - balance(bench)
        rows.append([name, i, label, error, abs(delta).mean(), *delta])
    return rows


if __name__ == "__main__":
    with Pool(4) as pool:
        groups = pool.map(evaluate, [(k, i) for k in range(2) for i in s.held + fresh])
    with open("articulation.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            ["direction", "id", "take", "envelope_db", "band_mae_db"]
            + [f"delta_{lo}" for lo in [0, 300, 900, 1800, 3200, 5200]]
        )
        for group in groups:
            for r in group:
                assert np.isfinite(r[3:]).all()
                w.writerow(r[:3] + [round(x, 5) for x in r[3:]])
