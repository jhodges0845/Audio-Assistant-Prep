"""Score speech-sound EQ against both raw and timing-assisted targets."""

import csv
from multiprocessing import Pool
import numpy as np
from profile_eval import s, fresh, limit, interpolate
from phone_model import convert, features

known = set(s.ids + s.held + fresh)
seen = {s.source[i]["text"].casefold() for i in known}
unseen = []
for i in np.random.default_rng(483).permutation(sorted(s.pool)).tolist():
    text = s.source[i]["text"].casefold()
    if i not in known and text not in seen and len(text) > 35:
        unseen.append(i)
        seen.add(text)
    if len(unseen) == 12:
        break
assert len(unseen) == 12 and not set(unseen) & known


def evaluate(task):
    k, i = task
    name = ["Deep-to-bright", "Bright-to-deep"][k]
    src, tgt = (s.source, s.target) if k == 0 else (s.target, s.source)
    y = s.wav(src[i])
    with np.load(f"profile{k}.npz", allow_pickle=False) as profile, np.load(
        f"phones{k}.npz", allow_pickle=False
    ) as model:
        items = convert(y, profile, k, np.loadtxt(f"balance{k}.txt"), model)
    assert all(len(v) == len(y) and np.isfinite(v).all() and v.std() > 0 for v in items)
    ref = s.wav(tgt[i])
    a = s.extract(y)[0]
    b, sp, ap, p = s.extract(ref)
    path = s.align(a, (np.arange(len(p))[:, None], b[1]))[:, 0]
    idx = np.rint(path).astype(int)
    bench = s.synth(*interpolate(limit(path, 0.75, 1.4), p, sp, ap), len(y))
    if i in ["b0460", unseen[0]]:
        s.reel(name + "-" + i + "-phones", [items[0], items[2], items[3], bench])
    active = a[2] > 0.035 * a[2].max()
    rows = []
    goal = s.measure(bench)[0]
    raw = s.measure(ref)[0][idx]
    target_shape = features(ref)[0][idx]
    for label, v in zip(["control", "global", "phone", "context"], items):
        env = s.measure(v)[0]
        err = abs(env - raw).mean(1)
        gap = features(v)[0][: len(idx), 12:14].mean(1) - target_shape[:, 12:14].mean(1)
        rows.append(
            [
                name,
                "unseen" if i in unseen else "development",
                i,
                label,
                err[active].mean(),
                abs(env - goal)[active].mean(),
                err[active & (p[idx] > 0)].mean(),
                err[active & (p[idx] == 0)].mean(),
                abs(gap[active]).mean(),
                np.mean(gap[active] > 3),
                np.mean(gap[active] < -3),
            ]
        )
    return rows


if __name__ == "__main__":
    print(unseen, s.source[unseen[0]]["text"], flush=True)
    with Pool(5) as workers:
        groups = workers.map(
            evaluate, [(k, i) for k in range(2) for i in s.held + fresh + unseen]
        )
    with open("phone_scores.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "direction",
                "split",
                "id",
                "variant",
                "raw_db",
                "timing_db",
                "voiced_db",
                "unvoiced_db",
                "upper_mae_db",
                "above",
                "below",
            ]
        )
        for group in groups:
            for r in group:
                assert np.isfinite(r[4:]).all()
                w.writerow(r[:4] + [round(x, 6) for x in r[4:]])
