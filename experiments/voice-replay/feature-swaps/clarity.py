"""Compare rounded and continuous target alignment using the same trained models."""

import csv
from multiprocessing import Pool
import numpy as np
import joblib
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import interp1d
import study as s


def interpolate(path, p, sp, ap):
    # Smooth the frame coordinates, not the audio. Preserve voicing boundaries.
    pos = gaussian_filter1d(path, 1.25, mode="nearest")
    assert np.all(np.diff(pos) >= 0)
    grid = np.arange(len(p))
    voiced = p > 0
    f0 = np.exp(np.interp(pos, grid[voiced], np.log(p[voiced])))
    mask = voiced[np.rint(pos).astype(int)]
    f0[~mask] = 0
    envelope = np.exp(interp1d(grid, np.log(sp.clip(1e-16)), axis=0)(pos))
    noise = interp1d(grid, ap, axis=0)(pos)
    noise[~mask] = 0.999999
    return f0, envelope, noise


def high_balance(y):
    power = abs(np.fft.rfft(y)) ** 2
    freq = np.fft.rfftfreq(len(y), 1 / s.fs)
    return 10 * np.log10(
        power[(freq >= 3000) & (freq < 7500)].sum()
        / power[(freq >= 200) & (freq < 3000)].sum()
    )


def test(task):
    k, i = task
    name = ["Deep-to-bright", "Bright-to-deep"][k]
    src, tgt = (s.source, s.target) if k == 0 else (s.target, s.source)
    assert i not in s.ids
    y = s.wav(src[i])
    pred = s.convert(y, joblib.load("learned%d.pkl" % k))
    ref = s.wav(tgt[i])
    a = s.extract(y)[0]
    b, sp, ap, p = s.extract(ref)
    rt = s.synth(p, sp, ap, len(ref))
    path = s.align(a, (np.arange(len(p))[:, None], b[1]))[:, 0]
    idx = np.rint(path).astype(int)
    rounded = p[idx], sp[idx], ap[idx]
    smooth = interpolate(path, p, sp, ap)
    clips = {}
    rows = []
    active = a[2] > 0.035 * a[2].max()
    goal = s.measure(rt)[0][idx]
    reference_balance = high_balance(rt)
    for take, key in [(2, "shape"), (3, "shape_energy"), (4, "all_aligned")]:
        for label, params in [
            ("original", rounded),
            ("continuous", smooth),
            ("shelf", smooth),
        ]:
            f, env, noise = dict(s.variants(pred, params))[key]
            if label == "shelf":
                gain = np.interp(s.freq, [0, 1800, 4200, 8000], [0, 0, 2.5, 2.5])
                boosted = env * 10 ** (gain / 10)
                env = boosted * (env.sum(1) / boosted.sum(1))[:, None]
            v = s.synth(f, env, noise, len(y))
            assert len(v) == len(y) and np.isfinite(v).all() and v.std() > 0
            clips[take, label] = v
            # Large changes in the synthesis parameters are a risk indicator only.
            log = 10 * np.log10(env.clip(1e-16))
            step = np.abs(np.diff(log, axis=0)).mean(1)
            tail = np.percentile(step[active[1:] & active[:-1]], 95)
            error = np.abs(s.measure(v)[0] - goal)[active].mean()
            rows.append(
                [name, i, take, label, tail, high_balance(v) - reference_balance, error]
            )
    if i == "b0460":
        s.reel(
            name + "-clarity",
            [clips[4, label] for label in ["original", "continuous", "shelf"]] + [rt],
        )
        s.reel(
            name + "-recheck",
            [s.synth(*pred, len(y))] + [clips[t, "original"] for t in (2, 3, 4)] + [rt],
        )
    return rows


if __name__ == "__main__":
    with Pool(4) as pool:
        results = pool.map(test, [(k, i) for k in range(2) for i in s.held])
    with open("clarity.csv", "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "direction",
                "id",
                "take",
                "version",
                "step95_db",
                "high_balance_delta_db",
                "envelope_db",
            ]
        )
        for rows in results:
            for r in rows:
                assert np.isfinite(r[4:]).all()
                writer.writerow(r[:4] + [round(x, 5) for x in r[4:]])
