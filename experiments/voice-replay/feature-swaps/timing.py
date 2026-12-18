"""Test local speed limits on the continuous target reconstruction."""

from multiprocessing import Pool
import csv
import numpy as np
from scipy.ndimage import gaussian_filter1d
import study as s
from clarity import interpolate, high_balance


def limit(path, low=0.55, high=1.8):
    # Bound forward progress while retaining enough room to reach the last frame.
    n = len(path) - 1
    rate = (path[-1] - path[0]) / n
    lo, hi = low * rate, high * rate

    def forward(x):
        y = x.copy()
        for j in range(1, n + 1):
            left = max(y[j - 1] + lo, x[-1] - (n - j) * hi)
            right = min(y[j - 1] + hi, x[-1] - (n - j) * lo)
            y[j] = np.clip(x[j], left, right)
        return y

    y = (forward(path) - forward(-path[::-1])[::-1]) / 2
    assert np.allclose(y[[0, -1]], path[[0, -1]])
    assert np.diff(y).min() >= lo - 1e-7 and np.diff(y).max() <= hi + 1e-7
    return y


def test(task):
    k, i = task
    name = ["Deep-to-bright", "Bright-to-deep"][k]
    src, tgt = (s.source, s.target) if k == 0 else (s.target, s.source)
    assert i not in s.ids
    y = s.wav(src[i])
    ref = s.wav(tgt[i])
    a = s.extract(y)[0]
    b, sp, ap, p = s.extract(ref)
    path = s.align(a, (np.arange(len(p))[:, None], b[1]))[:, 0]
    rt = s.synth(p, sp, ap, len(ref))
    active = a[2] > 0.035 * a[2].max()
    goal = s.measure(rt)[0][np.rint(path).astype(int)]
    clips = []
    rows = []
    for label, x in [
        ("continuous", path),
        ("bounded", limit(path)),
        ("strong", limit(path, 0.75, 1.4)),
    ]:
        pos = gaussian_filter1d(x, 1.25, mode="nearest")
        rate = np.diff(pos) / ((path[-1] - path[0]) / (len(path) - 1))
        mask = active[1:] & active[:-1]
        params = interpolate(x, p, sp, ap)
        v = s.synth(*params, len(y))
        assert len(v) == len(y) and np.isfinite(v).all() and v.std() > 0
        clips.append(v)
        error = np.abs(s.measure(v)[0] - goal)[active].mean()
        rows.append(
            [
                name,
                i,
                label,
                10 * np.sum((rate < 0.4) & mask),
                10 * np.sum((rate > 2) & mask),
                10
                * np.abs(pos - gaussian_filter1d(path, 1.25, mode="nearest"))[
                    active
                ].max(),
                error,
                high_balance(v) - high_balance(rt),
            ]
        )
    if i == "b0460":
        s.reel(name + "-timing", clips + [rt])
    return rows


if __name__ == "__main__":
    with Pool(4) as pool:
        groups = pool.map(test, [(k, i) for k in range(2) for i in s.held])
    with open("timing.csv", "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "direction",
                "id",
                "variant",
                "slow_ms",
                "fast_ms",
                "max_shift_ms",
                "envelope_db",
                "balance_delta_db",
            ]
        )
        for group in groups:
            for row in group:
                assert np.isfinite(row[3:]).all()
                writer.writerow(row[:3] + [round(x, 5) for x in row[3:]])
