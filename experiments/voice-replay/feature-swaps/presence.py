"""Learn broad band balance on training speech and restore short transients."""

import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter1d
from feedback import variants

edges = np.array([0, 300, 900, 1800, 3200, 5200, 8000])
centers = np.array([180, 550, 1300, 2400, 4100, 6500])
opts = dict(fs=16000, nperseg=400, noverlap=320, nfft=512)


def balance(y):
    f, _, z = signal.stft(y, **opts)
    power = (abs(z) ** 2).sum(1)
    return 10 * np.log10(
        [
            power[(f >= lo) & (f < hi)].sum() / power.sum()
            for lo, hi in zip(edges, edges[1:])
        ]
    )


def train_one(task):
    import study as s

    k, i = task
    src, tgt = (s.source, s.target) if k == 0 else (s.target, s.source)
    assert i in s.ids
    with np.load(f"profile{k}.npz", allow_pickle=False) as model:
        y = variants(s.wav(src[i]), model, k == 0)[1]
    return balance(s.wav(tgt[i])) - balance(y)


def render(y, model, k, gain):
    control = variants(y, model, k == 0)[1]
    f, t, z = signal.stft(control, **opts)
    # Limit upper-band cuts because muffling was the reported regression.
    gain = np.maximum(gain, [-5, -5, -5, -5, -1, -1])
    eq = np.interp(f, np.r_[0, centers, 8000], np.r_[0, gain, 0])
    adjusted = z * 10 ** (eq[:, None] / 20)
    # Compare short source attacks against their local background, not the reference.
    source = signal.stft(y, **opts)[2]
    hi = f > 1800

    def upper_db(spec):
        return 10 * np.log10((abs(spec[hi]) ** 2).sum(0).clip(1e-14))

    src = upper_db(source)
    out = upper_db(adjusted)
    attack = np.clip((src - gaussian_filter1d(src, 5) - 1) / 6, 0, 1)
    gate = np.clip((src - np.percentile(src, 95) + 32) / 20, 0, 1)
    loss = (src - np.percentile(src, 95)) - (out - np.percentile(out, 95))
    recover = gaussian_filter1d(gate * (attack * 5 + loss.clip(0, 5) * 0.6), 0.8).clip(
        0, 6
    )
    weight = np.interp(f, [0, 800, 1800, 4000, 8000], [0, 0, 0.75, 1, 0.45])
    enhanced = adjusted * 10 ** (weight[:, None] * recover / 20)
    # Match overall energy in each band after emphasizing short attacks.
    knots = []
    for lo, hi in zip(edges, edges[1:]):
        mask = (f >= lo) & (f < hi)
        knots.append(
            10
            * np.log10(
                np.sum(abs(adjusted[mask]) ** 2) / np.sum(abs(enhanced[mask]) ** 2)
            )
        )
    enhanced *= 10 ** (np.interp(f, centers, knots)[:, None] / 20)
    return [control] + [
        signal.istft(v, **opts)[1][: len(y)] for v in [adjusted, enhanced]
    ]


if __name__ == "__main__":
    from multiprocessing import Pool
    import study as s

    with Pool(5) as workers:
        for k in range(2):
            samples = workers.map(train_one, [(k, i) for i in s.ids[::15]])
            gain = np.median(samples, axis=0).clip(-5, 5)
            print(k, gain, flush=True)
            np.savetxt(f"balance{k}.txt", gain, fmt="%.8f")
