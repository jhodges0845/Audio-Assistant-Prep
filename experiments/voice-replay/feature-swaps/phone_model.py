"""Learn speech-sound probabilities and corrective EQ from matched phone segments."""

import csv
import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter1d as smooth
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from presence import render

opts = dict(fs=16000, nperseg=480, noverlap=320, nfft=1024)
edges = np.array(
    [
        0,
        150,
        260,
        390,
        540,
        710,
        900,
        1120,
        1400,
        1750,
        2150,
        2650,
        3200,
        3800,
        4450,
        5200,
        6100,
        7000,
        8001,
    ]
)
centers = (edges[1:] + edges[:-1]) / 2


def features(y):
    f, t, z = signal.stft(y, **opts)
    power = abs(z) ** 2
    bands = np.array(
        [power[(f >= a) & (f < b)].sum(0) for a, b in zip(edges, edges[1:])]
    ).T
    db = 10 * np.log10(bands.clip(1e-13))
    level = 10 * np.log10(power.sum(0).clip(1e-13))
    level -= np.percentile(level, 90)
    shape = db - db.mean(1, keepdims=True)
    base = np.c_[shape, level]
    view = np.pad(smooth(base, 1, axis=0), ((6, 6), (0, 0)), mode="edge")
    x = np.column_stack(
        [base] + [view[6 + j : 6 + j + len(base)] for j in (-6, -2, 2, 6)]
    )
    return shape, level, x


def collect(i, k):
    with np.load("phone_cache/" + i + ".npz") as data:
        _, lev, x = features(data[f"y{k}"])
        base = features(data[f"control{k}"])[0]
        target, tl, _ = features(data[f"y{1-k}"])
        parts = []
        for (a, n, b, m), label in zip(data["segments"], data["labels"]):
            if k:
                a, n, b, m = b, m, a, n
            r = np.arange(a, a + n)
            q = b + np.floor((r - a + 0.5) * m / n).astype(int)
            ok = (r < len(base)) & (q < len(target))
            r, q = r[ok], q[ok]
            active = (lev[r] > -34) & (tl[q] > -34)
            r, q = r[active], q[active]
            if len(r) == 0:
                continue
            parts.append(
                (
                    x[r],
                    np.repeat(label, len(r)),
                    (target[q] - base[r]).clip(-16, 16),
                    base[r],
                )
            )
        return [np.concatenate(v) for v in zip(*parts)]


def fit(k):
    with open("phone_train.csv") as f:
        ids = [r["id"] for r in csv.DictReader(f) if r["status"] == "used"]
    rows = [collect(i, k) for i in ids]
    valid = np.arange(len(rows)) % 8 == 0

    def combine(which):
        return [
            np.concatenate(v)
            for v in zip(*(r for j, r in enumerate(rows) if valid[j] == which))
        ]

    x, labels, err, base = combine(False)
    tx, tl, _, _ = combine(True)
    scaler = StandardScaler().fit(x)
    x = scaler.transform(x).clip(-4, 4)
    clf = MLPClassifier(
        hidden_layer_sizes=(128, 80),
        batch_size=256,
        max_iter=20,
        random_state=42,
        learning_rate_init=0.002,
    )
    clf.fit(x, labels)
    acc = clf.score(scaler.transform(tx).clip(-4, 4), tl)
    prior = err.mean(0)
    table = []
    with open(f"phones{k}.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["phone", "frames"] + [str(a) for a in edges[:-1]])
        for label in clf.classes_:
            e = err[labels == label]
            correction = (e.sum(0) + 40 * prior) / (len(e) + 40)
            table.append(correction)
            w.writerow([label, len(e), *correction.round(4)])
    table = np.array(table)
    residual = err - table[np.searchsorted(clf.classes_, labels)]
    data = np.c_[x, base / 10]
    ridge = Ridge(alpha=1500).fit(data, residual)
    out = dict(
        table=table,
        prior=prior,
        mean=scaler.mean_,
        scale=scaler.scale_,
        ridge=ridge.coef_.T,
        offset=ridge.intercept_,
        labels=clf.classes_,
        acc=acc,
    )
    for j, (a, b) in enumerate(zip(clf.coefs_, clf.intercepts_)):
        out["w" + str(j)] = a
        out["b" + str(j)] = b
    np.savez(f"phones{k}.npz", **out)
    print(k, len(rows), valid.sum(), len(x), len(tl), len(table), acc, flush=True)


def predict(y, control, model):
    _, level, x = features(y)
    x = ((x - model["mean"]) / model["scale"]).clip(-4, 4)
    scores = x
    for j in range(3):
        scores = scores @ model["w" + str(j)] + model["b" + str(j)]
        if j < 2:
            scores = scores.clip(0)
    probs = np.exp(scores - scores.max(1, keepdims=True))
    probs /= probs.sum(1, keepdims=True)
    table = probs @ model["table"]
    residual = np.c_[x, features(control)[0] / 10] @ model["ridge"] + model["offset"]
    gate = smooth(((level + 38) / 18).clip(0, 1), 0.85)
    f, _, z = signal.stft(control, **opts)

    def apply(change):
        delta = smooth(change, 0.85, axis=0)
        delta = smooth(delta, 0.55, axis=1)
        delta = 9 * np.tanh(delta / 9)
        gain = np.array([np.interp(f, centers, row) for row in delta]).T
        gain *= (
            np.interp(f, [0, 85, 200, 7000, 8000], [0, 0, 1, 1, 0.3])[:, None] * gate
        )
        adjusted = z * 10 ** (gain / 20)
        factor = np.sqrt(
            (abs(z) ** 2).sum(0).clip(1e-14) / (abs(adjusted) ** 2).sum(0).clip(1e-14)
        )
        adjusted *= smooth(factor, 1)
        return signal.istft(adjusted, **opts)[1][: len(y)]

    return [
        apply(v)
        for v in [np.tile(model["prior"], (len(x), 1)), table, table + 0.75 * residual]
    ]


def convert(y, profile, k, balance, model):
    control = render(y, profile, k, balance)[1]
    return [control] + predict(y, control, model)


if __name__ == "__main__":
    for k in (0, 1):
        fit(k)
