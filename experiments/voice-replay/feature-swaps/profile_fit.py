"""Fit a second acoustic regressor and export data-only profiles."""

import sys
import joblib
import numpy as np
from scipy.ndimage import gaussian_filter1d
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


def fit(k):
    data = np.load("pairs%d.npy" % k)
    first = joblib.load("learned%d.pkl" % k)
    features = data[:, :-85]
    y = data[:, -85:]
    bands = y[:, :81]
    peaks = bands - gaussian_filter1d(bands, 2, axis=1)
    labels = np.c_[y, peaks]
    x = StandardScaler().fit(features)
    t = StandardScaler().fit(labels)
    weight = np.r_[np.ones(81), 1.5, 2, 3, 2, np.full(81, 0.75)]
    target = t.transform(labels).clip(-5, 5)
    target *= weight
    net = MLPRegressor(
        hidden_layer_sizes=(224, 192, 160),
        batch_size=512,
        max_iter=18,
        learning_rate_init=0.0015,
        random_state=834,
        verbose=True,
    )
    net.fit(x.transform(features).clip(-5, 5), target)
    out = {}
    for j, (sx, sy, m, w) in enumerate(
        [(*first, np.r_[np.ones(81), 1.4, 2, 2, 2]), (x, t, net, weight)]
    ):
        out[f"x{j}"] = sx.mean_
        out[f"scale{j}"] = sx.scale_
        out[f"y{j}"] = sy.mean_
        out[f"gain{j}"] = sy.scale_ / w
        for l, (a, b) in enumerate(zip(m.coefs_, m.intercepts_)):
            out[f"w{j}_{l}"] = a
            out[f"b{j}_{l}"] = b
    np.savez_compressed("profile%d.npz" % k, **out)


if __name__ == "__main__":
    if sys.argv[1:] == ["prepare"]:
        import study as s
        from multiprocessing import Pool

        with Pool(5) as pool:
            rows = pool.map(s.make, s.ids)
        for k in range(2):
            np.save("pairs%d.npy" % k, np.vstack([r[k] for r in rows]))
    else:
        fit(int(sys.argv[1]))
