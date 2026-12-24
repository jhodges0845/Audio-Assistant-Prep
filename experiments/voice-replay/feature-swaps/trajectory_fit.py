"""Shared non-neural trajectory training, without corpus or evaluation imports."""
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.linear_model import Ridge
from trajectory import normalize, membership

def fit_profile(ratio, cutoff, rows, expanded=False):
    frame, context, delta = map(np.concatenate, zip(*rows))
    profile = dict(ratio=ratio, cutoff=cutoff, pooled=delta.mean(0))
    for name, x in (("frame", frame), ("trajectory", context)):
        mean, scale = x.mean(0), x.std(0).clip(0.01)
        z = normalize(x, mean, scale)
        reg = Ridge(alpha=1000).fit(z, delta)
        for field, value in (
            ("mean", mean),
            ("scale", scale),
            ("coef", reg.coef_.T),
            ("bias", reg.intercept_),
        ):
            profile[name + "_" + field] = value
        if name == "trajectory":
            centers = (
                MiniBatchKMeans(
                    n_clusters=32, random_state=432, n_init=3, batch_size=2048
                )
                .fit(z[:, :26])
                .cluster_centers_
            )
            probs = membership(z[:, :26], centers)
            residual = (
                Ridge(alpha=200, fit_intercept=False)
                .fit(probs, delta - reg.predict(z))
                .coef_.T
            )
            profile.update(centers=centers, residual=residual)
            if expanded:
                # Fixed random Fourier features approximate an RBF kernel.
                # Accumulate normal equations in bounded batches.
                rng = np.random.default_rng(721)
                projection = rng.normal(size=(z.shape[1], 1024)) / np.sqrt(z.shape[1])
                phase = rng.uniform(0, 2 * np.pi, size=1024)
                error = delta - reg.predict(z) - probs @ residual
                gram = np.eye(1025) * 250
                gram[-1, -1] = 0
                rhs = np.zeros((1025, delta.shape[1]))
                for start in range(0, len(z), 2048):
                    v = np.cos(z[start : start + 2048] @ projection + phase)
                    v = np.c_[v, np.ones(len(v))]
                    gram += v.T @ v
                    rhs += v.T @ error[start : start + 2048]
                weights = np.linalg.solve(gram, rhs)
                profile.update(
                    projection=projection,
                    phase=phase,
                    kernel_coef=weights[:-1],
                    kernel_bias=weights[-1],
                )
    return profile

