"""Fit on original 160 training sentences; compare on 24 untouched texts.

Run in the disposable, hash-verified study workspace. See trajectory.md.
"""

import csv
import argparse
from multiprocessing import Pool
import re
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.linear_model import Ridge
import study as s
from profile_eval import fresh
from phone_eval import unseen, convert as legacy
from trajectory import (
    FS,
    acoustic,
    pitch_center,
    carrier,
    features,
    normalize,
    membership,
    convert,
)
from buzz import measure as buzz_measure


def key(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.casefold()))


known = set(s.ids + s.held + fresh + unseen)


def select_holdout(seed, excluded):
    texts = {key(s.source[i]["text"]) for i in excluded}
    result = []
    for i in np.random.default_rng(seed).permutation(sorted(s.pool)):
        text = key(s.source[i]["text"])
        if i not in excluded and text not in texts and len(text) > 35:
            result.append(str(i))
            texts.add(text)
        if len(result) == 24:
            break
    assert len(result) == 24 and not excluded.intersection(result)
    assert not {key(s.source[i]["text"]) for i in result}.intersection(
        key(s.source[i]["text"]) for i in excluded
    )
    return result


pilot = select_holdout(20261222, known)
expanded = select_holdout(20261223, known | set(pilot))
test = pilot


def pitch_pair(i):
    return [pitch_center(s.wav(db[i])) for db in (s.source, s.target)]


def examples(task):
    i, k, ratio, cutoff = task
    src, tgt = (s.source, s.target) if k == 0 else (s.target, s.source)
    y, t = s.wav(src[i]), s.wav(tgt[i])
    base = carrier(y, ratio, cutoff)
    be, level, frame, context = features(y, base)
    a, b = acoustic.features(y, FS), acoustic.features(t, FS)
    dest = s.align(a, b)
    active = level > -34
    return frame[active], context[active], (dest - be)[active].clip(-20, 20)


def fit(k, ratio, cutoff, rows, expanded=False):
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
    np.savez(f"trajectory{k}.npz", **profile)
    print("fit", k, len(delta), "ratio", ratio, flush=True)


def evaluate(task):
    k, i = task
    src, tgt = (s.source, s.target) if k == 0 else (s.target, s.source)
    y = s.wav(src[i])
    with np.load(f"trajectory{k}.npz", allow_pickle=False) as model:
        variants = convert(y, model)
    with np.load(f"profile{k}.npz", allow_pickle=False) as profile, np.load(
        f"phones{k}.npz", allow_pickle=False
    ) as phone:
        variants["legacy"] = legacy(
            y, profile, k, np.loadtxt(f"balance{k}.txt"), phone
        )[3]
    # Conversion above never receives this utterance's target.
    ref = s.wav(tgt[i])
    a, b = acoustic.features(y, FS), acoustic.features(ref, FS)
    path = s.align(a, (np.arange(len(b[0]))[:, None], b[1]))[:, 0]
    idx = np.rint(path).astype(int)
    active = a[2] > 0.035 * a[2].max()
    target = b[0][idx]
    raw_buzz = buzz_measure(ref)
    rows = []
    for name, v in variants.items():
        assert len(v) == len(y) and np.isfinite(v).all() and v.std() > 0
        env = acoustic.features(v, FS)[0]
        buzz = buzz_measure(np.ascontiguousarray(v))
        # Delta error considers adjacent active frames, not silence crossings.
        adjacent = active[1:] & active[:-1]
        d = np.diff(env, axis=0) - np.diff(target, axis=0)
        rows.append(
            [
                k,
                i,
                name,
                abs(env - target)[active].mean(),
                abs(d)[adjacent].mean(),
                buzz[0],
                abs(buzz[7] - raw_buzz[7]),
                abs(buzz[8] - raw_buzz[8]),
            ]
        )
    if i in test[:2]:
        s.reel(
            f"trajectory-{k}-{i}",
            [
                y,
                variants["legacy"],
                variants["pitch"],
                variants.get("kernel", variants["trajectory"]),
                ref,
            ],
        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--expanded",
        action="store_true",
        help="480 pairs, kernel residual and second holdout",
    )
    args = parser.parse_args()
    if args.expanded:
        test = expanded
    print("held-out ids:", test, flush=True)
    training = s.ids if args.expanded else s.train
    with Pool(5) as pool:
        centers = np.median(pool.map(pitch_pair, training), axis=0)
        for k in (0, 1):
            ratio = float(centers[1 - k] / centers[k])
            cutoff = 85 if k == 0 else 44
            rows = pool.map(examples, [(i, k, ratio, cutoff) for i in training])
            fit(k, ratio, cutoff, rows, args.expanded)
        results = pool.map(evaluate, [(k, i) for k in (0, 1) for i in test])
    with open("trajectory.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "direction",
                "id",
                "variant",
                "envelope_db",
                "delta_db",
                "sub65_db",
                "periodicity_gap",
                "upper_band_gap_db",
            ]
        )
        for rows in results:
            for row in rows:
                assert np.isfinite(row[3:]).all()
                w.writerow(row[:3] + [round(x, 6) for x in row[3:]])
