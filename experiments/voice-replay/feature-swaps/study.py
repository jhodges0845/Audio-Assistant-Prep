"""Run from a disposable workspace with the Round 17 inputs and dtw.so."""

from pathlib import Path
import ctypes, io, sys, csv, joblib
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "r17"))
import numpy as np
import pyarrow.parquet as pq
from scipy import ndimage
from scipy.io import wavfile
from scipy.spatial.distance import cdist

import previous as acoustic

fs = 16000
held = ["b0495", "b0460", "b0465", "b0470", "b0475", "b0480", "b0485", "b0500"]


def table(sp):
    return {
        r["file"].split("-")[1][:5]: r
        for r in pq.read_table(sp + ".parquet").to_pylist()
    }


source, target = table("rms"), table("slt")


def wav(row):
    sr, v = wavfile.read(io.BytesIO(row["audio"]["bytes"]))
    assert sr == fs and v.dtype == np.int16 and v.ndim == 1
    return v.astype(float) / 32768


lib = ctypes.CDLL(str(Path("dtw.so").resolve()))


def align(a, b):
    dist = cdist(a[1], b[1], "sqeuclidean") / a[1].shape[1]
    n, m = dist.shape
    dist += 2 * abs(np.linspace(0, 1, n)[:, None] - np.linspace(0, 1, m))
    back = np.zeros((n, m), "uint8")
    lib.accumulate(
        ctypes.c_void_p(dist.ctypes.data), ctypes.c_void_p(back.ctypes.data), n, m
    )
    i, j = n - 1, m - 1
    indices = [[] for _ in range(n)]
    while i >= 0 and j >= 0:
        indices[i].append(j)
        k = back[i, j]
        i -= k != 2
        j -= k != 1
    return np.stack([b[0][group].mean(0) for group in indices])


rng = np.random.default_rng(3017)
withheld_text = {source[i]["text"].casefold() for i in held}
pool = [
    i
    for i in sorted(source.keys() & target.keys())
    if i not in held
    and source[i]["text"] == target[i]["text"]
    and source[i]["text"].casefold() not in withheld_text
]
train = sorted(rng.choice(pool, 160, replace=False).tolist())

import pyworld as pw
from multiprocessing import Pool
from scipy.interpolate import interp1d

bands = np.linspace(0, 8000, 81)
freq = np.linspace(0, 8000, 513)


def analyze(y):
    p, t = pw.dio(y, fs, f0_floor=58, f0_ceil=400, frame_period=10)
    p = pw.stonemask(y, p, t, fs)
    sp = pw.cheaptrick(y, p, t, fs, fft_size=1024)
    ap = pw.d4c(y, p, t, fs, fft_size=1024)
    e = 10 * np.log10(np.maximum(sp, 1e-13))
    e = interp1d(freq, e)(bands)
    e -= e.mean(1, keepdims=True)
    a = acoustic.features(y, fs)
    return (
        (
            np.c_[e, 20 * np.log10(ap[:, 192].clip(1e-4)), p],
            a[1][: len(p)],
            a[2][: len(p)],
        ),
        sp,
        ap,
    )


extra = sorted(set(pool) - set(train))
ids = train + np.random.default_rng(773).choice(extra, 320, replace=False).tolist()
assert len(set(ids)) == 480 and not set(ids) & set(held)


def extract(y):
    a, sp, ap = analyze(y)
    p = a[0][:, -1]
    level = 10 * np.log10(sp.sum(1).clip(1e-12))
    level -= np.percentile(level, 90)
    voiced = p > 0
    lp = np.interp(np.arange(len(p)), np.flatnonzero(voiced), np.log(p[voiced]))
    return (np.c_[a[0][:, :82], level, voiced, lp], a[1], a[2]), sp, ap, p


def local(a):
    z = a[0]
    data = np.c_[z[:, :81:2], z[:, 81:]]
    smooth = ndimage.gaussian_filter1d(data, 1.1, axis=0)
    w = np.pad(smooth, ((8, 8), (0, 0)), mode="edge")
    return np.column_stack(
        [data] + [w[8 + i : 8 + i + len(z), ::2] for i in (-8, -3, 3, 8)]
    )


def make(i):
    ab = [extract(wav(db[i]))[0] for db in (source, target)]
    out = []
    for a, b in [ab, ab[::-1]]:
        active = a[0][:, 82] > -40
        out.append(np.c_[local(a), align(a, b)][active].astype("f"))
    return out


def train_models():
    with Pool(5) as workers:
        rows = []
        for j, row in enumerate(workers.imap(make, ids)):
            rows.append(row)
            if j % 50 == 0:
                print(j, flush=True)
    for k in range(2):
        data = np.vstack([r[k] for r in rows])
        x = StandardScaler().fit(data[:, :-85])
        y = StandardScaler().fit(data[:, -85:])
        X = x.transform(data[:, :-85]).clip(-5, 5)
        Y = y.transform(data[:, -85:]).clip(-5, 5)
        Y[:, -4:] *= [1.4, 2, 2, 2]
        model = MLPRegressor(
            hidden_layer_sizes=(192, 160, 128),
            batch_size=512,
            max_iter=20,
            random_state=271,
            learning_rate_init=0.0016,
            verbose=True,
        )
        model.fit(X, Y)
        joblib.dump((x, y, model), "learned%d.pkl" % k)


def synth(p, sp, ap, length):
    return pw.synthesize(
        *[np.ascontiguousarray(x) for x in (p, sp, ap)], fs, frame_period=10
    )[:length]


def convert(y, model):
    a, sp, ap, p = extract(y)
    x, t, m = model
    z = m.predict(x.transform(local(a)).clip(-5, 5))
    z[:, -4:] /= [1.4, 2, 2, 2]
    z = t.inverse_transform(z)
    s = a[0]
    gate = ndimage.gaussian_filter1d(((s[:, 82] + 42) / 19).clip(0, 1), 0.8)
    blend = gate[:, None]
    env = z[:, :81]
    env = t.mean_[:81] + 1.14 * (env - t.mean_[:81])
    env = blend * (0.92 * env + 0.08 * s[:, :81]) + (1 - blend) * s[:, :81]
    shape = 10 ** (interp1d(bands, env)(freq) / 10)
    energy = sp.sum(1)
    change = (z[:, 82] - s[:, 82]).clip(-7, 7) * gate * 0.65
    shape *= ((energy * 10 ** (change / 10)) / shape.sum(1))[:, None]
    voiced = p > 0
    lp = z[:, 84]
    lp = t.mean_[84] + 1.5 * (lp - t.mean_[84])
    src = s[:, 84]
    lp += 0.34 * (src - np.median(src[p > 0]))
    lp += t.mean_[84] - np.median(lp[voiced])
    newp = np.where(voiced, np.exp(ndimage.gaussian_filter1d(lp, 1.2)).clip(60, 330), 0)
    noise = (0.8 * z[:, 81] + 0.2 * s[:, 81]).clip(-40, -0.01)
    newap = 10 ** (
        interp1d([0, 3000, 8000], np.c_[np.full(len(p), -60), noise, np.zeros(len(p))])(
            freq
        )
        / 20
    )
    newap[~voiced] = 0.999999
    return newp, shape, newap


def reel(name, items):
    parts = []
    for x in items:
        assert np.isfinite(x).all() and x.std() > 0
        parts.extend([x / x.std(), np.zeros(11200)])
    z = np.concatenate(parts)
    wavfile.write(name + ".wav", fs, np.rint(z * 30000 / abs(z).max()).astype("int16"))


def variants(pred, actual):
    p, sp, ap = pred
    q, ref, noise = actual
    energy = sp.sum(1, keepdims=True)
    power = ref.sum(1, keepdims=True)
    shape = ref * (energy / power)
    pitch = np.where((p > 0) & (q > 0), q, p)
    assert np.array_equal(pitch > 0, p > 0)
    assert np.allclose(shape.sum(1), energy[:, 0])
    # Independent replacements first, then cumulative.
    yield "learned", pred
    yield "pitch", (pitch, sp, ap)
    yield "voicing_pitch", (q, sp, ap)
    yield "noise", (p, sp, noise)
    yield "energy", (p, sp * (power / energy), ap)
    yield "voiced_shape", (p, np.where((q > 0)[:, None], shape, sp), ap)
    yield "unvoiced_shape", (p, np.where((q == 0)[:, None], shape, sp), ap)
    yield "shape", (p, shape, ap)
    yield "shape_energy", (p, ref, ap)
    yield "shape_energy_pitch", (q, ref, ap)
    yield "all_aligned", actual


def measure(v):
    a = acoustic.features(v, fs)
    p, t = pw.dio(v, fs, f0_floor=58, f0_ceil=400, frame_period=10)
    p = pw.stonemask(v, p, t, fs)
    level = 20 * np.log10(a[2][: len(p)].clip(1e-8))
    return a[0][: len(p)], p, level - np.percentile(level, 90)


def evaluate(task):
    k, i = task
    name = ["Deep-to-bright", "Bright-to-deep"][k]
    src, tgt = (source, target) if k == 0 else (target, source)
    assert i not in ids and src[i]["text"] == tgt[i]["text"]
    y = wav(src[i])
    pred = convert(y, joblib.load("learned%d.pkl" % k))
    ref = wav(tgt[i])
    b, sp, ap, p = extract(ref)
    rt = synth(p, sp, ap, len(ref))
    a = extract(y)[0]
    idx = np.rint(align(a, (np.arange(len(p))[:, None], b[1]))[:, 0]).astype(int)
    assert len(idx) == len(pred[0]) and (np.diff(idx) >= 0).all()
    actual = p[idx], sp[idx], ap[idx]
    goal, q, level = [x[idx] for x in measure(rt)]
    active = a[2] > 0.035 * a[2].max()
    clips = {}
    rows = []
    for label, params in variants(pred, actual):
        v = synth(*params, len(y))
        assert len(v) == len(y) and np.isfinite(v).all() and v.std() > 0
        clips[label] = v
        env, f, db = measure(v)
        both = active & (q > 0) & (f > 0)
        err = abs(env - goal).mean(1)
        rows.append(
            [
                name,
                i,
                label,
                err[active].mean(),
                err[active & (q > 0)].mean(),
                err[active & (q == 0)].mean(),
                abs(1200 * np.log2(f[both] / q[both])).mean(),
                100 * np.mean((q[active] > 0) != (f[active] > 0)),
                abs(db[active] - level[active]).mean(),
            ]
        )
    if i == "b0460":
        reel(name + "-ML-check", [y, clips["learned"], rt, ref])
        reel(
            name + "-swaps",
            [clips[n] for n in ["learned", "shape", "shape_energy", "all_aligned"]]
            + [rt],
        )
    return rows


if __name__ == "__main__":
    if sys.argv[1:] == ["train"]:
        train_models()
    elif sys.argv[1:] == ["test"]:
        with Pool(4) as workers:
            results = workers.map(evaluate, [(k, i) for k in range(2) for i in held])
        with open("swaps.csv", "w", newline="") as f:
            out = csv.writer(f, lineterminator="\n")
            out.writerow(
                [
                    "direction",
                    "id",
                    "variant",
                    "envelope_db",
                    "voiced_db",
                    "unvoiced_db",
                    "pitch_cents",
                    "voicing_error_pct",
                    "level_db",
                ]
            )
            for group in results:
                for row in group:
                    assert np.isfinite(row[3:]).all()
                    out.writerow(row[:3] + [round(x, 5) for x in row[3:]])
    else:
        sys.exit("Use train or test")
