"""Render before matching against the target-assisted timing reference."""

import csv, tempfile, subprocess, sys, shutil
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import joblib
import study as s
from profile_infer import convert
from timing import limit
from clarity import interpolate

texts = {s.source[i]["text"].casefold() for i in s.ids + s.held}
fresh = []
for i in sorted(s.pool):
    text = s.source[i]["text"].casefold()
    if text not in texts and len(text) > 35:
        fresh.append(i)
        texts.add(text)
    if len(fresh) == 8:
        break
assert len(fresh) == 8 and not set(fresh) & set(s.ids + s.held)


def isolate(k, y, result):
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        shutil.copy(Path(__file__).with_name("profile_infer.py"), root)
        shutil.copy(f"profile{k}.npz", root / "voice.npz")
        s.wavfile.write(root / "source.wav", 16000, (y * 32768).astype("int16"))
        subprocess.run(
            [
                sys.executable,
                "-E",
                "-P",
                "profile_infer.py",
                "source.wav",
                "voice.npz",
                "output.wav",
            ],
            cwd=root,
            check=True,
        )
        rate, pcm = s.wavfile.read(root / "output.wav")
        assert rate == 16000 and np.array_equal(
            pcm, np.rint(result * (30000 / abs(result).max())).astype("int16")
        )


def evaluate(task):
    k, i = task
    name = ["Deep-to-bright", "Bright-to-deep"][k]
    src, tgt = (s.source, s.target) if k == 0 else (s.target, s.source)
    y = s.wav(src[i])
    with np.load(f"profile{k}.npz", allow_pickle=False) as profile:
        new = convert(y, profile)
    old = s.synth(*s.convert(y, joblib.load(f"learned{k}.pkl")), len(y))
    if i in ["b0460", fresh[0]]:
        isolate(k, y, new)
    ref = s.wav(tgt[i])
    a = s.extract(y)[0]
    b, sp, ap, p = s.extract(ref)
    path = s.align(a, (np.arange(len(p))[:, None], b[1]))[:, 0]
    bench = s.synth(*interpolate(limit(path, 0.75, 1.4), p, sp, ap), len(y))
    if i in ["b0460", fresh[0]]:
        s.reel(name + "-" + i + "-profile", [y, old, new, bench])
    active = a[2] > 0.035 * a[2].max()
    rows = []
    for goal, reference in [
        ("timing3", s.measure(bench)),
        ("raw", [r[np.rint(path).astype(int)] for r in s.measure(ref)]),
    ]:
        env, pitch, level = reference
        for label, v in [("prior", old), ("candidate", new)]:
            e, f, l = s.measure(v)
            mask = active & (pitch > 0) & (f > 0)
            rows.append(
                [
                    name,
                    "fresh" if i in fresh else "development",
                    i,
                    goal,
                    label,
                    abs(e - env)[active].mean(),
                    abs(e - env)[active & (pitch > 0)].mean(),
                    abs(1200 * np.log2(f[mask] / pitch[mask])).mean(),
                    100 * ((f > 0) != (pitch > 0))[active].mean(),
                    abs(l - level)[active].mean(),
                ]
            )
    return rows


if __name__ == "__main__":
    print(fresh, flush=True)
    with Pool(4) as pool:
        results = pool.map(evaluate, [(k, i) for k in range(2) for i in s.held + fresh])
    with open("profile.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "direction",
                "split",
                "id",
                "reference",
                "model",
                "envelope_db",
                "voiced_db",
                "pitch_cents",
                "voicing_error_pct",
                "level_db",
            ]
        )
        for group in results:
            for row in group:
                assert np.isfinite(row[5:]).all()
                w.writerow(row[:5] + [round(x, 5) for x in row[5:]])
