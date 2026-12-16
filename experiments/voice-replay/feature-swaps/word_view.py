"""Generate the offline listening view and CSV from local study reels."""

from pathlib import Path
import numpy as np
from scipy import signal
from scipy.io import wavfile
import io, base64, json, csv
import study as s
from timing import limit
from scipy.ndimage import gaussian_filter1d

# Frozen PocketSphinx 5.0.4 set_align_text word boundaries (centiseconds).
bounds = [
    [0, 25, 58, 83, 134, 168, 264, 274, 306, 361, 457, 513, 546],
    [16, 27, 52, 74, 122, 146, 212, 233, 263, 308, 367, 415, 465],
]
words = "The more his opponents grew excited the more Ernest deliberately excited them".split()
names = [
    "Balance",
    "Consonants",
    "More source",
    "Benchmark",
    "Target",
    "Native rebuild",
    "Source",
    "ML profile",
    "Waveform",
    "Filtered",
    "One pass",
    "Two passes",
]
edges = [0, 300, 900, 1800, 3200, 5200, 8000]


def read(path, n, idx):
    rate, x = wavfile.read(path)
    assert rate == 16000 and x.ndim == 1
    return x[(n + 11200) * idx : (n + 11200) * idx + n] / 32768.0


def audio(x, scale):
    buf = io.BytesIO()
    wavfile.write(buf, 16000, np.rint(x * scale).astype("int16"))
    return base64.b64encode(buf.getvalue()).decode()


def stats(x):
    f, _, z = signal.stft(x, 16000, nperseg=400, noverlap=320, nfft=512)
    e = (abs(z) ** 2).sum(1)
    return np.array(
        [
            10 * np.log10(e[(f >= a) & (f < b)].sum() / e.sum())
            for a, b in zip(edges, edges[1:])
        ]
    )


def direction(k):
    name = ["Deep-to-bright", "Bright-to-deep"][k]
    root = name + "-b0460-"
    src, tgt = (s.source, s.target) if k == 0 else (s.target, s.source)
    y = s.wav(src["b0460"])
    raw = s.wav(tgt["b0460"])
    n = len(y)
    a = s.extract(y)[0]
    b, sp, ap, p = s.extract(raw)
    rt = s.synth(p, sp, ap, len(raw))
    path = s.align(a, (np.arange(len(p))[:, None], b[1]))[:, 0]
    pos = gaussian_filter1d(limit(path, 0.75, 1.4), 1.25, mode="nearest")
    xs = [read(root + "articulation.wav", n, i) for i in range(4)]
    reel = wavfile.read(root + "articulation.wav")[1]
    assert np.corrcoef(reel[4 * (n + 11200) :][: len(raw)], raw)[0, 1] > 0.99999
    xs.extend([raw, rt, y])
    xs.extend(
        read(root + f + ".wav", n, j)
        for f, j in [
            ("profile", 2),
            ("texture-test", 2),
            ("buzz", 1),
            ("closer", 1),
            ("closer", 2),
        ]
    )
    scale = 30000 / max(abs(x).max() / x.std() for x in xs)
    data = []
    for j, x in enumerate(xs):
        lines = np.array(bounds[k])
        if j in (4, 5):
            lines = np.array(bounds[1 - k])
        if j == 3:
            lines = np.rint(np.interp(bounds[1 - k], pos, np.arange(len(pos)))).astype(
                int
            )
        assert np.all(np.diff(lines) > 0)
        bins = [(int(u) * 160, int(v) * 160) for u, v in zip(lines, lines[1:])]
        x = x / x.std()
        spec = [stats(x)] + [stats(x[u:v]) for u, v in bins]
        pitch = s.measure(x)[1]
        f, t, z = signal.stft(x, 16000, nperseg=512, noverlap=432, nfft=512)
        power = abs(z) ** 2
        # Frequency samples are more closely spaced in the lower range.
        freqs = 1000 * (9 ** np.linspace(0, 1, 73) - 1)
        band = np.stack(
            [
                (
                    power[(f >= lo) & (f < hi)].mean(0)
                    if ((f >= lo) & (f < hi)).any()
                    else power[np.argmin(abs(f - lo))]
                )
                for lo, hi in zip(freqs, freqs[1:])
            ]
        )
        db = 10 * np.log10(band.clip(1e-10))
        db = gaussian_filter1d(db, 1, axis=1)
        width = 600
        aligned = np.interp(
            np.linspace(0, 12, width, endpoint=False), np.arange(13), lines
        )
        pidx = np.rint(aligned).astype(int).clip(0, len(pitch) - 1)
        heat = db[:, np.rint(aligned * 2).astype(int).clip(0, len(t) - 1)]
        wave = np.array([np.sqrt(np.mean(x[u:v] ** 2)) for u, v in bins])
        data.append(
            dict(
                name=names[j],
                bounds=lines.tolist(),
                audio=audio(x, scale),
                duration=len(x) / 16000,
                bands=np.round(spec, 3).tolist(),
                pitch=np.rint(pitch[pidx]).astype(int).tolist(),
                heat=np.rint(heat).astype(int).tolist(),
                level=np.round(20 * np.log10(wave), 2).tolist(),
            )
        )
    return data


if __name__ == "__main__":
    data = [direction(k) for k in range(2)]
    with open("word_bands.csv", "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "direction",
                "version",
                "word_index",
                "word",
                "start_s",
                "end_s",
                "mean_abs_gap_db",
            ]
            + ["delta_" + str(x) for x in edges[:-1]]
        )
        for direction_name, group in zip(["Deep-to-bright", "Bright-to-deep"], data):
            for take in group:
                for j, w in enumerate(["Full"] + words):
                    dif = np.subtract(take["bands"][j], group[4]["bands"][j])
                    times = (
                        [0, take["duration"]]
                        if j == 0
                        else (np.array(take["bounds"][j - 1 : j + 1]) / 100).tolist()
                    )
                    writer.writerow(
                        [
                            direction_name,
                            take["name"],
                            j,
                            w,
                            *times,
                            round(abs(dif).mean(), 3),
                            *dif.round(3),
                        ]
                    )
    payload = json.dumps(dict(words=words, data=data), separators=(",", ":"))
    Path("word_data.json").write_text(payload)
    template = Path(__file__).with_name("word_view.html")
    if template.exists():
        Path("Voice-comparison.html").write_text(
            template.read_text().replace("__PAYLOAD__", payload)
        )
