"""Score whole-word relative power only after rendering source-only variants."""

import csv, re
from multiprocessing import Pool
from pocketsphinx import Decoder
import numpy as np
from phone_eval import s, unseen, convert
from presence import balance


def boundaries(row):
    decoder = Decoder(samprate=16000, loglevel="FATAL")
    decoder.set_align_text(" ".join(re.findall("[a-z']+", row["text"].lower())))
    decoder.start_utt()
    decoder.process_raw((s.wav(row) * 32768).astype("int16").tobytes(), False, True)
    decoder.end_utt()
    return [
        (w.word.split("(")[0], w.start_frame * 160, (w.end_frame + 1) * 160)
        for w in decoder.seg()
        if not w.word.startswith("<")
    ]


def test(task):
    k, i = task
    src, tgt = (s.source, s.target) if k == 0 else (s.target, s.source)
    y = s.wav(src[i])
    with np.load(f"profile{k}.npz", allow_pickle=False) as profile, np.load(
        f"phones{k}.npz", allow_pickle=False
    ) as model:
        items = convert(y, profile, k, np.loadtxt(f"balance{k}.txt"), model)
    ref = s.wav(tgt[i])
    try:
        a, b = boundaries(src[i]), boundaries(tgt[i])
    except (ValueError, RuntimeError):
        return []
    if [r[0] for r in a] != [r[0] for r in b]:
        return []
    rows = []
    for j, ((word, u, v), (_, l, r)) in enumerate(zip(a, b)):
        if min(v - u, r - l) < 2400:
            continue
        dest = balance(ref[l:r])
        errors = [balance(z[u:v]) - dest for z in items]
        rows.append(
            [
                k,
                i,
                j,
                word,
                *[round(e[4], 3) for e in errors],
                *[round(abs(e).mean(), 3) for e in errors],
            ]
        )
    return rows


if __name__ == "__main__":
    with Pool(4) as pool:
        groups = pool.map(test, [(k, i) for k in range(2) for i in unseen + ["b0460"]])
    with open("phone_words.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            ["k", "id", "index", "word"]
            + [
                x + "_" + v
                for x in ["delta", "mae"]
                for v in ["control", "global", "phone", "context"]
            ]
        )
        for rows in groups:
            w.writerows(rows)
