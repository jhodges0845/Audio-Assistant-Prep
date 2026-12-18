"""Build training-only examples from the existing speaker profiles."""

import re
from difflib import SequenceMatcher
from multiprocessing import Pool
import csv
import numpy as np
from pocketsphinx import Decoder
import study as s
from presence import render
from pathlib import Path


def phones(dec, row):
    dec.set_align_text(" ".join(re.findall("[a-z']+", row["text"].lower())))
    pcm = (s.wav(row) * 32768).astype("int16").tobytes()
    for stage in range(2):
        if stage:
            dec.set_alignment()
        dec.start_utt()
        dec.process_raw(pcm, False, True)
        dec.end_utt()
    return [
        (ph.name, ph.start, ph.duration)
        for word in dec.get_alignment()
        for ph in word
        if ph.duration > 0
    ]


def prepare(i):
    assert i in s.ids
    dec = Decoder(samprate=16000, loglevel="FATAL")
    try:
        aa, bb = [phones(dec, db[i]) for db in (s.source, s.target)]
    except (RuntimeError, ValueError) as exc:
        return i, "failed alignment", 0
    matched = SequenceMatcher(
        None, [x[0] for x in aa], [x[0] for x in bb], autojunk=False
    )
    if matched.ratio() < 0.80:
        return i, "low agreement", 0
    matches = [
        (aa[a + j], bb[b + j])
        for a, b, n in matched.get_matching_blocks()
        for j in range(n)
        if aa[a + j][0] not in ("SIL", "+NSN+", "+SPN+")
    ]
    if not matches:
        return i, "empty", 0
    out = {
        "segments": np.array([[a[1], a[2], b[1], b[2]] for a, b in matches]),
        "labels": np.array([a[0] for a, b in matches]),
    }
    for k, db in enumerate((s.source, s.target)):
        y = s.wav(db[i])
        with np.load(f"profile{k}.npz", allow_pickle=False) as model:
            control = render(y, model, k, np.loadtxt(f"balance{k}.txt"))[1]
        out[f"y{k}"] = y
        out[f"control{k}"] = control
    np.savez(f"phone_cache/{i}.npz", **out)
    return i, "used", len(matches)


if __name__ == "__main__":
    Path("phone_cache").mkdir(exist_ok=True)
    with Pool(5) as workers, open("phone_train.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "status", "pairs"])
        for row in workers.imap(prepare, s.ids[::4]):
            w.writerow(row)
            f.flush()
