"""Visualize residual components and pitch trajectories from the diagnostic reels."""

import csv
from statistics import mean
import numpy as np
from scipy.io import wavfile
import matplotlib.pyplot as plt
import pyworld as pw

with open("dynamics.csv") as f:
    rows = list(csv.DictReader(f))
fig = plt.figure(figsize=(9, 11.5))
navy = "#172f42"
teal = "#00786e"
purple = "#7852a1"


def text(x, y, s, size=11, strong=False, color=navy):
    fig.text(
        x,
        y,
        s,
        va="top",
        fontsize=size,
        color=color,
        weight="bold" if strong else "normal",
        linespacing=1.5,
    )


text(0.065, 0.96, "AUDIO ASSISTANT     /     28 LINES  ×  2 DIRECTIONS", 10, True, teal)
text(0.065, 0.915, "How much of the gap changes over time?", 22, True)
text(
    0.065,
    0.862,
    "Most of the remaining squared spectral error comes from the way the frequency bands\nrise and fall across the sentence. Alignment differences are part of that measurement.",
)
colors = ["#49627c", "#bc5c28", teal]
for x, label, color in zip(
    [0.065, 0.305, 0.545],
    ["Average shape", "Amount of variation", "Pattern over time"],
    colors,
):
    text(x, 0.787, "●  " + label, 10, True, color)
for k, d in enumerate(["Deep-to-bright", "Bright-to-deep"]):
    group = [
        r
        for r in rows
        if r["direction"] == d and r["target"] == "raw" and r["frames"] == "all"
    ]
    ax = fig.add_axes([0.24, 0.715 - 0.06 * k, 0.695, 0.044])
    text(0.064, 0.744 - 0.06 * k, d.replace("-", " "), 10, True)
    pos = 0
    for c, col in zip(["mean_pct", "spread_pct", "trajectory_pct"], colors):
        val = mean(float(r[c]) for r in group)
        ax.barh(0, val, left=pos, color=col, height=0.95)
        ax.text(
            pos + val / 2,
            0,
            f"{val:.1f}%",
            ha="center",
            va="center",
            color="white",
            fontsize=7,
            weight="bold",
        )
        pos += val
    ax.set_xlim(0, 100)
    ax.axis("off")
text(
    0.065,
    0.632,
    "Against the aligned natural target. This does not measure perceived quality or isolate a cause.",
    9.4,
)
text(0.065, 0.58, "Where pitch still follows the source", 16, True)
text(
    0.065,
    0.54,
    "“Everything was working smoothly, better than I had expected.”   /   b0017",
    11,
)
text(0.065, 0.5, "●  Conversion", 10, True, teal)
text(0.295, 0.5, "●  Timing reference", 10, True, purple)
text(0.59, 0.5, "●  Source", 10, True, "#68778a")
for k, name in enumerate(["Deep-to-bright", "Bright-to-deep"]):
    fs, y = wavfile.read(name + "-b0017-phones.wav")
    clips = np.split(y.astype(float) / 32768, 4)
    # Use the original recordings from the replay dataset, not the opposite conversion.
    import pyarrow.parquet as pq, io

    table = pq.read_table(["rms.parquet", "slt.parquet"][k], columns=["file", "audio"])
    j = next(
        j
        for j, x in enumerate(table["file"].to_pylist())
        if x.split("-")[1][:5] == "b0017"
    )
    source = (
        wavfile.read(io.BytesIO(table["audio"][j].as_py()["bytes"]))[1].astype(float)
        / 32768
    )
    ax = fig.add_axes([0.12, 0.322 - 0.19 * k, 0.81, 0.117])
    for x, col in [(source, "#919ba9"), (clips[3], purple), (clips[2], teal)]:
        x = np.ascontiguousarray(x[: len(source)])
        p, t = pw.dio(x, 16000, f0_floor=58, f0_ceil=400, frame_period=10)
        p = pw.stonemask(x, p, t, 16000)
        p[p == 0] = np.nan
        p = 12 * np.log2(p / np.nanmedian(p))
        ax.plot(t, p, lw=1.6, color=col)
    ax.set_ylabel("Semitones", fontsize=9)
    ax.set_xlim(0, len(source) / 16000)
    ax.set_ylim(-8, 9)
    ax.grid(alpha=0.15)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)
    ax.set_title(
        name.replace("-", " ") + "    /    elapsed seconds",
        fontsize=10,
        loc="left",
        weight="bold",
        color=navy,
    )
text(
    0.065,
    0.087,
    "Each curve is centered on its own median pitch. Gaps are unvoiced or untracked segments.\nPitch similarity may reflect the original delivery. It does not establish a speaker match.",
    9.5,
)
fig.savefig("Voice-dynamics.pdf")
fig.savefig("dynpreview.png", dpi=72)
