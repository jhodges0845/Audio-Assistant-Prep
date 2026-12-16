"""Plot all eligible word tokens in the unseen split."""

import csv
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

with open("phone_words.csv") as f:
    rows = [r for r in csv.DictReader(f) if r["id"] != "b0460"]
fig = plt.figure(figsize=(9, 11.5))


def text(x, y, s, size=11, bold=False, color="#18334b"):
    fig.text(
        x,
        y,
        s,
        va="top",
        fontsize=size,
        color=color,
        weight="bold" if bold else "normal",
        linespacing=1.4,
    )


text(
    0.065,
    0.96,
    "AUDIO ASSISTANT    /    PHONEME STUDY                                      12 NEW LINES",
    10,
    True,
    "#006960",
)
text(0.065, 0.915, "Progress varies from word to word", 24, True)
text(
    0.065,
    0.87,
    "Each dot is one word in one conversion direction. Distance from the recording is\nmeasured in the 3.2–5.2 kHz band. Dots below the diagonal moved closer to the target.",
)
for k, lab in enumerate(["Deep to bright", "Bright to deep"]):
    g = [r for r in rows if int(r["k"]) == k]
    a, b = [np.abs([float(r["delta_" + v]) for r in g]) for v in ["control", "context"]]
    upper = np.ceil(max(a.max(), b.max())) + 1
    ax = fig.add_axes([0.105 + 0.48 * k, 0.535, 0.342, 0.265])
    ax.plot([0, upper], [0, upper], color="#9aaeba", ls="--")
    ax.scatter(
        a, b, c=np.where(b < a, "#007c70", "#c35b21"), s=23, alpha=0.78, linewidths=0
    )
    ax.set(
        xlim=(0, upper),
        ylim=(0, upper),
        xlabel="Previous error (dB)",
        ylabel="New error (dB)",
    )
    ax.set_title(lab, fontsize=13, color="#18334b", weight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    text(
        0.10 + 0.48 * k,
        0.481,
        f"{sum(b<a)} of {len(g)} closer    /    {a.mean():.2f} → {b.mean():.2f} dB",
        11,
        True,
        "#006960",
    )
text(0.07, 0.439, "●  Closer to target", 10, True, "#007c70")
text(0.34, 0.439, "●  Farther from target", 10, True, "#b94c14")
text(0.065, 0.39, "Listen for “smoothly” and “expected”", 17, True)
text(
    0.065,
    0.352,
    "New line b0017    /    Signed difference from target in dB. Blue means less energy, orange more.",
    10,
)
g = [r for r in rows if r["id"] == "b0017"]
x = np.array(
    [
        [float(r["delta_" + v]) for r in g if int(r["k"]) == k]
        for k in [0, 1]
        for v in ["control", "context"]
    ]
)
ax = fig.add_axes([0.25, 0.165, 0.7, 0.13])
ax.imshow(
    x,
    aspect="auto",
    cmap=LinearSegmentedColormap.from_list("c", ["#185f97", "#f1f4f6", "#b54710"]),
    vmin=-11,
    vmax=11,
)
ax.set_xticks(range(x.shape[1]), [r["word"] for r in g if r["k"] == "0"], fontsize=8)
ax.xaxis.tick_top()
ax.set_yticks(
    range(4),
    [
        "Deep → bright   1",
        "Deep → bright   3",
        "Bright → deep   1",
        "Bright → deep   3",
    ],
    fontsize=9,
)
ax.tick_params(length=0, pad=6)
ax.spines[:].set_visible(False)
for (i, j), v in np.ndenumerate(x):
    ax.text(
        j,
        i,
        f"{v:+.1f}",
        color="white" if abs(v) > 7 else "#162e40",
        ha="center",
        va="center",
        fontsize=10,
    )
text(
    0.065,
    0.127,
    "Take 3 moved both named words closer in both directions. “Everything” moved farther.\nThe full-line improvement does not establish naturalness or speaker identity.",
    10,
)
text(
    0.065,
    0.063,
    "CMU ARCTIC   /   Approximate word cuts of at least 150 ms in both readings. Shorter words omitted.",
    9,
    False,
    "#496276",
)
fig.savefig("Phoneme-results.pdf")
fig.savefig("phone-preview.png", dpi=75)
