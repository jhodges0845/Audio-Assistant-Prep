"""Make a compact visual report from word_view.py output."""

import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from pathlib import Path

D = json.loads(Path("word_data.json").read_text())
navy = "#142e42"
muted = "#435d72"
teal = "#006e67"
blue = "#1769a0"
orange = "#ac4615"
cmap = LinearSegmentedColormap.from_list("delta", [blue, "#f4f6f8", orange])


def delta(k, v=0):
    g = D["data"][k]
    return np.array(g[v]["bands"]) - g[4]["bands"]


def write(x, y, s, size=11, color=navy, bold=False, align="left"):
    fig.text(
        x,
        y,
        s,
        fontsize=size,
        ha=align,
        va="top",
        color=color,
        weight="bold" if bold else "normal",
        linespacing=1.45,
    )


def page(i, h, sub):
    global fig
    fig = plt.figure(figsize=(9, 11.6), facecolor="white")
    write(
        0.06,
        0.962,
        "AUDIO ASSISTANT    /    VOICE COMPARISON                                       B0460     •     0"
        + str(i)
        + " / 03",
        10,
        teal,
        True,
    )
    write(0.06, 0.921, h, 23, navy, True)
    write(0.06, 0.874, sub, 11, muted)
    write(
        0.06,
        0.037,
        "CMU ARCTIC   /   RMS ↔ SLT     •     One sentence, 16 kHz     •     Word boundaries are approximate.",
        9,
        muted,
    )


def matrix(rect, A, rows, cols, cap=9, signed=True):
    ax = fig.add_axes(rect)
    n, m = A.shape
    for r in range(n):
        for c in range(m):
            x = A[r, c]
            v = np.clip(x / cap, -1, 1)
            color = cmap((v + 1) / 2) if signed else plt.cm.Blues(0.05 + 0.87 * v)
            ax.add_patch(Rectangle((c, r), 1, 1, fc=color, ec="white", lw=2))
            label = (f"{x:+.1f}" if signed else f"{x:.1f}") if abs(x) >= 0.05 else "0"
            ax.text(
                c + 0.5,
                r + 0.5,
                label,
                ha="center",
                va="center",
                fontsize=10,
                color="white" if abs(v) > 0.68 else navy,
                weight="bold" if abs(v) > 0.68 else "normal",
            )
    ax.set(xlim=(0, m), ylim=(n, 0))
    ax.set_xticks(np.arange(m) + 0.5, cols, fontsize=9, color=muted)
    ax.set_yticks(np.arange(n) + 0.5, rows, fontsize=10, color=navy)
    ax.tick_params(axis="both", length=0, pad=7)
    ax.xaxis.tick_top()
    for spine in ax.spines.values():
        spine.set_visible(False)


def save():
    pdf.savefig(fig)
    plt.close(fig)


with PdfPages("Voice-comparison.pdf") as pdf:
    page(
        1,
        "One EQ setting misses the problem",
        "The same band can be too strong on one word and too weak on the next.\nThese are measured differences in energy, not ratings of voice quality.",
    )
    write(0.06, 0.804, "Where take 1 differs from the original target", 15, navy, True)
    write(
        0.06,
        0.768,
        "3.2–5.2 kHz  /  share of each word’s energy relative to take 5, in dB",
        10,
        muted,
    )
    ax = fig.add_axes([0.28, 0.482, 0.63, 0.235])
    idx = [4, 6, 9, 10, 11, 12]
    for j in range(len(idx)):
        ax.axhline(j + 0.5, c="#dce5e9", lw=0.6)
    ax.axvline(0, c=navy, lw=1)
    for k, col in [(0, teal), (1, "#8356a5")]:
        vals = delta(k)[idx, 4]
        ax.barh(np.arange(len(idx)) + (k - 0.5) * 0.34, vals, 0.28, color=col)
        for j, v in enumerate(vals):
            ax.text(
                v + np.sign(v) * 0.28,
                j + (k - 0.5) * 0.34,
                f"{v:+.1f}",
                va="center",
                ha="left" if v > 0 else "right",
                color=col,
                weight="bold",
                fontsize=9,
            )
    ax.set_xlim(-11, 11)
    ax.set_ylim(len(idx) - 0.5, -0.5)
    ax.set_yticks(
        range(len(idx)),
        [
            "opponents",
            "excited (1)",
            "Ernest",
            "deliberately",
            "excited (2)",
            "them",
        ],
        fontsize=11,
    )
    ax.tick_params(length=0, colors=navy, pad=6)
    for spine in ax.spines.values():
        spine.set_visible(False)
    write(0.28, 0.738, "●  Deep to bright", 10, teal, True)
    write(0.57, 0.738, "●  Bright to deep", 10, "#8356a5", True)
    write(0.06, 0.424, "How much did each change close the gap?", 15, navy, True)
    write(
        0.06,
        0.388,
        "Full sentence  /  mean absolute difference across six bands, in dB. Lower is closer.",
        10,
        muted,
    )
    matrix(
        [0.25, 0.242, 0.69, 0.085],
        np.array(
            [
                [abs(delta(k, i)[0]).mean() for i in [6, 7, 10, 0, 1, 2, 3, 5]]
                for k in range(2)
            ]
        ),
        ["Deep to bright", "Bright to deep"],
        [
            "Source",
            "ML",
            "One\npass",
            "1\nBalance",
            "2\nUnvoiced",
            "3\nUpper",
            "4\nMapped",
            "Native\nrebuild",
        ],
        4,
        False,
    )
    write(0.06, 0.207, "Why the averages can mislead", 13, teal, True)
    write(
        0.06,
        0.177,
        "The ML version scored well here but sounded robotic in listening tests. Take 4 and\nthe native rebuild both use the target recording. They show how much the processing\nchanges the voice. They cannot demonstrate conversion from the source alone.",
        10.6,
        muted,
    )
    write(
        0.06,
        0.097,
        "Next test    Compare vowels and consonants separately before changing the whole track.",
        10,
        navy,
        True,
    )
    save()
    for k, direction in enumerate(["Deep to bright", "Bright to deep"]):
        page(
            2 + k,
            direction,
            "Take 1 compared with the original target, word by word. Each row uses the energy\nwithin that word. The two occurrences of “excited” are shown separately.",
        )
        write(0.06, 0.806, "Frequency balance by word", 15, navy, True)
        write(0.55, 0.801, "−  Less energy", 10, blue, True)
        write(0.76, 0.801, "+  More energy", 10, orange, True)
        labels = [
            "The",
            "more (1)",
            "his",
            "opponents",
            "grew*",
            "excited (1)",
            "the",
            "more (2)",
            "Ernest",
            "deliberately",
            "excited (2)",
            "them",
        ]
        matrix(
            [0.235, 0.393, 0.705, 0.339],
            delta(k)[1:],
            labels,
            ["0–300 Hz", "300–900", "0.9–1.8k", "1.8–3.2k", "3.2–5.2k", "5.2–8k"],
        )
        write(
            0.06,
            0.375,
            "* “Grew” is sensitive to the exact word cut. Colors saturate at ±9 dB.",
            9.5,
            muted,
        )
        write(0.06, 0.328, "What changed across takes?", 15, navy, True)
        write(
            0.06,
            0.295,
            "Average absolute gap across six bands for selected words, in dB. Darker means farther.",
            10,
            muted,
        )
        matrix(
            [0.235, 0.099, 0.705, 0.128],
            np.array([abs(delta(k, i)[idx]).mean(1) for i in [0, 1, 2, 3, 5]]),
            [
                "1  Balance",
                "2  Unvoiced",
                "3  Upper detail",
                "4  Benchmark",
                "Native rebuild",
            ],
            ["Opponents", "Excited 1", "Ernest", "Deliberately", "Excited 2", "Them"],
            5,
            False,
        )
        save()
