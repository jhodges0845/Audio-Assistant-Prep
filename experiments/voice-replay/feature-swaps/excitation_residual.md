# Residual resonance and harmonic contrast

**Research result, not a renderer change.** A second, bounded correction on the
expanded non-neural kernel reduced envelope error on every one of 24 held-out
texts in both directions. The main benefit came from the residual envelope fit.
An independent excitation adjustment improved median-band periodicity on
average, but neither change solved the upper-band gap. The earlier waveform
ML control still had the best reverse envelope and best periodicity and
high-band energy in both directions. No one has listened to or approved these
candidates as part of this evaluation.

## Comparison

Both directions use the same 24 fresh CMU ARCTIC RMS/SLT sentence IDs and
normalized texts, seed 20261225. Exclude all 480 original training items,
previous development material and all three #5 evaluation sets *before*
sampling. Reuse the expanded kernel as a frozen carrier. Two separate ridge
heads fit on the same deterministic 64-pair subset of original training
data (seed 1181); the additional fit uses 19,885/15,850 active source frames
and 13,396/10,936 jointly voiced aligned frames in forward/reverse. No new
speaker pair was assessed. No performance, delivery or emotion changes.

The envelope head predicts the target's residual 52-band centered envelope,
rather than recalculating a single global EQ. The excitation head predicts
four frequency-band contrasts between harmonic and interharmonic bins,
conditioned on source and carrier features. Use separate per-frame bounded
gains in each ablation while retaining carrier phase, pitch and timing.
No target recording, transcript, alignment or text ID is used in conversion.
Training targets are DTW-aligned; evaluation reads its target only after
all candidates have rendered. Different natural phoneme timing remains a
source of measurement error.

Equal sentence-weight means. Each cell is **deep to bright / bright to deep**.
All metrics are distances to the target (smaller is closer); periodicity is
the 1.5–3.5 kHz voiced cosine periodicity proxy. Envelope and adjacent-frame
change use a common DTW-group-mean reference. Upper energy uses the utterance's
3.5–7.5 kHz voiced power ratio. Rows compare the same 24 texts; do not compare
absolute results with earlier studies on different texts or alignment rules.

| Variant | Envelope (dB) | Periodicity gap | Upper-energy gap (dB) | Adjacent-frame error (dB) |
|---|---:|---:|---:|---:|
| Pitch only | 6.665 / 6.552 | .112 / .146 | 8.052 / 6.255 | 3.034 / 3.198 |
| Earlier MLP-assisted waveform control | 4.551 / 4.161 | .080 / .117 | 6.264 / 3.850 | 2.667 / 2.878 |
| Expanded kernel | 4.763 / 4.637 | .099 / .151 | 7.848 / 5.797 | 2.751 / 2.993 |
| + envelope only | 4.523 / 4.397 | .097 / .163 | 7.679 / 5.951 | 2.709 / 2.963 |
| + excitation only | 4.763 / 4.629 | .094 / .139 | 7.838 / 5.804 | 2.751 / 2.998 |
| + both | 4.524 / 4.392 | .091 / .150 | 7.682 / 5.958 | 2.709 / 2.969 |

Against kernel, joint envelope error fell by 0.239/0.246 dB (24/24 sentence
improvements in each direction). Excitation alone reduced periodicity error
on 16/24 and 23/24 sentences, respectively. Adding the envelope head eroded
most of that periodicity benefit in reverse. Forward joint envelope error was
only 0.027 dB below the legacy control on average; this is not evidence it
sounds better. The engineering next step is to isolate fricative/unvoiced
high-band energy and determine whether an explicitly gated correction can
reduce the reverse trade-off on an untouched split. Keep the current renderer
and human listening gate unchanged. No production default or release.

## Replay

Start with the [trajectory environment and licensed inputs](trajectory.md#reproduce),
two frozen expanded kernel profiles plus the six previous numeric baseline
files described there. Keep all recordings, profiles and packaged checkpoints
private. In a new disposable directory containing those inputs and dtw.so:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
# study is the absolute path to this repository's feature-swaps directory.
sha256sum -c "$study/../r17/inputs.sha256"
python "$study/excitation_residual_study.py"
diff -u "$study/excitation_residual.csv" excitation_residual.csv
python "$study/check_excitation_residual.py"
python "$study/excitation_residual.py" source.wav trajectory0.npz excitation0.npz converted.wav
# Direction 1 uses trajectory1.npz + excitation1.npz. Do not mix profiles.
```

Available variants: `envelope`, `excitation`, `joint` (default for this
isolated CLI only). WAV input is 16 kHz mono PCM16. Output is peak-normalized
PCM16; an existing destination is not overwritten. The study's reference
CSV is measured before peak normalization. From this source folder, run
`python -m unittest -v test_excitation_residual test_trajectory` for the
source-only CLI, silence, odd-length neutral reconstruction, mismatch and
no-overwrite regressions. No manual listening is needed to reproduce the
objective result.
