# Voiced and frication-gated high-band corrections

Research experiment only; the shipping voice renderer is unchanged.
The question is whether the same source-only learner can improve the
3.5–7.5 kHz energy gap without losing the resonance and periodicity improvements
of the frozen joint residual from [the prior study](excitation_residual.md).

## Protocol

Use both directions of the original licensed CMU ARCTIC RMS/SLT pairing.
Reproduce the prior joint study independently against its exact CSV before
continuing. Fit only on the same 64 paired training sentences as the previous
study. The voiced branch estimates a training-only median utterance-level
upper-band deficit in dB. The frication branch fits a ridge on source-carrier
band energies, level and frame deltas to an aligned target upper-energy ratio,
using active, unvoiced, high-band-rich frames. The frication label is an
acoustic proxy: stop bursts may enter and this is not a phoneme classifier.
Both branches cap gain at 4 dB, smooth its time course, fade in/out between
3.1 and 7.7 kHz, keep phase and do not change source timing. Neither branch
receives target audio, text, sentence ID or alignment at inference.

Use a fifth 24-text set, seed 20261226, excluding the 480 historical training
IDs/texts, development material and all four previous study sets. Reuse the
same 24 texts for both directions. Preserve the six earlier same-sentence
controls and add voiced-only, frication-only and combined ablations.
Evaluate an identical source-carrier frication mask for all nine variants.
Compute an equally sentence-weighted mean (not a pooled-frame mean).
The training set contained 4,518/2,729 frication-proxy frames, and training
voiced-energy offsets were -3.863/+5.238 dB before capping in forward/reverse.

The fixed objective gate for the combined candidate versus the old joint
carrier is: reduce both the voiced upper-energy gap and frication-proxy error,
with **at most +0.05 dB** envelope error and **at most +0.005** periodicity
mismatch. These are engineering tolerances, not perceptual thresholds.
A failed gate is a useful result, not a reason to remove sentences or tune
on them. No inference about other voices, delivery, runtime, subjective
identity or artifact audibility is justified by these metrics.

## Results and decision

| Mean error, deep to bright / bright to deep | #6 joint | Voiced-only | Frication-only | Both |
|---|---:|---:|---:|---:|
| Envelope (dB) | 4.487 / 4.427 | 4.524 / 4.507 | 4.487 / 4.431 | 4.526 / 4.509 |
| Periodicity (1.5–3.5 kHz) | .112 / .145 | .111 / .142 | .112 / .145 | .111 / .142 |
| Voiced upper-energy gap (dB) | 4.475 / 5.048 | 5.456 / 3.181 | 4.477 / 5.301 | 5.531 / 3.226 |
| Frication-proxy frame error (dB) | 3.968 / 3.440 | 3.908 / 3.549 | 3.820 / 3.247 | 3.773 / 3.336 |

All nine variants (including pitch-only, legacy ML, kernel, envelope and
excitation) are retained in the 432-row CSV and checker. Both directions
failed the fixed combined gate. In reverse, voiced-upper error fell by 1.821
dB and periodicity also improved, but envelope error rose by 0.082 dB
(guard +0.05). In forward, the same calibration worsened voiced-upper energy
by 1.056 dB. Frication-only reduced proxy error in both directions with
little effect on resonance, but did not improve voiced upper energy.
**Do not promote this correction or add it to the listening queue.**
Next test a train/validation-selected direction-specific gain budget
(including a zero-gain option). Separate voiced-state energy bias from
frame-by-frame spectral shape and test on new normalized texts. Do not
choose settings directly on this holdout.

## Reproduce

Follow [the residual study](excitation_residual.md#replay) to obtain both
trajectory and excitation profiles, the frozen legacy profiles and licensed
corpora, in a disposable folder outside Git. Use its pinned Python 3.12/DSP
environment and one BLAS thread. From that folder:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
# study is the absolute path to the repository's feature-swaps folder.
sha256sum -c "$study/../r17/inputs.sha256"
python "$study/highband_gate_study.py"
diff -u "$study/highband_gate.csv" highband_gate.csv
python "$study/check_highband_gate.py"
python "$study/verify_highband_cli.py"
python "$study/highband_gate.py" input.wav trajectory1.npz excitation1.npz highband1.npz output.wav
```

The research CLI accepts only source PCM16 mono 16 kHz and locally generated
numeric profiles. It peak-normalizes on WAV export and rejects overwrite;
study metrics use unnormalized samples. Always keep fitted profiles, real
audio, data and listening keys private.
