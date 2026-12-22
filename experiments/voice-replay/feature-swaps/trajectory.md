# Non-neural trajectory mapping, 2026-12-22

## Decision

Keep the existing renderer unchanged. A strictly non-neural learner can close
a considerable portion of the spectral gap in both directions, but the
MLP-assisted waveform renderer still wins on the aggregate objective measures.
The earlier "ML" profiles were feed-forward neural networks, even though their
synthesis was conventional DSP. This experiment uses ridge regression, soft
cluster residuals and a random Fourier feature approximation of a Gaussian
kernel; no neural weights are used by the new renderer. No emotion, delivery
or runtime optimization was attempted.

## Baseline and validation

Main at ee3ae586a22c1470c27e69c2da3f15b5604db2b4 passed core CI on
Ubuntu, Windows and WORLD-only (run 50412287907). Both original CMU ARCTIC
parquets passed the Round 17 SHA-256 check; Round 17 and 18 outputs matched
their pinned hashes exactly with local FFmpeg 7.1.6. All 13 previous
feature-swap CSV checkers passed. The saved prior numeric profiles reproduced
context take 3 in the four b0460/b0017 phone reels with normalized waveform
correlation above 0.99999999. This is a reproduction check, not new listening
approval. Prior feedback includes crackling, muffling, buzzing and stuttering;
the latest phone-aware candidate was still short of the target.

## Protocol

Use the same paired RMS/SLT recordings, 16 kHz mono. Train only on the original
160 Round 17 training IDs (pilot), then the existing 480 training IDs
(expanded). The new model uses a training-only median pitch ratio (1.831 /
0.546 pilot and 1.836 / 0.545 expanded), Praat PSOLA, the previously explored
85/44 Hz high-pass filters and a phase-preserving spectral correction.
Compare one pooled correction, framewise ridge, surrounding frames at
±30/80 ms with ridge and soft cluster residual, and finally a 1,024-feature
RBF approximation learned on the trajectory residual. All variants retain
source timing and length. Gain is temporally and spectrally smoothed, bounded,
faded at low level and approximately frame-power compensated. This does not
guarantee absence of audible artifacts.

Select three independent 24-text sets using seeds 20261222, 20261223 and
20261224, excluding all 480 training IDs and normalized texts, all 28 prior
development IDs/texts and every earlier new evaluation ID/text. The expanded
study was designed after examining the pilot; the balance study was designed
after examining the expanded results. Each new comparison uses its own fresh
split. Both directions use the same texts. No selection is based on a candidate
score. There is no evidence here for unseen speaker generalization.

## Results

Equal sentence-weight means (dB, lower is closer); all generated clips had
source duration and finite nonzero audio. Evaluation aligns the natural target
to source timing only **after** conversion. The first two experiments use
rounded monotonic alignment and the 52-band centered spectral envelope on the
active source mask. Adjacent-frame delta error measures trajectory increments
on adjacent active frames. It includes alignment/estimation error and is not
a glitch detector.

| Pilot, 24 fresh texts per direction | Deep → bright | Bright → deep |
| --- | ---: | ---: |
| Pitch only | 6.636 | 6.689 |
| Pooled EQ | 6.203 | 6.225 |
| Frame regression | 5.041 | 5.003 |
| Trajectory | 4.932 | 4.921 |
| Existing MLP-assisted waveform/context | 4.451 | 4.225 |

| Expanded, another 24 fresh texts per direction | Deep → bright | Bright → deep |
| --- | ---: | ---: |
| Pitch only | 6.687 | 6.687 |
| Pooled EQ | 6.270 | 6.234 |
| Frame regression | 5.085 | 5.013 |
| Trajectory | 4.967 | 4.919 |
| Kernel residual | 4.819 | 4.793 |
| Existing MLP-assisted waveform/context | 4.549 | 4.310 |

Kernel improves over trajectory and pitch-only on the same expanded holdout:
28% lower envelope error than pitch-only in both directions. Adjacent-frame
error falls from 3.083 to 2.791 and 3.317 to 3.115 dB (legacy 2.710/3.001).
Kernel still trails legacy (approximately 6%/11% greater envelope error).
Do not compare the two different holdout means as if they were paired results.

## Artifact investigation

In the expanded evaluation, kernel sub-65 Hz energy was −51.49/−33.03 dB
relative to total voiced power, compared with legacy −50.90/−28.43 dB.
Lower bass power is not necessarily better. Kernel 1.5–3.5 kHz periodicity
gap to the target was 0.112/0.150 (legacy 0.084/0.124), and its 3.5–7.5 kHz
relative energy gap was 6.59/5.77 dB (legacy 4.65/4.92). These diagnostics
suggest more upper-spectrum work, not an established elimination of buzz.

Test a separate six-band power correction fitted with ridge on 160 original
training pairs, holding the expanded kernel and pitch fixed. It operates on
the recorded carrier with a bounded 6 dB correction and preserves phase.
Score on a third 24-text set. The envelope metric in this study uses mean
target envelope over each DTW group instead of rounding the alignment; compare
only its two variants.

| Third holdout metric | Deep → bright kernel / balanced | Bright → deep kernel / balanced |
| --- | ---: | ---: |
| Envelope error (dB) | 4.851 / 4.894 | 4.806 / 4.771 |
| 3.5–7.5 kHz energy gap (dB) | 5.588 / 4.888 | 4.658 / 4.847 |
| Periodicity gap | 0.110 / 0.107 | 0.152 / 0.153 |

The correction improves upper-band balance deep-to-bright at a small envelope
cost; the reverse direction regresses on that measure. Do not promote it by
default in either direction without blind listening. The earlier high-pass
and temporal gating remain controls. Neither duration preservation nor smooth
gain proves absence of buzzing, crackling, stuttering or muffling.

## Reproduce

Use Linux/WSL, Python 3.12, gcc/g++, one BLAS thread and the verified inputs from
[Round 17](../README.md). Follow [profile.md](profile.md), [presence.md](presence.md)
and [phones.md](phones.md) to recreate the prior numeric profiles and balance
settings, or use the previously saved private set. This run used the saved set
with these SHA-256 values:

```text
c5d7f3f3e68cb51085973382914a460bc6335c60508a408ee8851d919a379a2b  profile0.npz
4f1db838bacb26f91edb0d2a439dc171a21c2ecbd9d29c5b4602b67168a71fbf  profile1.npz
efd8fbb1a798006c97fbcaa6da90ffe6ef223918d08c6e8499cf5f3cc1d8fa7b  phones0.npz
b5deccea40bbe6e1f2d7bf3778b4cc58d8518b9e255f23434299d4f63f2e0657  phones1.npz
d0612226dc5c08ed1d79f4f422a6b703c9af14793864a1ee3d5524a9519920d0  balance0.txt
eb6db52f6143577de72794f86beeb83b6919ceeb2dcdf2e904cbf39f9cf3ee85  balance1.txt
```

From a disposable work directory containing those six files, the two parquets
and compiled dtw.so, using an absolute path to this folder as `study`:

```bash
python -m pip install setuptools==80.10.2 numpy==2.3.5 scipy==1.17.0 scikit-learn==1.8.0 pyarrow==26.0.1 joblib==1.5.3 praat-parselmouth==0.4.7 pyworld==0.3.5 pocketsphinx==5.0.4
sha256sum -c "$study/../r17/inputs.sha256"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python "$study/trajectory_study.py"
diff -u "$study/trajectory_pilot.csv" trajectory.csv
# Run the expanded stage in a separate disposable directory with the same inputs.
python "$study/trajectory_study.py" --expanded
diff -u "$study/trajectory_expanded.csv" trajectory.csv
python "$study/trajectory_balance_study.py"
diff -u "$study/trajectory_balance.csv" trajectory_balance.csv
python "$study/trajectory_audition.py"
```

The second and third commands create fresh profiles locally. Numeric differences
can occur with library/compiler changes; investigate rather than updating
reference values silently. The standalone converter uses only a WAV and a
numeric profile (no matching recording or transcript):

```bash
python "$study/trajectory.py" source.wav trajectory0.npz output.wav --variant kernel
# trajectory1.npz reverses direction.
```

Both directions were verified in separate temporary folders containing only
trajectory.py, its previous.py DSP helper, a profile and input WAV; PCM matched
the in-process inference exactly and rerunning refused to overwrite. Seven
synthetic tests and the three CSV matrix checks passed. The notebook
[trajectory.ipynb](trajectory.ipynb) renders tables and plots from CSV only.

## Next gate

Use the six private shuffled reels generated by trajectory_audition.py.
Keep the key hidden until ratings are collected. Evaluate naturalness,
target resemblance, intelligibility and artifact type/timestamp separately,
and treat the original target as a control. Do not request interim listening.
Retain the old renderer until a new candidate earns acceptance. Further work
should investigate the source-to-target dynamics of formants and excitation,
especially fricatives and upper-band periodicity, without changing delivery.
Validate more licensed voices before production integration. Trained weights,
input datasets, WAVs and private keys must never enter public Git.
