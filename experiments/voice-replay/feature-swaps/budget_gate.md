# Direction-specific upper-band budget

**Research decision:** keep the deep-to-bright joint renderer exactly
unchanged. The bright-to-deep candidate met the preset objective guard on
a sixth unseen set: a validation-selected correction reduced voiced
upper-band error 19% at a small, measurable cost to envelope fidelity.
Do not change any production default. The result is for one licensed
speaker pair and acoustic proxies; it does not establish naturalness,
absence of audible glitches, or speaker identity.

## Separation of training, selection and test

The frozen models were fitted using only the historical training data
described in [the previous study](highband_gate.md). For the new backward
pass, choose between 0%, 25%, 50%, 75% and 100% of that already-fitted
candidate's waveform difference from the joint carrier. Blend corresponding
waveform samples without changing pitch or timing. The earlier forward
regression motivated a fixed bit-exact bypass for that direction; no forward
parameter is fitted or selected this time.

1. Sample 24 new validation texts (seed 20261227), excluding all historical
   training/development material, all five previous test sets, and normalized
   duplicate text. Estimate sentence-weighted metrics for each reverse option.
2. Compared to unchanged joint, require at least 0.15 dB reduction in voiced
   upper-band gap, no increase in mean frication error or periodicity gap, and
   envelope error increase at most 0.05 dB. Choose the eligible budget with
   the largest voiced-energy improvement; prefer smaller budget on ties.
   Default to zero if none qualifies. On validation 50% qualified, whereas
   the better high-band results at 75%/100% violated the resonance guard.
3. Write `budget_lock.json` before scoring. For the sixth holdout, sample
   another 24 texts (seed 20261228), excluding validation in addition to
   all previous exclusions. The test command refuses an inconsistent lock.
   Compare six variants on exactly the same texts in both directions.
   Target timing alignment and acoustic metrics are used for evaluation only;
   inference sees source audio and numeric models.
4. Each sentence is weighted equally. A missing frication mask would be
   explicitly counted, not replaced with zero; all 24 texts per direction
   had eligible frames here. There are 120 validation and 288 test rows.

## Held-out results

| Reverse (bright to deep), lower is closer | Pitch only | Legacy ML | Kernel | Prior joint | Full correction | Selected |
|---|---:|---:|---:|---:|---:|---:|
| Envelope (dB) | 6.638 | 4.273 | 4.741 | 4.495 | 4.613 | 4.536 |
| Voiced upper-energy gap (dB) | 6.010 | 3.301 | 5.250 | 4.926 | 3.410 | 3.995 |
| Periodicity mismatch | .1674 | .1431 | .1844 | .1742 | .1706 | .1721 |
| Frication-proxy error (dB) | 4.003 | 3.350 | 3.541 | 3.477 | 3.387 | 3.419 |

Relative to the prior joint carrier, voiced high-band energy error improved
on 18/24 reverse texts, periodicity mismatch on 22/24, and frication error
on 15/24. Envelope error rose 0.0412 dB on average and worsened on 19/24
texts. The preset 0.05 dB guard was met on the sample mean, **not** on a
confidence upper bound: a paired sentence bootstrap (20,000 draws, seed 923,
sorted sentence IDs) gives a descriptive 95% interval of +0.023 to +0.060 dB
for envelope cost and −1.376 to −0.443 dB for voiced upper-energy gap change.
These intervals do not measure generalization across speakers.

All five measured forward metrics matched prior joint on all 24 texts;
the bypass returns the original array. The earlier legacy ML control still
beats the selected reverse candidate on the key acoustic measures. Resist
optimizing the same gain grid further on this data. A more informative next
study is context- and frequency-selective **excitation/resonance separation**
(e.g., gate periodic versus aperiodic upper-band components independently),
with another fresh split and explicit pulse/artifact checks. Keep private
until the dependency base has cleared review. Defer listening to the
consolidated acceptance pass.

## Reproduction

Follow the [previous study](highband_gate.md#reproduce) for the hash-verified
licensed inputs, six baseline files, and the three numeric profiles per
direction. Only use locally generated numeric models. Starting in a new
private directory with those files and dtw.so:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
# study is an absolute path to feature-swaps.
python "$study/budget_study.py" validate
diff -u "$study/budget_validation.csv" budget_validation.csv
diff -u "$study/budget_lock.json" budget_lock.json
python "$study/budget_study.py" test
diff -u "$study/budget_test.csv" budget_test.csv
python "$study/check_budget_study.py"
python "$study/verify_budget_cli.py"
python "$study/budget_gate.py" input.wav trajectory1.npz excitation1.npz highband1.npz budget_lock.json output.wav
```

The checker imports the lightweight inference libraries. The standalone
WAV CLI accepts only source PCM16 mono 16 kHz, matching directional
profiles and the saved lock; it peak-normalizes only the exported file and
refuses overwrite. The corpus, fitted profiles and actual renders stay
outside Git. The public-safe evidence contains only code, text IDs,
settings and numeric metrics.
