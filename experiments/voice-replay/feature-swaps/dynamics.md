# Separating resonance, excitation and level

The listener still heard a quality gap after the phone-aware experiment. No per-take preference was supplied. This study analyzes the existing context conversion and creates listening controls. No model was retrained.

## Listening order

Use b0017 or b0460. All clips have the same duration and matched overall RMS. Takes 1–4 share the converted frame energy at the synthesis input. Perceived loudness can still vary.

1. Context conversion analyzed and resynthesized through WORLD to control for the extra synthesis step
2. Replace only the time-varying spectral envelope shape with the aligned target shape
3. Replace only pitch, voicing and WORLD aperiodicity with the aligned target parameters
4. Replace both groups, retaining converted frame energy
5. Previous target-assisted timing reference, including target frame energy

Compare 2 and 3 to 4 to find which group closes more of the audible gap. Compare 4 with 5 for dynamics. Only 1 requires no matching target. The extra synthesis step can change the source-only result. This is a diagnostic of WORLD parameters, not a measurement of vocal-fold physiology. Averaged acoustic scores cannot settle the listening question.

## Residual analysis

Use the original context waveform before the extra WORLD pass, all 28 existing lines in both directions, and the established active source mask. These are reused comparisons, not fresh validation. For each centered spectral band the mean squared residual equals the sum of three terms.

- Squared difference of temporal means
- Squared difference of temporal standard deviations
- Twice the product of standard deviations times one minus temporal correlation

Average each term over the 52 bands, divide by the summed terms per line, then average the percentages across lines. This differs from prior mean absolute error scores. The checker verifies the decomposition. The third term captures changes that do not line up, including differences in words' timing, articulation, estimation error and alignment. It does not establish a single cause or quantify perceptual quality.

| Against aligned natural target | Mean | Spread | Temporal pattern | Conversion / target spread |
|---|---:|---:|---:|---:|
| Deep to bright | 15.2% | 5.2% | 79.6% | 0.898 |
| Bright to deep | 9.8% | 6.7% | 83.6% | 0.868 |

The temporal term remained 76.1% and 77.5% on jointly voiced frames with raw path gradients within 0.51 of unity. Using the tight timing reference instead of the aligned natural target gave 82.3% and 85.4% over all active frames. Results suggest limited value in simply expanding the range of variation or changing static EQ. The classifier is frame-based with short local context. Test learning the evolution of resonance across neighboring sounds on additional sentences before drawing larger conclusions.

Log-pitch correlations on jointly voiced active frames averaged 0.82 and 0.88 against the source and 0.61 and 0.70 against the tight timing parameters. Voicing disagreement with that reference averaged 19.4% and 14.6%. Retaining source delivery can legitimately preserve its pitch contour. These figures do not imply that copying target delivery would improve naturalness. Excitation CSV periodicity columns use the 1.5–3.5 kHz measure from buzz.md.

## Reproduction

Use the same disposable workspace and profile files as phones.md, with the two verified parquets and dtw.so.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python "$study/dynamics.py"
python "$study/check_dynamics.py"
python "$study/dynamics_report.py"
```

The checker can also run in this directory with the committed CSVs. The plotted b0017 pitch uses estimated rendered waveforms centered by each clip's own median. The table uses parameter tracks for the target. The reference take matched the previous benchmark above 0.9999999 waveform correlation in all four reels.
