# Correcting the filtered waveform toward the learned target

The listener preferred buzz take 2 and wanted a closer target match. Buzz removal was not confirmed. Keep that high-pass setting and compare spectral corrections without changing the pitch track or retraining.

## Listening order

1. Buzz take 2, the filtered control
2. One correction pass
3. Two correction passes with a higher gain limit
4. Tight timing reference from the target reading

Takes 1–3 use the source recording and frozen profile. The guide is the model's own WORLD conversion of the source. Only its smoothed spectral envelope and relative levels guide EQ. The output keeps the complex phase of the filtered overlap-add recording. Each pass measures the remaining difference, updates cumulative gain and reapplies that gain to the original filtered spectrum. Soft limits are 9 and 15 dB. Quiet, unvoiced and low-frequency regions receive less correction. Only take 4 uses the matching target recording.

## Results

Mean absolute spectral-envelope error against the target-assisted reference in dB across 16 reused lines per direction.

| Direction | Filter | First pass | Second pass |
|---|---:|---:|---:|
| Deep to bright | 5.64 | 5.04 | 4.83 |
| Bright to deep | 4.94 | 4.70 | 4.62 |

Each variant improved on the filtered control for all 32 direction and line pairs. All 32 control errors matched the previous run at saved precision. The b0460 controls and reference matched the previous normalized recordings above 0.99999999 correlation. The corrections explicitly optimize a similar spectral measure, so listener judgment on voice identity and buzz is essential. There is no independent validation on new speakers. Deep-to-bright bass below 65 Hz remains low relative to the reference. No default changed.

## Replay

Use the existing natural.md environment and trained profiles from the disposable workspace.

```bash
python "$study/feedback_eval.py"
python "$study/check_feedback.py"
diff -u "$study/feedback.csv" feedback.csv
```

The checker also runs in this directory with the committed CSVs. It reports spectral error, relative power below 65 Hz, periodicity at 400–1500 and 1500–3500 Hz, and wins relative to the filtered control. See buzz.md for definitions.

The listener heard little difference between takes 2 and 3 and reported muffling in both directions. See the [speech clarity comparison](presence.md).
