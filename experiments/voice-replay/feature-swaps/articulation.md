# Is the lost detail in consonants or voiced sounds?

The listener reported possible improvement in presence takes 2 and 3 but still heard muffling. Neither was accepted. Use presence take 2 as the simpler comparison, omitting the attack boost.

## Five-take listening order

1. Presence take 2 with learned frequency balance
2. Restore original source detail during unvoiced speech
3. As in 2, also retain more of the pitch-shifted waveform during voiced sounds
4. Previous target-assisted timing reference
5. Actual target at its original timing

Takes 1–3 require no matching target. Compare 1 and 2 for consonant edges, 2 and 3 for vowel clarity and source identity leaking through, and 4 with 5 for any softening already present in the listening reference. The final take differs in timing and synthesis. It does not isolate the effects of either alone.

## Method

The trained profile, pitch adjustment and direction-specific balance stay fixed. Estimate voiced regions from the source pitch track. During active unvoiced frames, crossfade the original complex spectrum into the converted speech, reaching full bypass at 900 Hz when the mask is fully open. For take 3, also mix in the pitch-shifted signal captured before resonance filtering in voiced frames. That mix rises from zero below 450 Hz to 78% at 2.1 kHz. Both inputs are scaled to the converted 90th percentile frame power. Voicing masks approximate sound classes. The method can carry over source vocal color, or expose buzz and sibilance. No new high shelf was applied.

All scores use the 16 previously evaluated sentences in each direction and the same timing reference as the presence test. Take 5 is an additional listening control only.

The initial level-only mix moved the broad frequency balance away from the target in both directions. See articulation_pilot.csv. The final mix additionally matches each restored signal to the corresponding converted voiced or unvoiced long-term spectrum, smoothed over frequency and capped at ±12 dB. This uses the conversion itself and never the test target. To reproduce the pilot, return z after the scalar level match in matched().

## Replay

Follow presence.md including preparation of balance0.txt and balance1.txt. In the same disposable workspace run the following.

```bash
python "$study/articulation_eval.py"
python "$study/check_articulation.py"
diff -u "$study/articulation.csv" articulation.csv
```

The checker also works directly from this directory with the committed CSVs.

## Results

| Direction | Version | Band MAE dB | Envelope error dB |
|---|---|---:|---:|
| Deep to bright | Control | 1.83 | 5.33 |
| Deep to bright | Unvoiced | 1.82 | 5.47 |
| Deep to bright | Unvoiced and upper voiced | 1.80 | 6.17 |
| Bright to deep | Control | 1.43 | 4.95 |
| Bright to deep | Unvoiced | 1.47 | 5.10 |
| Bright to deep | Unvoiced and upper voiced | 1.63 | 5.56 |

The long-term adjustment narrowed the broad balance gap relative to the pilot. Neither variant improved the frame-wise envelope score on any of the 32 conversions versus the control. Treat this as a listening diagnostic. Clarity and speaker identity need separate judgments. The first and fourth takes matched the corresponding prior normalized clips above 0.99999999 correlation on b0460. No default changed.
