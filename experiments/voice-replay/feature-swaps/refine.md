# Refining the recorded waveform

The listener preferred texture test take 3 but said it still needed work. The remaining issue was unspecified. No version has been accepted as a source-only match.

## Refined reel key

1. Previous texture take 3, unchanged overlap-add pitch shift and soft EQ
2. Same pitch shift with a more detailed spectral correction. Estimate shape separately from power, limit level changes and reduce correction at low levels.
3. Same method as 2 with a partial adjustment toward the predicted pitch contour. Smooth and cap the log-frequency correction, then apply 55% to the pitch tier before overlap-add.
4. Same target-assisted reference as before

The first three require only the source and the previously trained numeric profile. The fourth uses the target reading. The trained profiles are frozen. Compare 1 with 2 for naturalness and resonance, then 2 with 3 for pitch movement. Rate resemblance separately from buzz or metallic sound.

## Results on 16 reused lines per direction

| Direction | Take | Envelope error dB | Pitch spread in semitones |
|---|---|---:|---:|
| Deep to bright | 1 | 5.75 | 6.68 |
| Deep to bright | 2 | 5.56 | 6.68 |
| Deep to bright | 3 | 5.53 | 5.16 |
| Deep to bright | Reference | 0 | 4.17 |
| Bright to deep | 1 | 5.30 | 4.03 |
| Bright to deep | 2 | 4.97 | 4.04 |
| Bright to deep | 3 | 4.96 | 5.18 |
| Bright to deep | Reference | 0 | 6.96 |

The envelope and pitch spread measures follow natural.md. Mean spectral distance improved with take 2. Take 3 moved the 10th-to-90th percentile pitch spread closer to the reference in both directions with little additional change to envelope error. On b0460 bright to deep, take 2 had slightly lower envelope error than take 3. The listener tentatively preferred take 3 and reported slight buzzing on takes 1–3. See the [buzz comparison](buzz.md). The control and reference matched the earlier clips above 0.99999999 waveform correlation after reel normalization. All 32 baseline envelope scores matched the previous run to saved precision.

## Replay

Use the environment, numeric profiles and disposable workspace from natural.md.

```bash
python "$study/refine_eval.py"
python "$study/check_refine.py"
diff -u "$study/refine.csv" refine.csv
```

The checker also runs in this directory against the saved CSV files. No default renderer has changed.
