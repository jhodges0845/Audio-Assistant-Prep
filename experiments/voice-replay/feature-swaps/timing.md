# Word timing after the clarity test

The listener accepted the clarity changes and described the voice as spot on apart from slight stuttering or stalls in some words. No specific word, direction or preference between clarity takes 2 and 3 was identified. Use clarity take 2 as the baseline to isolate timing without extra EQ.

## Four-take b0460 timing audition

1. Continuous mapping from clarity take 2
2. Moderate speed bounds, 0.55 to 1.8 times the average mapping rate
3. Tighter bounds, 0.75 to 1.4 times average
4. WORLD target reconstruction at native timing

Every take requires the matching target recording. The first three preserve source duration. These results are specific to the parallel-speech diagnostic. Source-only inference has no such target alignment. The controls correlated above 0.99999999 with the previous normalized recordings in both directions.

## Test

Limit the raw monotone frame path in forward and reverse passes, average the results and reuse the same continuous interpolation and synthesis. Each pass reserves enough progress to reach the endpoint. Assert feasible steps, fixed endpoints, finite samples and duration. No EQ or model changes.

Count active adjacent 10 ms intervals where the smoothed path advances below 40% or above 200% of the sentence-average rate. These are engineering thresholds. Counts measure cumulative time at extreme rates, not the number or duration of audible stalls. Limits directly constrain this metric. Envelope error compares against the original fixed alignment and penalizes timing shifts.

| Direction | Version | Slow ms | Fast ms | Mean max shift ms | Envelope error dB |
|---|---|---:|---:|---:|---:|
| Deep to bright | Baseline | 276.25 | 21.25 | 0 | 1.65 |
| Deep to bright | Moderate | 0 | 0 | 25.06 | 2.04 |
| Deep to bright | Tight | 0 | 0 | 48.83 | 2.94 |
| Bright to deep | Baseline | 58.75 | 103.75 | 0 | 1.57 |
| Bright to deep | Moderate | 0 | 0 | 38.48 | 1.98 |
| Bright to deep | Tight | 0 | 0 | 58.38 | 2.74 |

Means across eight development sentences per direction. On b0460 alone, slow/fast totals were 500/20 ms deep to bright and 50/210 ms in reverse. Both limits removed measured extremes. Moderate bounds displaced the alignment less overall. No production settings changed.

## Listening result

The listener accepted takes 2 and 3 on b0460 and heard slightly less delay on “grew” in take 3. The direction was unspecified. This is a word-level listening judgment. The aggregate timing metrics do not measure the onset of that word.

Use take 3 as the listening reference for “grew” and retain take 2 as an accepted comparison. Check the transition from “opponents” into “grew excited” when evaluating source-only predictions. Test fresh sentences before choosing any general timing rule. Neither accepted take demonstrates source-only conversion.

## Replay

Follow the README environment setup with the verified parquets and dtw.so. Training is unnecessary for this target-assisted test. From the disposable workspace run the following.

```bash
python "$study/timing.py"
python "$study/check_timing.py"
diff -u "$study/timing.csv" timing.csv
```

The checker also runs on the committed CSV alone with Python's standard library.
