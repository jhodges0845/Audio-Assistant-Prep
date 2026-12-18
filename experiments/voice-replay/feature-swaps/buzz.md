# Buzz after waveform refinement

The listener tentatively preferred refined take 3, still found it short of the goal and heard slight buzzing in all three source-only takes. The direction and location of the buzz were unspecified. The overlap-add pitch shifter is shared. This test examines the pitch-shifted signal before and after the EQ in refined take 3. It does not isolate every possible source of buzzing.

## Listening order

1. Previous refined take 3
2. Same audio through a zero-phase high-pass filter, 85 Hz deep to bright or 44 Hz bright to deep
3. Take 2 with a direction-specific change during voiced speech
4. Target-assisted timing reference

Deep to bright, take 3 attenuates energy between expected harmonics by up to 6 dB, tapering off by 1.5 kHz. Bright to deep, take 3 replaces a fraction of upper-band energy with spectrally shaped noise. The power fraction rises from zero at 550 Hz to 13% at 1.5 kHz and 25% at 3.5 kHz. Check whether this adds hiss. The direction is selected from the known profile. Only take 4 requires the target reading. No profiles were retrained.

## Measurement

The original 16 lines per direction are reused. The checker reports envelope error, relative power below 65 Hz and periodicity in the 400–1500 Hz and 1500–3500 Hz bands. Each signal is analyzed on its own voiced frames above 8% of peak frame standard deviation. Relative band power is in dB against total power across 60 ms Hann windows. Periodicity is the median normalized cosine-weighted power at one estimated pitch period. CSV frequency suffixes denote the lower edges of bands split at 0, 65, 400, 1500, 3500 and 7500 Hz. These are acoustic clues only. Changes in voicing and pitch tracking affect the scores. Neither a lower score nor a lower bass level proves the buzz is gone.

## Results

Deep to bright, mean relative power below 65 Hz rose from −27.50 dB in the source to −19.64 after pitch shifting and −18.50 after EQ. The reference averaged −30.85. Filtering reduced it to −51.84, well below the reference. Take 3 increased periodicity at 400–1500 Hz from 0.84 to 0.86 versus 0.91 in the reference. Envelope error rose from 5.53 to 5.63 dB.

Bright to deep, mean periodicity at 1500–3500 Hz was 0.18 after pitch shifting, 0.20 after EQ and 0.14 in the reference. Take 3 moved it to 0.17. Envelope error moved from 4.96 to 4.93 dB. No common cause is established. The listener preferred the filtered take 2 and requested greater resemblance. See the [spectral correction study](feedback.md).

All 32 baseline envelope errors matched the previous run at saved precision. Both b0460 controls matched their corresponding earlier clips above 0.99999999 normalized correlation.

## Replay

Use the environment and profiles from natural.md in the disposable workspace.

```bash
python "$study/buzz_eval.py"
python "$study/check_buzz.py"
diff -u "$study/buzz.csv" buzz.csv
```

The checker can also run in this directory against the committed results.
