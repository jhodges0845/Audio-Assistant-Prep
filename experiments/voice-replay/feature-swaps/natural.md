# Naturalness regression after source-only conversion

The listener reported that robotic sound returned in the source-only profile audition. No specific line or direction was identified. The reduced envelope errors did not establish an audible improvement. Keep the profile as a regression control. Retain the accepted target-assisted timing reference as a separate listening goal.

## Texture test key

1. Previous profile conversion, formerly profile take 3
2. Same learned spectral envelope and energy with source pitch movement shifted to the profile center, source voiced boundaries and original WORLD aperiodicity
3. Praat overlap-add pitch shifting of recorded speech with a soft-limited spectral correction toward the same profile, reduced on unvoiced regions
4. Target-assisted tight timing reference, formerly timing take 3

Only 4 requires matching target speech. Each clip has the source sample count and is matched for RMS level in the reel. The alternatives change several variables together. A preference for either is evidence for a rendering direction, not a causal diagnosis. Listen first for buzzing, metallic vowels and clipped consonants, then judge target identity separately.

## Observations

Across the same 16 lines in each direction, the profile control reproduced all 32 previous envelope errors to the saved precision. All renders were finite and duration matched. The 10th to 90th percentile voiced pitch range averaged 4.04 versus 4.17 reference semitones deep to bright, and 6.41 versus 6.96 in reverse. These summary ranges do not describe local pitch movement or prove naturalness.

| Mean envelope error in dB | Profile | Source motion | Overlap-add |
|---|---:|---:|---:|
| Deep to bright | 4.61 | 4.70 | 5.75 |
| Bright to deep | 4.47 | 4.51 | 5.30 |

Both alternatives increased spectral distance. Overlap-add trades more target accuracy for preservation of the source waveform. The listener preferred take 3 but still heard room for improvement. See the [waveform refinement](refine.md). Do not promote a new default on these scores.

## Reproduce

Follow profile.md to build the profiles. In the same disposable workspace run the following.

```bash
python -m pip install praat-parselmouth==0.4.7
python "$study/natural_eval.py"
python "$study/check_natural.py"
diff -u "$study/natural.csv" natural.csv
```

The checker also runs from the committed directory. It reports mean envelope error in dB, median pitch averaged across utterances in Hz, pitch spread in semitones and voicing disagreement in percent using active source frames.
