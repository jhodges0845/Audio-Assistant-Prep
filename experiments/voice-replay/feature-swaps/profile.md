# Source-only voice profiles

The conversion script takes one 16 kHz mono PCM16 speech WAV and a numeric, direction-specific profile. It uses no matching target sentence, transcript, retrieval index or target timing map. It supports these two trained speakers. It has no enrollment step for arbitrary new speakers.

## Listening key

Both b0460 (including “grew”) and a0001 use the following order in each direction.

1. Original source
2. Prior source-only regressor
3. New source-only profile
4. Target-assisted reference using tight timing bounds, previously timing take 3

Judge whether 3 sounds more like 4 than 2 does. Check consonants, buzz, word stalls and voice identity separately. Take 4 uses the answer. Only b0460 has prior listener feedback on the timing reference.

## Inference

With Python 3.12 and the study dependencies, run the command below from the directory containing the exported profiles and inference script. Profile 0 maps RMS to SLT (deep to bright). Profile 1 maps SLT to RMS. Choose a new output filename. Use voiced speech from the corresponding source speaker.

```bash
python profile_infer.py source.wav profile0.npz converted.wav
```

The CLI normalizes peak amplitude, rejects unvoiced-only inputs and refuses to overwrite existing files. It uses NumPy, SciPy and WORLD with a feed-forward acoustic parameter predictor. It preserves the source sample count. It does not synthesize speech from text.

## Model and replay

A second 224/192/160-unit regressor trains on the same 480 pairs as the prior model. It predicts the original acoustic features plus deviations from a Gaussian-smoothed spectral envelope. It ran for 18 epochs per direction and reached the cap before convergence. The candidate combines both predictors, uses a separate spectral detail estimate and allows learned voicing confidence to revise the source mask. Pitch, noise and energy handling also changed. Results do not isolate individual changes.

Follow README.md through the training command. Only load joblib files generated locally. From the disposable workspace, with the same thread limits, run the following.

```bash
python "$study/profile_fit.py" prepare
python "$study/profile_fit.py" 0
python "$study/profile_fit.py" 1
python "$study/profile_eval.py"
python "$study/check_profile.py"
diff -u "$study/profile.csv" profile.csv
```

The prepare command recreates the training arrays used by the original study. The recorded run reused those cached arrays. Both numeric profiles contain model weights and normalization statistics. Keep them and all audio outside Git. The checker works with the committed CSV and Python standard library alone.

## Evaluation

The runner compares eight prior development lines and eight additional distinct texts in each direction. The latter are the first eight sorted eligible IDs with more than 35 characters and no case-insensitive text overlap with training or development. This is a small, nonrandom sample of the same two speakers. Treat these lines as development data for future tuning.

Conversion runs before reference analysis. For b0460 and a0001 in both directions a separate Python process ran in a temporary folder containing only the inference script, numeric profile and source WAV, with installed dependencies available. All four outputs matched the normalized in-process PCM samples exactly. These checks do not depend on retrieving the paired target.

The main reference uses the timing take 3 method. A second check uses the natural target with rounded source alignment. Use equal sentence weights, the original active-source mask, reference voicing for voiced spectral error, jointly voiced frames for pitch error in cents and relative dB for level. The checker prints envelope error, voiced envelope error, pitch error, voicing disagreement percentage and level error.

| Fresh comparison against timing reference | Prior envelope dB | New envelope dB | Prior pitch cents | New pitch cents |
|---|---:|---:|---:|---:|
| Deep to bright | 4.810 | 4.465 | 189 | 162 |
| Bright to deep | 4.564 | 4.297 | 184 | 155 |

The new model reduced mean absolute envelope error in 32 of 32 conversions against each reference. This includes 16 fresh conversions. Against natural target recordings the fresh direction means fell from 4.716 to 4.469 dB and 4.514 to 4.265 dB respectively. The metrics measure acoustic distance only. A gap remains to the matched reference, and the listener reported a return of robotic sound. See the [naturalness follow-up](natural.md).
