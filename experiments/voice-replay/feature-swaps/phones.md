# Predicting corrections by speech sound

## Listening order

1. Previous frequency balance control from the articulation reel
2. Corrections blended across 39 predicted speech sounds
3. Take 2 with an additional correction for the surrounding sounds and current spectrum
4. Tight timing benchmark using the actual target reading

Listen to b0017 first, then b0460. Compare “smoothly” and “expected” with “everything” on the new line. Only take 4 uses the matching target recording. The profile, pitch conversion and high-pass filter are unchanged. Listening feedback is pending. No production setting was changed.

## Fit

Use every fourth item in the 480-pair training list. PocketSphinx 5.0.4 aligns the known text separately to each reading. Exclude failed alignments and sequences with less than 80% agreement. Use matching phone blocks, map relative time within each phone and exclude frames below −34 dB relative to each line's 90th percentile. Of 120 attempted pairs, 25 failed alignment and 95 were usable. The first and every eighth usable pair thereafter (12) validate the new classifier. The remaining 83 fit both correction models. All are drawn from the previous profile's training data. The validation split pertains only to the added classifier.

Each direction learns a 39-class MLP from 18 spectral bands and level at the current frame and ±20 and ±60 ms. Both reached their 20 epoch limit before convergence. Validation accuracy against forced frame labels was 60.1% deep to bright and 54.6% bright to deep. Ground truth here is approximate. Weighted probabilities blend the learned per-phone tables, with 40 frames of shrinkage toward the pooled correction. Context adds 75% of a ridge prediction of remaining error. Smooth and bound EQ gains and match frame energy. Inference requires neither text nor target recording. The separately scored global variant uses the same training examples with one pooled correction.

## Evaluation

Twelve unique additional sentences were selected with seed 483, excluding previous training and development IDs and texts. They are now development material. Both directions use the same two speakers, so generalization to other voices is unknown. Use all 16 previous development sentences separately. Scores use the existing source-active mask and a fixed rounded alignment against natural target speech. The timing benchmark is a separate reference.

| New sentences | Previous | Pooled EQ | Phone | Context |
|---|---:|---:|---:|---:|
| Deep to bright, envelope dB | 4.607 | 4.548 | 4.539 | 4.497 |
| Bright to deep, envelope dB | 4.539 | 4.377 | 4.303 | 4.292 |
| Deep to bright, word band dB | 4.170 | 4.372 | 3.836 | 3.772 |
| Bright to deep, word band dB | 4.139 | 4.509 | 3.867 | 3.545 |

All 24 context conversions reduced mean envelope error relative to the control. Pooled EQ accounted for much of this, yet worsened average word band error. Context beat the phone-only correction on 19 of 24 full-line comparisons. These scores do not establish audible improvement.

The independent word check uses the original 3.2–5.2 kHz relative energy measure and separately estimated original word cuts of at least 150 ms in both recordings. No word labels enter conversion. Among 93 eligible word instances per direction across all 12 lines, 50 moved closer deep to bright and 58 in reverse. The control had words above +3 dB and below −3 dB within the same line on 7/12 and 10/12 lines respectively. This supports testing local corrections. The first “excited” in b0460 improved in both directions. “Deliberately” regressed in deep to bright. The unweighted frame diagnostic upper_mae_db in phone_scores.csv uses centered 3.2–4.45 kHz subbands and is distinct from the whole-word check. Above and below are active-frame fractions beyond ±3 dB.

## Replay

Use the previous disposable environment and the two frozen profiles plus balance settings from presence.md. The checks require Python assertions. Do not commit audio, arrays, model files or cache folders.

```bash
python -m pip install pocketsphinx==5.0.4 matplotlib==3.10.8
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python "$study/phone_data.py"
python "$study/phone_model.py"
python "$study/phone_eval.py"
python "$study/phone_words.py"
python "$study/check_phones.py"
python "$study/phone_report.py"
```

The standard-library checker also runs in the repository on the committed CSVs. The two phones tables contain per-sound corrections before smoothing in dB for bands labeled by lower edge. The report uses the 12 new lines. For source-only use, put phone_cli.py and its imported modules beside profile0.npz, profile1.npz, phones0.npz, phones1.npz, balance0.txt and balance1.txt. Run python phone_cli.py deep-to-bright input.wav output.wav or use bright-to-deep. Input is 16 kHz mono PCM16 speech. All four exported context clips matched their standalone runs above 0.99999999 waveform correlation after level normalization.
