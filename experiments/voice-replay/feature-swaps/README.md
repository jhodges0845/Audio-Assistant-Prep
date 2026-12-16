# Where does the conversion lose the target voice?

## Listening log, 2026-12-15

The listener rated take 3 good in both directions on b0460. In these four-take ML reels the order was source, learned conversion, WORLD reconstruction of the target, original target. This feedback applies to the two reconstructions only. Both replayed four-take WAV files matched their reviewed SHA-256 hashes. The earlier matched-resonance audition used a different key. The listener found swaps takes 2–4 close but heard cracking and slight muffling. See the [clarity experiment](clarity.md) for the follow-up.

## Results

Mean absolute spectral-envelope error in dB against the reconstructed target, averaged equally across eight development sentences per direction. Lower is closer. Each independent row replaces only the named component in the learned conversion.

| Replacement | Deep to bright | Bright to deep |
|---|---:|---:|
| None, learned baseline | 4.70 | 4.58 |
| Pitch where both voiced | 4.63 | 4.55 |
| Pitch and voicing | 4.52 | 4.52 |
| Aperiodicity | 4.65 | 4.63 |
| Frame energy | 4.61 | 4.59 |
| Envelope on target-voiced frames | 2.89 | 2.49 |
| Envelope on target-unvoiced frames | 4.42 | 4.10 |
| Envelope on all frames | 2.62 | 2.08 |
| Envelope + energy | 2.30 | 1.92 |
| Envelope + energy + pitch and voicing | 1.88 | 1.61 |
| All aligned target parameters | 1.62 | 1.56 |

Replacing the spectral shape while retaining frame power improved 16/16 comparisons, by 44% and 55% on direction means. The voiced-only swap accounted for most of the aggregate change. Voiced frames are more numerous. Pitch replacement reduced pitch error from 147 to 19 cents and 221 to 22 cents on jointly voiced frames. It had little effect on envelope error. Replacing energy reduced level error from 5.08 to 0.94 dB and 4.00 to 1.08 dB. The noise swap reduced voicing disagreement in both directions despite mixed spectral results.

**Next experiment.** Compare the existing 81-band regression with a model predicting more detailed voiced spectral peaks and their changes across frames. Hold synthesis, alignment and pitch fixed. Evaluate on fresh sentences and compare blind listening results with the two controls. Track voicing separately, especially at transitions.

The envelope metric directly favors envelope replacement. These percentages measure acoustic distance, not perceived similarity. Voicing is a proxy for sound class. This study does not independently isolate consonants, individual formants, harmonic phases or transition timing. WORLD models harmonic structure indirectly through pitch, envelope and aperiodicity. The fully replaced result still follows source timing and has alignment and resynthesis error. Replacement effects interact and cannot simply be added.

## New listening key

For each locally generated b0460 swaps WAV, listen in this order.

1. Learned conversion from the source alone
2. Target spectral shape with learned frame power, pitch and noise
3. Target spectral shape and energy with learned pitch and noise
4. All target parameters mapped to source timing
5. Target reconstruction at its own timing, previously take 3

Takes 2 through 4 require the same sentence from the target. They diagnose the gap and cannot demonstrate inference on new speech. Compare 1 with 2 for voice color, 2 with 3 for dynamics, 3 with 4 for pitch, voicing and noise together, and 4 with 5 for timing and alignment. Clips are RMS matched with 700 ms gaps.

## Method and replay

The two 192/160/128-unit regression networks trained on 480 paired RMS/SLT sentences for 20 epochs each. Loss was still decreasing at the cap. Training excludes the eight Round 17 IDs and their texts. The source provides the voiced mask and timing. Predictions use up to 80 ms of surrounding context. Pitch centering was selected after earlier development checks. This study reused those fitted models. The training command rebuilds them.

One monotone Round 17 alignment per sentence and direction maps source frames to rounded mean target indices. No variant is realigned. Scores use active source frames above 3.5% of peak frame level. The 52-band centered envelope, estimated pitch, voicing and relative level are measured again after synthesis. Voiced and unvoiced score columns use reconstructed target voicing. Pitch uses jointly voiced frames and level is relative to each clip's 90th percentile. These scores have a different reference from earlier raw-target studies.

Run python check.py here to validate the checked-in CSV with the standard library. It prints the six metrics in CSV order followed by the count of sentences beating the learned envelope baseline. For full replay, use Linux with Python 3.12, gcc and g++. Start here with a fresh virtual environment and put the two verified [Round 17 inputs](../README.md) in a disposable directory outside Git.

```bash
set -eu
study=$PWD
python -m pip install setuptools==80.10.2 numpy==2.3.5 scipy==1.17.0 scikit-learn==1.8.0 pyarrow==26.0.1 joblib==1.5.3 pyworld==0.3.5
cd "${VOICE_WORK:?Set VOICE_WORK to the disposable input directory}"
sha256sum -c "$study/../r17/inputs.sha256"
cc -O3 -shared -fPIC "$study/../r17/dtw.c" -o dtw.so
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python "$study/study.py" train
python "$study/study.py" test
python "$study/check.py"
diff -u "$study/swaps.csv" swaps.csv
```

Use only locally trained joblib files. Run without Python optimization so assertions are enabled. Numeric library or compiler differences may change output hashes. Investigate mismatches before interpreting listening comparisons. Keep all audio, fitted models, compiled libraries and datasets out of Git.
