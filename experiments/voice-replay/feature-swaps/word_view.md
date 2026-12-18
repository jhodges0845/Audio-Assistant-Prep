# Word-level comparison of b0460

## What the whole-line averages hide

In the balance version (latest take 1), the relative power of 3.2–5.2 kHz on the first “excited” is 8.9 dB above the bright target. On “deliberately” it is 5.5 dB below. The reverse conversion gives −6.1 and +5.6 dB. The second “excited” repeats the sign of the first in each direction. Changing the start and end cuts independently by up to 40 ms in 40 ms steps preserved those signs. The result for “grew” changed sign with the cut. Do not draw a word-specific conclusion there.

One uniform boost cannot correct both discrepancies on this line. This pattern is consistent with some of the source speaker's spectral balance carrying over. It cannot identify the cause of perceived muffling. The earlier robotic ML profile scores relatively well on these broad bands. Inspect word interiors and transitions separately before making further EQ changes. Repeat on other sentences before training on the pattern.

## Views and controls

The browser view contains twelve versions per direction. The latest five correspond to the articulation reel. The source and raw target are the original RMS and SLT readings. The native rebuild runs the target through WORLD on its own timing. The mapped benchmark uses the target with the tighter timing map. Compare the native rebuild to the target for synthesis effects, then the mapped benchmark to the native rebuild to include timing and interpolation. Neither is source-only. Earlier experiments include profile take 3, texture-test take 3, buzz take 2 and closer takes 2 and 3. Latest take 1 is presence take 2.

The reference for the six bands is the natural recording (take 5), unlike earlier benchmark-based scores. The reported gap is mean absolute difference between relative power levels, weighting six bands equally. It is not an identity or naturalness rating. Spectrograms use a 32 ms Hann window and 5 ms hop. Pitch is tracked every 10 ms. Equal-width word columns normalize display time. Within-word timing differences remain. Word playback includes up to 55 ms padding on each side, at original speed. The full clips have matched RMS within direction.

PocketSphinx 5.0.4 forced alignment of the normalized transcript on each original WAV provided the approximate 10 ms cuts frozen in word_view.py. Conversions follow the source. Native rebuild follows the target. Benchmark cuts use the inverse of the actual smoothed timing map. The sensitivity check is a boundary perturbation, not a confidence interval.

## Replay

Use the disposable study workspace after generating both directions of the b0460 profile, texture-test, buzz, closer and articulation reels. See the associated experiment notes. No training runs inside this visualization script. In the existing Python environment run the following.

```bash
python -m pip install matplotlib==3.10.8
python "$study/word_view.py"
python "$study/check_words.py"
python "$study/word_report.py"
```

Open Voice-comparison.html in a browser with JavaScript enabled or read Voice-comparison.pdf. Keep generated HTML and word_data.json outside Git since they embed audio. The template here has no audio. The CSV can be checked independently from this folder. The boundary sensitivity test runs when the JSON exists.
