# Voice conversion experiments through Round 13

See the [replay guide](../experiments/voice-replay/README.md) for Rounds 17 and 18.

The goal is a distinct character voice that preserves timing, emotion and intelligibility. Early experiments changed pitch and resonance, but listeners could still recognize the source speaker. The measurements below describe exploratory experiments outside the supported CLI.

## Input and references

- Main input: LibriSpeech sample 5703-47212-0000, Garth Comira reading Ashiel Mystery, A Detective Story, chapter 2; [original OGG](https://librosa.org/data/audio/5703-47212-0000.hq.ogg), [corpus and CC BY 4.0](https://openslr.org/12). CI converts to mono PCM 24 kHz (up to 15 s); experimental input duration 14.84 s.
- [CMU ARCTIC reference recordings](https://r9y9.github.io/demos/projects/icassp2021/), English analysis/synthesis section, Recording column (not generated columns). Source repo [r9y9/demos](https://github.com/r9y9/demos/tree/master/audio/icassp2021-pwg-vuvd/bonus). Paths: audio/icassp2021-pwg-vuvd/bonus/{speaker}/AnaSyn/[Test01]-{speaker}_arctic_b0490_ref-Recording.wav; Test02/b0491 and Test03/b0492 likewise. Speaker labels RMS, BDL, JMK, KSP (male), SLT, CLB (female). This is four male and two female speakers, not six character-validated archetypes. SLT selected first as lower-pitched female reference. No speaker permission to impersonate assumed. Use as general acoustic research only; review original corpus terms and notices before redistributing or creating commercial profiles.
- Hillenbrand et al. (1995), Acoustic characteristics of American English vowels, JASA 97, 3099–3111, DOI 10.1121/1.411872. Population averages across 45 men and 48 women inform hypotheses; not universal sex markers, speaker labels, or exact transformation targets.

## Experimental timeline and listening feedback

| Round / approach | Observation and outcome |
|---|---|
| Early DSP, Praat, WORLD | Deep voice useful; bright voice elf-like; other voices insufficiently distinct. Buzz/vibrato, sibilant/lisp-like artifacts, occasional abrupt reversion to deep pitch. Noise reduction did not resolve artifacts; clean reference had similar problems. |
| Hybrid before Round 9 | Original full-band unvoiced restoration risked leaking voiced original when voicing detection failed. |
| 9 stabilized WORLD | Local octave-outlier correction, smoothed log F0, bounded StoneMask, high-pass-only consonant restoration with voiced guards. Listening result: overall better, not there yet. |
| 10 PSOLA | Praat waveform-preserving pitch manipulation and spectral-envelope changes, RMS matching. Natural/soft female, narrator and deep profiles. Listening result: still clearly the source voice at a different pitch, with limited change in perceived identity. |
| Reference statistical prototype | WORLD + DTW + GMM/local ridge spectral mapping + log-F0 distribution mapping; synthetic tests and WORLD synthesis passed per prototype notes. Real paired training not performed because source acquisition was blocked at that time. No real trained model or listening result. |
| Voice study | Pitch, waveforms, spectra, harmonic spectra, formants, spectrograms and published vowel averages compared. PSOLA raised F0 but barely moved aggregate resonances. WORLD shifted more but retained audible identity. |
| 11 controlled | Common 170 Hz target PSOLA, A: independent vowel-dependent LPC pole relocation, B: bounded complex harmonic ratio from estimated SLT residual template, C: both. Listening result: some improvement, still same voice; two audible drops at “stack” and final word. |
| 12 pitch repair | Praat source floor 60 → 45 Hz, local octave correction, voiced target range 120–300 Hz; re-rendered combined experiment. Four sustained low estimates previously reported; one remained around 2.7 s, final sustained drop no longer detected. Word/time mapping unverified. |
| 13 identity controls | Starting from Round 12, A: broaden pole bandwidths, B: local harmonic magnitude changes using two F1 groups, C: high-ZCR unvoiced spectral tilt, D: combined, E: D with a localized pitch repair. Listening result: audible changes with recognizable source identity. No preference for individual A/B/C established. |

Listening observations were informal and unblinded.

## Actual measurements

### Baseline and Round 10 voice study
Values are estimated voiced medians, not vowel-matched. All durations 14.84 s.

| Clip | F0 Hz | F1 Hz | F2 Hz | F3 Hz |
|---|---:|---:|---:|---:|
| Original |77.4|412.6|1497.3|2257.9|
| WORLD female |214.9|439.4|1760.5|2600.4|
| PSOLA female |183.5|419.1|1514.7|2204.4|
| Deep character |61.7|428.6|1462.6|2228.9|

### Natural reference b0490
40 ms autocorrelation, 10 ms hop, 8 kHz pair-averaged from original 16 kHz. Periodicity = median normalized peak autocorrelation, NOT HNR or probability. Pitch bounds and octave errors may bias the estimates. One utterance each.

| Speaker | Duration s | F0 p10/median/p90 Hz | Periodicity |
|---|---:|---|---:|
| RMS |3.60|68/99/129|0.879|
| BDL |2.71|103/129/151|0.854|
| JMK |2.88|94/111/129|0.942|
| KSP |3.27|118/140/160|0.927|
| SLT |3.31|154/170/190|0.968|
| CLB |3.56|167/200/229|0.980|

Voiced spectra normalized per frame into 250 Hz bins. BDL had more relative energy than both females in several upper bands: at 3375 Hz center BDL -20.4 dB, RMS -31.7, SLT -30.5, CLB -34.8. Brightness is not a reliable gender/identity control on its own.

Approximate spectral DTW on this sentence found different estimated formant movements at different windows. Three RMS windows (0.86, 1.66, 2.66 s), matched SLT windows (0.78, 1.52, 2.51 s), estimated F1/F2/F3 Hz:
- RMS 575/1525/2350 → SLT 725/1875/2925.
- RMS 475/1725/2375 → SLT 725/2325/2750.
- RMS 275/1200/2175 → SLT 225/1325/2750.
Alignment not phoneme-verified; do not treat these as vowel labels or exact correspondence.

### Round 11 outputs
All 14.84 s; RMS -17.95 dBFS; F0/F1–F3 estimated by Praat. Template RMSE from LPC residual cycles normalized in phase/polarity/length and RMS; residuals are not measured glottal flow. Different resampling in connector and local processing biases comparisons.

| Clip | F0 | F1 | F2 | F3 | Pulse RMSE vs SLT |
|---|---:|---:|---:|---:|---:|
| Original |77.4|411.7|1497.1|2257.9|—|
| Pitch only |168.7|379.1|1485.6|2218.2|0.42569|
| A formants |168.6|364.4|1743.5|2554.5|0.35652|
| B pulse |168.8|326.4|1477.9|2281.7|0.31018|
| C combined |169.0|296.5|1787.4|2574.9|0.33475|

B reduced template error ~27%, but listener still recognized source. A/C raised F2/F3 and decreased F1 unexpectedly. This could be filter behavior, Praat estimator bias at higher pitch, changes in accepted voiced frames, or a combination. Investigate rather than increasing scale blindly.

### Round 13 reference measurements
Three matched utterances per RMS/SLT (b0490–b0492), estimated LPC envelope peaks and -3 dB widths at 8 kHz. Lower/higher-F1 groups use separate speaker thresholds RMS 450 Hz, SLT 550 Hz, NOT verified matched phonemes. Voiced accepted frames RMS 475, SLT 481.

| Speaker/group | n | F1/F2/F3 centers Hz | Widths Hz |
|---|---:|---|---|
| RMS lower |345|320/1440/2380|140/160/180|
| RMS higher |130|520/1420/2340|140/100/180|
| SLT lower |288|320/1880/2800|180/280/300|
| SLT higher |193|720/1780/2860|220/220/320|

Unvoiced high-ZCR/low-periodicity sample: RMS n135, median ZCR .734, difference-energy/energy 5.363 dB; SLT n34, .451, 1.935 dB. These are crude texture proxies, not individual consonant measurements. Different phone composition/threshold selection may confound differences.

### Round 13 outputs and known bug

| Clip | Median F0 Hz | Sustained low regions | Difference from baseline RMS dBFS |
|---|---:|---:|---:|
| 00 repaired baseline |170.57|1|-115.09|
| A bandwidth |170.56|1|-41.22|
| B dynamic pulse |170.62|1|-35.62|
| C consonant texture |170.58|1|-47.72|
| D combined |170.61|1|-34.62|
| E D + local repair |170.65|0|-34.33|

All durations 14.84 s, RMS -17.95 dBFS. Low criterion: F0 > 0 and <115 Hz for at least 3 consecutive 10 ms frames; A–D and baseline contain 2.72–2.76 s, median 48.1 Hz, 5 frames. E patches 2.68–2.81 s with localized PSOLA crossfade, targeting low tier points at 140 Hz. Two shorter low estimates reportedly remain. This is a one-clip repair, NOT a generalized solution. Zero-F0 frames are not checked by this metric; a low estimate can also be an octave tracking error. Confirm with waveform/spectrogram and an independent tracker before diagnosing original voice leakage.

Round 13 modeled pole widths changed 179.3→237.2, 303.1→500.1, 250.4→413.1 Hz. These are computed from altered LPC pole radii, NOT independent final output measurements. 906 dynamic pulse frames, 125 noise frames, 1485 STFT frames. B magnitude-only, no phase changes. C is EQ/texture, not true pronunciation/timing conversion. All controls bounded and smoothed.
