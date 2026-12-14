# Review of the voice-conversion experiments — 2026-12-09

Read alongside [the original research handoff](voice-research-handoff.md). This review inspected the actual local Round 10–13 Python scripts and WAVs, plus the untrained reference converter.

## 1. Verified source-waveform leakage

A pitch floor is not a guarantee that output speech is converted. Praat overlap-add uses detected pitch pulses to resynthesize voiced portions. If a voiced/creaky segment is rejected, updating the pitch tier does not necessarily replace its waveform.

Re-read PCM16 WAVs at 24 kHz. At 2.70–2.80 s, Round 11 pitch-only vs original has Pearson correlation rounding to 1.0000 and least-squares gain-adjusted relative L2 error 0.0016 (0.16%). In other words, the waveform is nearly unchanged apart from gain. Praat AC with 5 ms step, floor 40 Hz, ceiling 450 Hz reports ~41–48 Hz at 2.71–2.76 s in both original and pitch-only output. Round 13 D retains 0.9958 correlation with original in 2.75–2.79 s. E still produces two low estimates at 5 ms hop when inspected near the region; the previous 3-consecutive-10-ms-frame check misses these. Exact word mapping is unverified. The low F0 can be irregular/creaky phonation rather than a clean periodic fundamental, but the waveform comparison establishes actual source retention in these windows independent of the F0 estimate. Do not confuse intended target tier with actual output F0.

Generalize by auditing the union of reliable source periodicity evidence, pulse coverage and output F0 confidence. Distinguish silence/unvoiced consonants from uncertain creaky voiced regions. Require a bounded alternate resynthesis policy for uncertain voiced frames, not a hard-coded time patch. Test retained unvoiced consonants separately. Confirm low-pitch estimates with independent harmonic/pulse evidence; test at multiple frame hops. The goal is to reduce unintended low-pitch leakage without destroying legitimate unvoiced sounds.

## 2. Why identity stays recognizable: the actual implementation

Round 13 A/B/C/D all use the same repaired PSOLA waveform, then multiply its STFT by mostly real, bounded gains. B explicitly discards phase correction; C is noise-band EQ. They retain original excitation timing, almost all phase, durations, accent, articulation and prosodic contour. This is expected to alter timbre, not fully change identity. The combined D difference RMS is -34.62 dBFS against baseline RMS -17.95 dBFS (difference-to-baseline RMS ratio ~14.7%, not a perceptual distance). The new bandwidth numbers represent modeled LPC poles, not independently measured final formant bandwidths.

Round 11 formant_filter computes H_new/H_old using LPC analysis of the original recording and applies it to a different PSOLA waveform. The resulting envelope is only correct if PSOLA retained H_old exactly. Its frequency gate also attenuates correction below ~250 Hz. Estimate the current rendered envelope and compare against the desired envelope, verify peaks on known synthetic vowel signals and real matched vowels. Do not assume moving pole angles or a fixed LPC peak index necessarily moves the measured F1. At higher F0 the first formant may be hard to estimate from sparse harmonics.

The residual template is not pure vocal fold excitation: LPC fit errors, pre-emphasis differences, microphone/recording characteristics and vowel acoustics remain. Aligning one largest residual sample and normalizing to 32 samples cannot establish glottal closure/open quotient or a universal speaker signature. Two F1 groups are not matched phonemes. Current analysis is useful for hypotheses but insufficient to infer a reliable causal transformation.

## 3. Highest-information next experiment: real paired conversion, not more EQ

The existing reference_vc prototype was never trained on real speech. The measured RMS→SLT differences are being applied to Garth Comira (a different source speaker). That mismatch is a major uncontrolled variable.

First establish feasibility on a truly matched source/target pair: RMS and SLT, same 40–100 sentences, 10+ wholly held-out sentences. Acquire raw 16 kHz CMU ARCTIC under its terms; local retrieval was still blocked at this review. GitHub connector can read original bytes but has not transferred full recordings into the local Python environment. Do not substitute invented reference audio. Start with a WORLD analysis/synthesis baseline, pitch-only baseline, and the existing statistical mapping prototype. For the next candidate replace the source spectral-envelope trajectory with a phone-conditioned target prediction rather than merely multiplying the source by a global ratio. Add trajectory continuity and duration/prosody controls as separate ablations. Keep original performance's intent and stress; do not directly copy target words into the output. Use the same source speaker for training and evaluation first. Test cross-source generalization only afterward.

The prototype's voiced-only mapping retains source fine cepstral detail, source aperiodicity and all unvoiced frames. The clipped local GMM regression may under-convert, especially out-of-distribution. Review alignment error and test a stronger target-envelope replacement with appropriate smoothing and held-out tests. Compare the neutral vocoder round trip as well. Do not train on the test clip.

## 4. Practical decision gate

The research goal is a believable distinct character, not matching a named real speaker. Evaluate randomized loudness-matched held-out clips for naturalness, intelligibility and difference from original speaker, separately. Do not treat F0, formants, pulse RMSE or classifier score alone as acceptance. Consider a locally run, appropriately licensed pretrained neural converter as a quality ceiling/reference, not necessarily a production dependency.

## Implementation follow-up: Round 14

See [the standalone experiment and test results](../experiments/README.md). Full resynthesis removed the previously observed waveform retention in the reference clip. Direct target-envelope prediction and held-out evaluation are implemented; real paired speech training is pending. Production engine and CI unchanged.
