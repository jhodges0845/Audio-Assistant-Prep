# v0.1: Dialogue production prototype

Build a repeatable workflow for transforming dialogue and evaluating character voices in context.

## Workflow
Create (record/import in an existing editor) -> Modify (reusable voice profiles) -> Arrange -> Mix -> Export. The same asset should travel through these stages without unnecessary manual work. Use an existing editor for recording, arrangements, fades, mixing and final story export; begin with ordinary WAV exchange, then automate only demonstrated friction.

## Scope
- [x] Establish host-independent Python voice processing and CLI adapter.
- [x] Add versioned editable JSON profiles and WAV rendering.
- [x] Add automated tests and CI configuration (core CI passed on 2026-12-18; listening acceptance still required).
- [x] Record one short passage and compare neutral, deep and bright versions by ear. Deep was promising; bright and other DSP/Praat variants lacked character separation.
- [x] Add experimental WORLD provider as the next non-neural candidate, keeping DSP baseline.
- [ ] Validate WORLD installation and engine tests, then listen to the same recording with WORLD presets before deciding if the engine is sufficient.
- [ ] Choose the editor through a real import/arrange/export trial.
- [ ] Save two or more approved character profiles and use them on multiple dialogue lines.
- [ ] Assemble a short scene with narration, dialogue, licensed music and effects; export a finished segment.
- [ ] Add simple sound generation or editor automation only if the scene exposes a real need.

## Voice conversion: decisions and Q1 readiness

The March 31, 2027 target is a **repeatable, opt-in review workflow**, not a promise that a new voice is ready. [Issue #4](https://github.com/jhodges0845/Audio-Assistant-Prep/issues/4) tracks acceptance.

| Decision | Evidence and limit |
| --- | --- |
| Keep the research profile CLI separate from the default renderer. | The [profile CLI](../experiments/voice-replay/feature-swaps/profile-cli.md) imports authorized numeric profiles and renders either direction from source alone. Import records the operator's attestation, not independent proof of rights. Workflow tests on a synthetic signal cannot establish speaker identity. |
| Verify local enrollment and reserved-data preflight. | [Paired training and evaluation preflight](../experiments/voice-replay/feature-swaps/profile-cli.md) bind a training-time receipt to exact profile bytes, direction, provenance, training PCM fingerprints and a predeclared reserved set. Preflight checks pinned receipt and profile bytes, matching envelope and reserved set, bounded PCM and exact-content overlap. It does not prove rights, independence, transcript accuracy or prevent later file changes. |
| Retain the acoustic baseline. | [Trajectory](../experiments/voice-replay/feature-swaps/trajectory.md), [residual](../experiments/voice-replay/feature-swaps/excitation_residual.md), [upper-band](../experiments/voice-replay/feature-swaps/highband_gate.md) and [budget](../experiments/voice-replay/feature-swaps/budget_gate.md) studies show some reductions in error, not consistent gains across both directions. |
| Do not promote either subsequent waveform change. | [Pulse shaping](../experiments/voice-replay/pulse-study/README.md) missed its harmonic and periodicity criteria. [Envelope warping](../experiments/voice-replay/warp-study/README.md) improved reverse envelope error but worsened voicing measures. Both selected bypass on validation: held-out replay of bypass is not evidence for a changed voice. |

**By March 31:**
1. **Technical workflow verified:** native Linux and Windows CI passed profile import, source-only rendering in both directions and no-overwrite checks ([#11](https://github.com/jhodges0845/Audio-Assistant-Prep/pull/11)–[#14](https://github.com/jhodges0845/Audio-Assistant-Prep/pull/14)). Bounded enrollment and reserved preflight also passed automated tests. These are workflow checks, not listening acceptance.
2. Before advancing a new conversion, freeze the validation criteria and reserve unseen texts. Check both directions against bypass and report regressions alongside gains. Before claiming generalization, repeat on another separately authorized pair; if unavailable, keep the single-pair limit explicit.
3. When a candidate earns a listening trial, hold one blind, level-matched review comparing source, conversion, and target on multiple unseen lines in both directions. Record the owner's verdict on identity, intelligibility and artifacts separately. **Listening acceptance is pending.** Until that review supports promotion, keep the default unchanged and defer editor integration, emotion and delivery.

## Natural-repeat evidence

An independent recording corpus, not an independent conversion benchmark: [REHASP 0.5](https://doi.org/10.7488/ds/39), Henter, Merritt, Shannon, Mayo and King (2014), University of Edinburgh audio under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [associated study](https://doi.org/10.21437/Interspeech.2014-361) reports perceptual effects of modelling assumptions; these particular repeat pairs are not individually listener-rated.

A fixed protocol measured 600 disjoint adjacent same-text repeat pairs (one talker, 30 prompts, 40 recordings each, successive repetitions paired and sorted prompts alternated into 15-prompt halves). Medians of per-prompt median absolute differences and 95% prompt-cluster bootstrap intervals (5,000 draws, seed 20261224):

| Per-utterance summary difference | Half A | Half B |
| --- | ---: | ---: |
| Centered 30-ms spectral movement (dB) | 0.169 [0.163, 0.199] | 0.171 [0.154, 0.228] |
| Median HNR (dB) | 1.051 [0.960, 1.179] | 1.160 [0.949, 1.376] |
| Harmonic periodicity, 1.5–3.5 kHz (unitless) | 0.081 [0.073, 0.082] | 0.075 [0.058, 0.104] |
| Median pitch (semitones) | 0.341 [0.321, 0.383] | 0.279 [0.242, 0.325] |

A second frozen protocol aligned four fixed disjoint pairs per prompt (repetitions 1/2, 11/12, 21/22 and 31/32; 120 pairs), using the existing content-context DTW and active/frication masks in each order. These are the same aggregation and bootstrap procedure:

| Order / half | Broad envelope (dB) | Frication (dB) | Active / frication frames |
| --- | ---: | ---: | ---: |
| Forward A | 3.343 [3.307, 3.461] | 2.840 [2.624, 3.006] | 68% / 13% |
| Forward B | 3.279 [3.153, 3.422] | 2.614 [2.274, 3.023] | 69% / 16% |
| Reverse A | 3.347 [3.298, 3.447] | 2.719 [2.625, 3.186] | 68% / 14% |
| Reverse B | 3.277 [3.146, 3.422] | 2.618 [2.185, 3.148] | 70% / 17% |

All 240 ordered alignments were valid. The orders use the same takes, not independent replications. The strict phone-aligned signed-delta metric was unavailable without matching phone boundaries.

On one previously reviewed sentence in two directions, a rejected conversion's HNR gap was only 0.109 dB, smaller than the typical natural-repeat gap. Rejected conversion envelope gaps were 4.70–4.75 dB; target reconstructions judged acceptable had gaps of 2.80–3.07 dB. The reconstruction is not a successful source conversion. These comparisons use corresponding metric definitions but different speakers, text, recordings and alignment grids: they motivate further investigation, not thresholds or population estimates. Natural-repeat variation does not replace same-waveform artifact guards.

No identity model was fitted, no new conversion was tested and no guard changed.

## Training-only temporal diagnostics (2026-12-24)

These are diagnostic feature studies, not independent held-out conversion evaluations or listening trials. All inputs were previously authorized training recordings. No new speech waveform was rendered or played, no source or target recording, model, or transcript is distributed here, and no runtime setting or artifact guard changed.

- **Coupling proxies:** an initial strict stable-F0/energy mask retained only 1.41–2.63% of candidate windows and 1–3 eligible prompts. A separately specified continuous-conditioning test controlled for F0, energy, phone and position, used within-segment rotation as a negative control, and retained 42 of 47 evaluation prompts in each direction. Only 4 of 24 individual estimators and **0 of 6 group gates** passed. These acoustic proxies do not establish physiological coupling; stop this line rather than relaxing gates or repeating independent filters.
- **Source-only predictability:** sorted training-only cache prompts were split into alternating fit/evaluation sets (48/47). A fixed ridge predictor used an eight-coefficient, level-excluded log-band cepstral representation (40-ms windows, 10-ms hop) and source-only ±20-ms context. Target alignment was used only to construct fit and evaluation outcomes; no target timing or phone labels were predictor inputs. On matched within-phone 30-ms pairs, improvement over the frame-only predictor was positive for static and signed-delta MAE in both directions. Paired median static/delta gains over the frame-only predictor were +0.245 [+0.178, +0.293] / +0.389 [+0.320, +0.471] forward and +0.133 [+0.088, +0.175] / +0.234 [+0.172, +0.286] reverse (95% prompt-bootstrap intervals; same cepstral units as below). Mean-only and within-segment rotated controls were also beaten. The eligible evaluation counts were 46/47 and 47/47, with 2,285/3,154 and 2,314/3,018 candidate starts retained.
- **Joint objective:** on 96 different historical training prompts, split 48/48 (33 fit and 34 evaluation prompts eligible in each direction), a predeclared ridge objective jointly penalized static and signed-delta errors. Relative to fixed context-only regression, paired median gains (95% intervals) were +0.019 [−0.019, +0.034] and +0.060 [+0.048, +0.075] forward; +0.010 [−0.009, +0.055] and +0.074 [+0.032, +0.090] reverse, respectively. Delta improved, but both static intervals included zero; the frozen joint gate failed. Stop rather than tune the objective against these results.

### Cached control comparison

The fixed source-context predictor was compared with the original source and the existing historical source-only rendered control. It reused the exact 95-prompt train-only cache, split, masks, source-grid endpoints and counts above; the earlier control scores were reproduced exactly. Each cached control had the same sample count as its source, and both originals in each pair matched their archived training PCM fingerprints. Historical profile training included these texts, so the rendered control had training exposure that the new predictor's fit did not; this is a diagnostic comparison, not a fair generalization contest. Cached control provenance was checked against the original preparation procedure, not independently rerendered.

Errors are mean absolute differences in the eight-dimensional log-band cepstral representation, **not dB**. Positive gains mean lower error for context prediction. Paired per-prompt median gains versus cached control, with 95% percentile bootstrap intervals (4,000 prompt draws, seed 20261224):

| Direction | Static MAE gain | Signed 30-ms delta MAE gain |
| --- | ---: | ---: |
| Deep to bright | −0.158 [−0.419, +0.107] | +0.499 [+0.385, +0.564] |
| Bright to deep | −0.352 [−0.685, +0.018] | +0.420 [+0.252, +0.651] |

The two alternating evaluation halves agreed on the signs; both metrics beat original-source and rotated controls. The frozen criterion required at least 30 evaluation prompts, positive median gains in both halves and positive lower bounds for both metrics against the cached render in both directions. **Static failed in both directions.** Direct feature prediction improves the local temporal metric, but has not demonstrated simultaneous static improvement or established that waveform realization alone is the bottleneck. Do not promote the predictor, relax guards, or infer speaker identity from these results.

Next: assess pronunciation and acoustic alignment eligibility in future authorized data selections before locking the split; retain the failed independent diagnostic below without tuning its criteria or reusing it to select a new predictor. Preserve the reserved-data preflight and consolidated blind listening acceptance gate.

### Final historical training diagnostics

Two fixed studies each used a separate group of 144 historical training prompts, split 72/72 for fitting and diagnosis. The table reports paired median improvements over direct context regression in cepstral MAE units (95% prompt-bootstrap intervals). Positive means lower error; temporal error measures signed 30-ms changes.

| Method / direction | Eligible diagnostic prompts | Static improvement | Temporal improvement |
| --- | ---: | ---: | ---: |
| Nonlinear residual, deep to bright | 49/72 | +0.076 [−0.002, +0.208] | −0.621 [−0.708, −0.442] |
| Nonlinear residual, bright to deep | 49/72 | +0.065 [−0.089, +0.168] | −0.494 [−0.593, −0.401] |
| Trajectory constraint, deep to bright | 49/72 | −0.060 [−0.129, −0.006] | +0.172 [+0.139, +0.201] |
| Trajectory constraint, bright to deep | 48/72 | −0.019 [−0.060, +0.030] | +0.129 [+0.111, +0.172] |

The nonlinear residual worsened temporal prediction in both directions. The trajectory constraint combined separately predicted static shape and change over the full source sequence without target timing at inference. It improved motion but not static shape. Neither method met the requirement to improve both metrics. Stop feature-regression trials on this historical corpus; do not relax the gates or reuse these diagnostics as fresh evaluation. No reserved recordings were opened, no waveforms were rendered, and no method was promoted.

## Independent coverage check

A private numeric replication used [OpenSLR 83](https://www.openslr.org/83/) (CC BY-SA 4.0; [Demirşahin et al., 2020](https://aclanthology.org/2020.lrec-1.804/)). Of 48 fit and 48 diagnostic prompts from a second speaker pair, only 26 fit prompts in each direction and 24/48 male-to-female and 23/48 female-to-male diagnostic prompts met the original segment criteria. The minimum was 30 diagnostic prompts per direction. **Replication was not established.** All 47 reserved pairs remained unopened.

On eligible prompts only, median context-over-frame static/delta gains in cepstral units were +0.181 [0.087, 0.237] / +0.279 [0.090, 0.559] male-to-female and +0.241 [0.094, 0.374] / +0.439 [0.007, 0.518] female-to-male (95% prompt-bootstrap intervals). These are descriptive, not evidence of representative conversion quality. No waveform was rendered.

Eight fit and nine diagnostic prompts contained words absent from the pronunciation dictionary; none had matched segments. Another eight and nine respectively had dictionary coverage but no matches. Of 32 fit and 30 diagnostic prompts with matches, six fit prompts in each direction and six/seven diagnostic prompts respectively fell below the 12-start minimum. This association does not establish causation.

For **future** selections, run `python experiments/voice-replay/feature-swaps/lexical_coverage.py prompts.tsv vocabulary.txt` locally before locking a split. Supply UTF-8, headerless ID-tab-text rows and one lowercase English word per vocabulary line, derived from the intended aligner's dictionary. Tokenization uses lowercase ASCII letters and apostrophes (other characters split tokens). Totals count occurrences, not unique words. Inputs are capped at 1 MiB / 10,000 prompts and 8 MiB of vocabulary. The tool reports counts only; spelling coverage cannot predict boundary accuracy or replace acoustic eligibility checks. Do not use it to revise a locked split.

## Independent listener-naturalness calibration

No single acoustic measure reliably ranked listener-rated naturalness in both conversion directions. A frozen protocol tested 1,240 existing [VCC2020 Task 1 conversions](https://doi.org/10.5281/zenodo.4433173): 31 systems, four speaker pairs per direction and five prompts. English and Japanese listener cohorts contributed 6,686 and 7,378 valid quality ratings respectively. The [versioned release](https://github.com/nii-yamagishilab/VCC2020-listeningtest/blob/v1.0.1/README) identifies the audio licenses (ODbL 1.0 / DbCL 1.0) and ratings license (CC BY 4.0); see the [challenge report](https://www.isca-archive.org/vccbc_2020/yi20_vccbc.pdf).

Each score was the negative absolute difference from the corresponding natural target speaker's median statistic, not a time-aligned comparison: the reference sentences differed. Within each speaker pair and prompt, tied-rank Spearman correlation compared the 31 systems' scores and mean quality ratings; the table averages the strata. Intervals are 95% system-cluster bootstrap intervals (4,000 joint draws, seed 20261224).

| Direction / cohort | Median voiced HNR | Harmonic periodicity (1.5–3.5 kHz) | Centered 30-ms spectral movement |
| --- | ---: | ---: | ---: |
| Male to female / English | −0.211 [−0.357, −0.042] | −0.211 [−0.419, +0.027] | +0.078 [−0.185, +0.336] |
| Male to female / Japanese | −0.206 [−0.353, −0.036] | −0.195 [−0.410, +0.057] | +0.010 [−0.237, +0.261] |
| Female to male / English | +0.104 [−0.143, +0.340] | +0.221 [+0.0003, +0.405] | −0.051 [−0.243, +0.151] |
| Female to male / Japanese | +0.126 [−0.110, +0.361] | +0.264 [+0.059, +0.430] | −0.124 [−0.287, +0.057] |

Only the negative forward HNR associations and positive reverse periodicity associations excluded zero in both cohorts. Leave-one-pair-out means largely retained their signs; Japanese forward spectral movement remained near zero. These are descriptive associations over five texts and four pairs per direction, not estimates for new speakers or texts; intervals are not adjusted for multiple comparisons. Speaker identity and aligned similarity were not tested. Keep existing artifact guards and separate blind listening acceptance; do not change thresholds, select new metrics against these ratings, or promote a conversion from this result. No waveform was generated, no model trained and no reference data redistributed.

## Done means
One finished, listenable audio story scene with distinct, consistent voices and a repeatable workflow. Keep original recordings, preserve recipes, and track audio source licenses. Evaluate quality by listening; synthetic DSP tests are not sufficient.

## Deferred
Standalone editor, multiple host adapters, advanced sound generation, procedural music, searchable asset library, game integrations, LLM context export and integrated AI services. Design recipes to remain serializable so optional LLM support is possible later. No required AI. Project source is GPL-3.0-only; consult the third-party notices before distributing dependencies or reference material.

