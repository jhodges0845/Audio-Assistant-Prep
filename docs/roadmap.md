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

No identity model was fitted, no new conversion was tested and no guard changed. Next, investigate coupled spectral shape and excitation dynamics rather than repeating independent filter approaches that failed validation.

## Done means
One finished, listenable audio story scene with distinct, consistent voices and a repeatable workflow. Keep original recordings, preserve recipes, and track audio source licenses. Evaluate quality by listening; synthetic DSP tests are not sufficient.

## Deferred
Standalone editor, multiple host adapters, advanced sound generation, procedural music, searchable asset library, game integrations, LLM context export and integrated AI services. Design recipes to remain serializable so optional LLM support is possible later. No required AI. Project source is GPL-3.0-only; consult the third-party notices before distributing dependencies or reference material.

