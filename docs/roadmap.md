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
| Retain the acoustic baseline. | [Trajectory](../experiments/voice-replay/feature-swaps/trajectory.md), [residual](../experiments/voice-replay/feature-swaps/excitation_residual.md), [upper-band](../experiments/voice-replay/feature-swaps/highband_gate.md) and [budget](../experiments/voice-replay/feature-swaps/budget_gate.md) studies show some reductions in error, not consistent gains across both directions. |
| Do not promote either subsequent waveform change. | [Pulse shaping](../experiments/voice-replay/pulse-study/README.md) missed its harmonic and periodicity criteria. [Envelope warping](../experiments/voice-replay/warp-study/README.md) improved reverse envelope error but worsened voicing measures. Both selected bypass on validation: held-out replay of bypass is not evidence for a changed voice. |

**By March 31:**
1. Demonstrate authorized profile import and source-only rendering in both directions on Linux and Windows, including refusal to overwrite an existing profile or WAV. Count a platform only after a native run passes.
2. Before advancing a new conversion, freeze the validation criteria and reserve unseen texts. Check both directions against bypass and report regressions alongside gains. Before claiming generalization, repeat on another separately authorized pair; if unavailable, keep the single-pair limit explicit.
3. When a candidate earns a listening trial, hold one blind, level-matched review comparing source, conversion, and target on multiple unseen lines in both directions. Record the owner's verdict on identity, intelligibility and artifacts separately. **Listening acceptance is pending.** Until that review supports promotion, keep the default unchanged and defer editor integration, emotion and delivery.

## Done means
One finished, listenable audio story scene with distinct, consistent voices and a repeatable workflow. Keep original recordings, preserve recipes, and track audio source licenses. Evaluate quality by listening; synthetic DSP tests are not sufficient.

## Deferred
Standalone editor, multiple host adapters, advanced sound generation, procedural music, searchable asset library, game integrations, LLM context export and integrated AI services. Design recipes to remain serializable so optional LLM support is possible later. No required AI. Project source is GPL-3.0-only; consult the third-party notices before distributing dependencies or reference material.

