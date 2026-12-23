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

## Voice research gate (2026-12-22)
- [x] Preserve exact Round 17 and 18 replay; log bidirectional feature swaps and prior listening findings.
- [x] Compare strictly non-neural spectral trajectory models with the existing MLP-assisted waveform control on fresh, disjoint texts; quantify artifact proxies.
- [x] Test [residual resonance and harmonic contrast](../experiments/voice-replay/feature-swaps/excitation_residual.md) on disjoint texts. Both directions reduced envelope error; the upper-band/periodicity trade-off remains.
- [x] Test [voiced and frication-gated upper-band corrections](../experiments/voice-replay/feature-swaps/highband_gate.md) on 24 new paired sentences. Neither direction passed the fixed objective gate; do not promote.
- [x] Freeze [direction-specific upper-band budgets](../experiments/voice-replay/feature-swaps/budget_gate.md) on validation before a sixth holdout. Reverse reduced voiced upper-energy error 19% inside the sample-mean envelope guard; forward is unchanged.
- [ ] Close the remaining gap in spectral trajectories and excitation, especially upper-band balance and periodicity; no claim that the measured improvements resolve audible artifacts.
- [ ] Consolidate blind listening across both conversion directions before selecting any default. Defer emotion and delivery and do not impose runtime constraints yet.
- [ ] Validate additional authorized speaker pairs and integrate a selected, source-only profile into the Python core before editor integration.

See [the trajectory study](../experiments/voice-replay/feature-swaps/trajectory.md) and [tracking issue #4](https://github.com/jhodges0845/Audio-Assistant-Prep/issues/4). The existing renderer remains unchanged; experimental profiles are not validated character voices.

## Done means
One finished, listenable audio story scene with distinct, consistent voices and a repeatable workflow. Keep original recordings, preserve recipes, and track audio source licenses. Evaluate quality by listening; synthetic DSP tests are not sufficient.

## Deferred
Standalone editor, multiple host adapters, advanced sound generation, procedural music, searchable asset library, game integrations, LLM context export and integrated AI services. Design recipes to remain serializable so optional LLM support is possible later. No required AI. Project source is GPL-3.0-only; consult the third-party notices before distributing dependencies or reference material.

