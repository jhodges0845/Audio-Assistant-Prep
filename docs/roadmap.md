# v0.1: Dialogue production prototype

Build a repeatable workflow for transforming dialogue and evaluating character voices in context.

## Workflow
Create (record/import in an existing editor) -> Modify (reusable voice profiles) -> Arrange -> Mix -> Export. The same asset should travel through these stages without unnecessary manual work. Use an existing editor for recording, arrangements, fades, mixing and final story export; begin with ordinary WAV exchange, then automate only demonstrated friction.

## Scope
- [x] Establish host-independent Python voice processing and CLI adapter.
- [x] Add versioned editable JSON profiles and WAV rendering.
- [x] Add automated tests and CI configuration (execution and listening acceptance still required).
- [x] Record one short passage and compare neutral, deep and bright versions by ear. Deep was promising; bright and other DSP/Praat variants lacked character separation.
- [x] Add experimental WORLD provider as the next non-neural candidate, keeping DSP baseline.
- [ ] Validate WORLD installation and engine tests, then listen to the same recording with WORLD presets before deciding if the engine is sufficient.
- [ ] Choose the editor through a real import/arrange/export trial.
- [ ] Save two or more approved character profiles and use them on multiple dialogue lines.
- [ ] Assemble a short scene with narration, dialogue, licensed music and effects; export a finished segment.
- [ ] Add simple sound generation or editor automation only if the scene exposes a real need.

## Done means
One finished, listenable audio story scene with distinct, consistent voices and a repeatable workflow. Keep original recordings, preserve recipes, and track audio source licenses. Evaluate quality by listening; synthetic DSP tests are not sufficient.

## Deferred
Standalone editor, multiple host adapters, advanced sound generation, procedural music, searchable asset library, game integrations, LLM context export and integrated AI services. Design recipes to remain serializable so optional LLM support is possible later. No required AI. Project source is GPL-3.0-only; consult the third-party notices before distributing dependencies or reference material.
