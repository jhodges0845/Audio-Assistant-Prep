# WORLD experiment

User listening feedback: the deep DSP voice was useful; bright sounded elf-like; subsequent subtler profiles were too similar to the source; Praat feminine profiles improved somewhat but lacked believable conversion quality.

WORLD is a non-neural speech vocoder (modified BSD); PyWORLD is MIT; NumPy and SciPy are BSD. See upstream licenses at https://github.com/mmorise/World and https://github.com/JeremyCCHsu/Python-Wrapper-for-World-Vocoder. Preserve applicable notices when distributing. The existing optional DSP engine uses GPLv3 Pedalboard; using WORLD does not resolve the distribution obligations of that engine. Project source is GPL-3.0-only; see the repository license and third-party notices.

## Experiment
Use the same input recording in all comparisons. Render world-neutral first to separate vocoder artifacts from transformation artifacts, then world-female-warm, world-female-clear and world-storyteller. Compare against original and existing DSP/Praat samples. No audio files are committed.

Controls: target median pitch or relative semitone shift; spectral envelope frequency scaling (approximate formant shift, not anatomical modeling); log-F0 range; frequency-dependent aperiodicity adjustment (approximate breathiness); spectral power tilt. Unvoiced frames are not warped. WAV inputs can be mono or stereo (downmixed to mono), 16–48 kHz at supported rates; output preserves frame count and sample rate. Peak normalization is not audiobook mastering.

Acceptance: intelligible, natural dialogue; female profiles sound like a distinct plausible character without exaggerated pitch; preserve performance timing; repeat across multiple utterances. This is not a trained speaker conversion system and cannot guarantee perceived gender or speaker identity. Vocoder artifacts, consonant transitions and pitch tracking can limit quality.

## Stabilized voice experiment (round 9)

The original profiles remain as baselines. New recipes opt into `stabilized: true`: local octave-outlier correction, bounded StoneMask refinement, voiced-segment pitch smoothing, and selective high-frequency consonant restoration above 3.5 kHz. The original full-band waveform is never blended back. A 15 ms voicing guard and high-to-low-band energy confidence reduce the risk of restoring a missed voiced segment. This is not a guarantee of naturalness; sustained octave errors, missed voicing, timbre, and vocoder buzz remain possible. Noise reduction is deliberately excluded from this comparison.

Run the manual test workflow for Windows and Linux checks. For a local listening comparison, run `python -m scripts.render_voice_comparison reference.wav listening-test` with an authorized recording and the WORLD dependencies installed.
