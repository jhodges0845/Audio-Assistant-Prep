# Reproduce the character voice audition

Start here from a fresh checkout. The scripts contain all signal-processing settings and training choices. Run locally in Linux or WSL with Python 3.12, a C compiler, curl, and FFmpeg with the rubberband filter. The reference run used FFmpeg 7.1.6. Work in a disposable copy so repeat renders cannot overwrite listening notes.

From the repository root:

```bash
cd experiments/voice-replay/r17
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.3.5 scipy==1.17.0 scikit-learn==1.8.0 pyarrow==26.0.1 praat-parselmouth==0.4.7
for sp in rms slt; do
  curl -fL --retry 2 "https://huggingface.co/datasets/NathanRoll/cmu-arctic/resolve/main/data/$sp-00000-of-00001.parquet" -o "$sp.parquet" || exit 1
done
sha256sum -c inputs.sha256
cc -O3 -shared -fPIC dtw.c -o dtw.so
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python run.py
python ../r18/listen.py
sha256sum -c outputs.sha256
```

Check every command's exit status. If downloads are blocked, supply local parquet files with the listed hashes. The first render writes Held-out-audition.wav and results.json, including the exact training IDs, listening order and errors. The second writes ../r18/Texture-comparison.wav. It checks the Round 17 learned take against Round 18 A. Audio is mono PCM16 at 16 kHz. If a hash differs, record package versions, compare lengths and aligned samples against the saved audition, and report the mismatch before interpreting listening differences. Keep datasets, compiled libraries, WAVs and personal recordings out of Git.

## What to listen for

All Round 18 takes use the same RMS performance and SLT target, the same 160 paired CMU ARCTIC training sentences, and the same 1.72 pitch multiplier. The line b0495 was withheld. The non-neural nearest-neighbor mapper uses nearby sound spectra to predict changes in resonance.

| Audition | Order | Interpretation |
|---|---|---|
| Round 16, Two-actor-test | 1 source, 2 source with same-line target resonance, 3 rearranged target waveform grains, 4 natural target | The listener reported that take 2 sounded much like the second actor. Both 2 and 3 required a target reading of the line. |
| Round 17, Held-out-audition | Original at 0 s, A matched at 4.93 s, B learned at 9.87 s, C pitch-only at 14.80 s | Matched uses the second actor reading this sentence. Learned predicts resonance from other sentences. All three processed takes use Rubber Band. The listener heard a difference and intermittent robotic or scratchy sound, without rating each take individually. |
| Round 18, Texture-comparison | A at 0 s, B at 4.935 s, C at 9.87 s | A repeats Round 17 learned B. B softens and limits the resonance correction, especially on consonants, and changes the level handling. C uses B's filter with Praat PSOLA pitch shifting. The listener called C a big improvement on this line. |

Round 18 contained three takes. For a four-way recheck, designate **D as the unprocessed RMS performance**, clearly marked as a newly added control. Use the opening of the Round 17 file, which contains the same source sentence. Avoid confusing this D with Round 13 D (combined bandwidth, pulse and consonant processing).

## Recheck and next decision

1. Replay the saved and regenerated auditions. For a fresh listening test, shuffle A/B/C plus the source control, match playback level, and keep the key hidden until the listener responds. Ask which sounds like a different actor, which preserves the emphasis on “endure,” and where scratchiness appears. Record clip, timestamp and exact feedback.
2. Round 17 mean absolute spectral-envelope errors across eight held-out lines were 6.15 dB pitch-only, 4.42 dB learned and 1.81 dB same-line matched. These are acoustic results. Round 18 C has one favorable listener judgment. Its score on the other seven lines is unmeasured.
3. If C wins again, lock its settings and use two additional held-out IDs from results.json. In a disposable copy change b0495 in listen.py to each ID and render the same A/B/C comparison. Replace its hardcoded old-audition correlation check with a comparison to a separately rendered Round 17 learned baseline for that same ID; the old montage contains only b0495. Keep separate filenames per line. Then try one dry recording of a new speaker reading an original dialogue line and compare original, pitch-only and C. Record speaker transfer and emotional delivery separately. The current mapper was trained on RMS as input. Generalization to the new speaker has not yet been validated.

For the requested four-way blind recheck, run `python ../r18/recheck.py` from r17 after both verified renders. It writes Four-way-recheck.wav and private-key.json beside the texture audition. Save the key with each audition because the order changes on rerun.
