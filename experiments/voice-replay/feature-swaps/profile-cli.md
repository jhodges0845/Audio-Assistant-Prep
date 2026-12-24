Research-only adapter. Place these Python modules beside the existing trajectory.py kernel and use its pinned research environment. The import command records a local rights attestation and opaque provenance reference; it cannot establish the truth of that statement. Supply only authorized numeric parameters and authorized local source speech. The import/render commands do not enroll audio or use the network, change defaults, or claim identity quality.

python profile_cli.py import numeric.json authorized.json --authorized --direction deep-to-bright --provenance research-fixture
python profile_cli.py render authorized.json new.wav --direction deep-to-bright --source source.wav

The alternate direction is bright-to-deep. Both destinations must be new. Raw numeric format: schema trajectory-kernel-v1 with arrays exactly as specified by SHAPES. Never use untrusted pickles. Use profile_cli.py for all profile imports and renders. Atomic publication requires a filesystem supporting same-directory hard links.

The envelope version is authorized-trajectory-v2. This adapter targets the trajectory kernel, not the later experimental excitation/high-band variants; it does not claim a new voice-quality result.
Run python paired_gate.py validation.csv planned-ids.txt for a validation-only audit. Supply the predeclared validation ID list independently of measured rows. Incomplete finite pairs produce a neutral fallback, not a winning gain. The command never writes a lock or evaluates held-out speech. Existing research and application defaults are unchanged. Repository GPL-3.0 terms apply; authorization to use speech or profiles is separate.


## Opt-in local paired training

Install the pinned research dependencies, including scikit-learn 1.8.0. The
standalone trainer shares the existing ridge/cluster/random-feature fitting
routine; it uses the same monotone alignment costs as the research DTW C code
without a native compilation dependency. It does not import the old corpus
loader or evaluate held-out speech.

Create a local JSON manifest (example schema below; filenames are placeholders,
not included assets). Include 2–480 authorized *training* pairs with matching
transcripts and unique IDs/texts. Use relative paths under the manifest
directory, mono 16 kHz PCM16, 40 ms–30 s per WAV. Total training samples across
all files are bounded at 51 million (the original expanded 480-pair research recipe
requires 50,282,721 samples). List at least one reserved ID/text before
fitting; reserved recordings are never opened. Duplicate normalized training
or reserved text/IDs and duplicate training PCM content are rejected.

```json
{
  "version": "paired-training-v1",
  "direction": "deep-to-bright",
  "authorization": true,
  "provenance": "local-authorized-pair",
  "training": [
    {"id": "pair1", "source": "s1.wav", "target": "t1.wav", "source_text": "Line one.", "target_text": "Line one."},
    {"id": "pair2", "source": "s2.wav", "target": "t2.wav", "source_text": "Line two.", "target_text": "Line two."}
  ],
  "reserved": [{"id": "test1", "text": "Unseen line."}]
}
```

```sh
python training_cli.py manifest.json numeric.json --direction deep-to-bright --authorized
python profile_cli.py import numeric.json authorized.json --direction deep-to-bright --authorized --provenance local-authorized-pair
python profile_cli.py render authorized.json new.wav --direction deep-to-bright --source source.wav
```

Use the reversed training pairs and bright-to-deep direction for the reverse
experiment. These labels retain the specific research pitch-ratio constraint;
they do not classify speakers or describe all voices. A minimal valid manifest
is not a quality benchmark. Training may be CPU/memory intensive. The numeric
file is published atomically without overwrite; stdout reports a count and hash,
not transcripts, recordings or profile weights. Keep the manifest, recordings,
numeric profile and authorized envelope local. No network or inference access
to the target is required. Rights, actual transcript accuracy, identity,
recording independence, and truth/completeness of the reserved list are the
operator's responsibility: the schema cannot verify them. Do not claim
generalization or perceived quality from technical fixtures.

For a local training-time split receipt, add `--split-receipt` to
`training_cli.py` and save its stdout privately **before** evaluating any
reserved recording. The single JSON record binds the exact output profile
bytes and direction to the decoded training PCM fingerprints and the
training/reserved ID–normalized-text pairs. Each entry fingerprint hashes
the UTF-8 compact JSON array `[id, normalized_text]` without ASCII escaping.
Training entries preserve manifest order, with corresponding source/target
PCM digest pairs in the same order; reserved entries are sorted. PCM hashes cover little-endian mono PCM16 sample bytes, not WAV
headers. The report contains no transcripts, paths, weights or recordings.
Fingerprints can still reveal matches to known inputs; do not publish them.
Before opening any reserved audio, independently retain the SHA256 of the
exact receipt file and the numeric profile. Use the same provenance in the
authorized import as the training manifest; the receipt commits to it too.

```json
{
  "version": "paired-reserved-v1",
  "direction": "deep-to-bright",
  "authorization": true,
  "reserved": [
    {"id": "test1", "source": "held-source.wav", "target": "held-target.wav", "source_text": "Unseen line.", "target_text": "Unseen line."}
  ]
}
```

```sh
python evaluation_preflight.py split-receipt.json numeric.json authorized.json reserved.json --receipt-sha256 YOUR_PINNED_SHA256
```

The preflight checks the pinned receipt bytes, numeric profile bytes,
authorized envelope semantics and provenance, exact reserved set, local
bounded PCM, and no exact PCM overlaps (including repeats inside the
reserved split). It opens reserved recordings only after all metadata,
profile and split checks pass. The output is an inspection result, not a
render or quality score. Run evaluation from those same verified snapshots;
the tool does not prevent later file modification, bind code versions, verify
semantic duplicates, or isolate source-only inference by itself. An editable
receipt and its editable hash are not trustworthy timestamps or independent
proof of consent, speaker identity, transcript accuracy, independence or an
untouched split. Keep all inputs and both hashes private.
