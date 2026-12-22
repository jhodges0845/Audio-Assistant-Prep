# Audio Assistant

Open-source, artist-first audio production toolkit. The initial use case is story dialogue production. Audio Assistant is an early research prototype, not a complete audio editor or a validated voice conversion product.

## Workflow

Create → Modify → Arrange → Mix → Export. Start with WAV recordings from an existing editor, process dialogue using a reusable voice recipe, then arrange and mix in that editor. The Python core does not import any host editor APIs. The command-line interface is the initial adapter. A direct editor integration is not implemented yet.

## Run the voice experiment

Use Python 3.11 in a virtual environment.

```sh
python -m venv .venv
```

Activate it (PowerShell: `.venv\Scripts\Activate.ps1`; macOS/Linux: `source .venv/bin/activate`), then:

```sh
python -m pip install -r requirements.txt
python audio_cli.py recording.wav deep.wav --profile profiles/deep.json
python audio_cli.py recording.wav bright.wav --profile profiles/bright.json
python -m unittest discover -s tests -v
```

Record a short passage as a mono or stereo WAV (48 kHz recommended). Import the two new WAVs back into your editor and listen against the original. Adjust profile JSON parameters to taste. Outputs are 16-bit PCM WAV at the original sample rate; existing outputs and input files are never overwritten.

The prototype provides pitch shifting, a high-pass filter, optional compression and peak normalization. It is not a full noise-removal, formant control or voice conversion engine. The supplied profiles are experimental starting points, not validated character voices. No AI or cloud credentials are required.

## Experimental WORLD provider

This non-neural analysis/resynthesis engine can be installed independently of Pedalboard. Use Python 3.11 and a virtual environment:

```sh
python -m pip install -r requirements-world.txt
python audio_cli.py recording.wav world-neutral.wav --profile profiles/world-neutral.json
python audio_cli.py recording.wav world-warm.wav --profile profiles/world-female-warm.json
python audio_cli.py recording.wav world-clear.wav --profile profiles/world-female-clear.json
python audio_cli.py recording.wav world-storyteller.wav --profile profiles/world-storyteller.json
python -m unittest discover -s tests -p test_world_voice.py -v
```

WORLD recipes select the provider automatically. Supported input sample rates are 16, 22.05, 24, 32, 44.1 and 48 kHz; stereo is downmixed to mono. Existing DSP recipes still select the original provider. The new controls manipulate median pitch, intonation, spectral envelope, harmonic/noise balance and spectral tilt. These are experimental, not approved character voices. See [the WORLD experiment](docs/world-experiment.md) for limitations, license notes and acceptance criteria.

## Voice research

Start with the [research notebooks](research/README.md) for experiment summaries, then follow the [replay guide](experiments/voice-replay/README.md) to verify Rounds 17 and 18. The [earlier measurements](docs/voice-research-handoff.md) and [pitch analysis](docs/voice-research-review.md) explain the design of the [reference conversion experiment](experiments/README.md). Experimental scripts run separately from the CLI. The [trajectory study](experiments/voice-replay/feature-swaps/trajectory.md) compares a strictly non-neural spectral mapper with the earlier MLP-assisted waveform renderer; neither is an approved production voice converter.

## Scope and licensing

Copyright (c) 2026 Jason Hodges.

Audio Assistant source code and project-authored documentation are licensed under the [GNU General Public License, version 3](LICENSE) (GPL-3.0-only). Third-party dependencies and reference data retain their own licenses; see [third-party notices](THIRD_PARTY_NOTICES.md). The license does not grant rights to third-party recordings, voices, trademarks, or separately created stories, artwork, or other production assets.

See [the v0.1 roadmap](docs/roadmap.md), [voice replay instructions](experiments/voice-replay/README.md), and [contribution guide](CONTRIBUTING.md). Report security issues as described in [SECURITY.md](SECURITY.md). Do not commit personal recordings, production assets, datasets, credentials, or private listening keys.

