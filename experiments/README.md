# Round 14: reference-envelope replacement

Standalone research code, not a production provider. See [research review](../docs/voice-research-review.md). Existing engine, workflow and dependencies remain unchanged.

## Results

On the same 14.84 s LibriSpeech reference, full WORLD resynthesis with low-floor DIO/StoneMask, independent Praat AC recovery of confident missed voiced frames, octave correction, and bounded target F0 eliminated detected low-pitch frames (<115 Hz) in this particular pitch-control rendering. 5 ms Praat analysis: old combined 15 low frames, new 0. Pearson correlation with original over the known 2.75–2.79 s region: old 0.99583, new -0.02724. Median F0: old 170.51 Hz, new 177.32 Hz. This is a pitch-only diagnostic, not perceptual evidence of a different speaker. Other inputs, detector confidence, unvoiced transitions and quality remain unvalidated. No original waveform is copied in the new resynthesis path.

Four local tests passed (synthetic low F0, silence, direct envelope mapping, synthetic paired train/convert). These tests use synthetic inputs.

## Run locally

Use an isolated Python 3.11 environment. Review optional dependencies/licenses (Praat/Parselmouth GPL, WORLD BSD, PyWORLD MIT, scikit-learn BSD; see upstream terms). Keep experimental dependencies out of the production engine.

```sh
python -m pip install -r experiments/requirements-reference.txt
python -m unittest discover -s experiments -p "test_reference_conversion.py"
```

After reviewing the source terms, optionally retrieve the six original CMU ARCTIC research clips, outside the repository:

```sh
python experiments/fetch_reference_pilot.py ../aa-reference-pilot
python experiments/reference_conversion.py ../aa-reference-pilot/rms ../aa-reference-pilot/slt ../aa-reference-results --train-count 2 --held-count 1
```

Small pilot is only a smoke test. For useful evaluation, obtain at least 40 paired training sentences plus 10 separate held-out sentences, matching basename/text, from the same authorized source/target pair. Default CLI split is 40/10. Do not train on test dialogue. Do not use specific research speaker identity as a commercial character without appropriate permissions.

The experiment aligns spectra using DTW (not verified phone labels), learns direct target low-order cepstral prediction via GMM-gated ridge, suppresses source fine spectral detail in voiced regions, smooths predicted trajectories, and retains source timing/energy and aperiodicity. Neutral WORLD, pitch-only, moderate replacement, and full replacement use matched RMS (not LUFS); pitch-only and replacement share the target F0 map. Source and target recordings are included as controls locally. Compare intelligibility, naturalness and identity separately. If a real paired experiment fails, benchmark an appropriately licensed pretrained local neural converter instead of indefinite EQ iteration.

The implementation does not yet map target aperiodicity, consonant identity, or duration. Source/target mismatch remains a concern for transfer to other speakers.
