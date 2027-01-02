"""Local tests use declarative synthetic parameters; no external model needed."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from scipy.io import wavfile
import experimental_adapter as adapter

class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.arrays = {k:np.zeros(d).tolist() for k,d in adapter.SHAPES.items()}
        for k in ('trajectory_scale','frame_scale'):
            self.arrays[k] = np.ones(adapter.SHAPES[k]).tolist()
        self.arrays.update(ratio=1.2,cutoff=85)
        self.profile = self.root/'profile.json'

    def save(self):
        self.profile.write_text(json.dumps(dict(schema='trajectory-kernel-v1', arrays=self.arrays)))

    def test_invalid(self):
        for key,value in [('frame_bias',[0]*51),('trajectory_scale',[0]*157),('ratio',3),
                          ('pooled',[True]+[1]*51),('kernel_bias',[float('nan')]*52)]:
            with self.subTest(key=key):
                old=self.arrays[key]; self.arrays[key]=value; self.save()
                with self.assertRaises(ValueError): adapter.load(self.profile)
                self.arrays[key]=old

    def test_invalid_wav(self):
        self.save(); src=self.root/'src.wav'; out=self.root/'out.wav'
        wavfile.write(src,8000,np.ones(1000,dtype=np.int16))
        with self.assertRaises(ValueError): adapter.render(src,self.profile,out)
        self.assertFalse(out.exists())

    def test_render_and_preserve(self):
        self.save(); src=self.root/'src.wav'; out=self.root/'out.wav'
        wavfile.write(src,16000,(10000*np.sin(2*np.pi*150*np.arange(16000)/16000)).astype(np.int16))
        adapter.render(src,self.profile,out)
        rate,y=wavfile.read(out)
        self.assertEqual((rate,y.shape,y.dtype),(16000,(16000,),np.int16))
        raw = wavfile.read(src)[1].astype('<i2').tobytes()
        self.assertEqual(adapter.render_source_pcm(raw, self.profile.read_bytes()),
                         y.astype('<i2').tobytes())
        before=out.read_bytes()
        with self.assertRaises(FileExistsError): adapter.render(src,self.profile,out)
        self.assertEqual(before,out.read_bytes())

    def test_source_pcm_legacy_quantization(self):
        self.save()
        profile = self.profile.read_bytes()
        pcm = np.tile(np.array([-32768, -123, 0, 32767], dtype='<i2'), 160)
        raw = pcm.tobytes()
        synthetic = np.linspace(-.73, .19, pcm.size)
        expected = np.rint(30000*synthetic/np.max(np.abs(synthetic))).astype('<i2')
        src, out = self.root/'src.wav', self.root/'out.wav'
        wavfile.write(src, 16000, pcm)
        with patch.object(adapter.trajectory, 'convert', return_value={'kernel': synthetic}) as convert:
            result = adapter.render_source_pcm(raw, profile)
            self.assertIs(type(result), bytes)
            self.assertEqual(result, expected.tobytes())
            source_arg, model_arg = convert.call_args.args
            np.testing.assert_array_equal(source_arg, pcm.astype(float)/32768)
            self.assertEqual(set(model_arg), set(adapter.SHAPES))
            adapter.render(src, self.profile, out)
            np.testing.assert_array_equal(wavfile.read(out)[1], expected)
            self.assertEqual(convert.call_count, 2)

    def test_source_pcm_rejects_invalid_inputs_before_conversion(self):
        self.save()
        profile = self.profile.read_bytes()
        raw = b'\x01\x00'*640
        bad_pcm = [bytearray(raw), memoryview(raw), raw[:-2], raw+b'\x00',
                   b'\x00'*1280, b'\x01\x00'*480001]
        bad_profile = [bytearray(profile), memoryview(profile), str(self.profile),
                       b'', b'x'*8_000_001, b'\xff', b'{"schema":1,"schema":1}',
                       b'{"schema":"trajectory-kernel-v1","arrays":{"ratio":NaN}}',
                       json.dumps({'profile': json.loads(profile)}).encode()]
        self.arrays['ratio'] = True
        self.save()
        bad_profile.append(self.profile.read_bytes())
        with patch.object(adapter.trajectory, 'convert', side_effect=AssertionError('unexpected DSP')) as convert:
            for i, invalid in enumerate(bad_pcm):
                with self.subTest(kind='pcm', case=i), self.assertRaises(ValueError):
                    adapter.render_source_pcm(invalid, profile)
            for i, invalid in enumerate(bad_profile):
                with self.subTest(kind='profile', case=i), self.assertRaises(ValueError):
                    adapter.render_source_pcm(raw, invalid)
            convert.assert_not_called()

    def test_source_pcm_maximum_and_invalid_conversion(self):
        self.save()
        profile = self.profile.read_bytes()
        raw = b'\x01\x00'*640
        max_pcm = b'\x01\x00'*480000
        with patch.object(adapter.trajectory, 'convert',
                          return_value={'kernel': np.ones(480000)}) as convert:
            self.assertEqual(adapter.render_source_pcm(max_pcm, profile), (30000).to_bytes(2, 'little', signed=True)*480000)
            convert.assert_called_once()
        for i, output in enumerate([np.ones(639), np.ones((640, 1)), np.zeros(640),
                                   np.full(640, np.nan), np.full(640, np.inf),
                                   np.full(640, np.finfo(float).max)]):
            with self.subTest(case=i), patch.object(adapter.trajectory, 'convert',
                    return_value={'kernel': output}), self.assertRaises(ValueError):
                adapter.render_source_pcm(raw, profile)

    def test_pitch_control_matches_legacy_pitch_both_directions(self):
        # Stationary synthetic harmonics, not speech, training data or a listening test.
        t = np.arange(16000)/16000
        source = np.rint(8000*np.sin(2*np.pi*150*t) +
                         5000*np.sin(2*np.pi*1200*t) +
                         2500*np.sin(2*np.pi*2400*t)).astype('<i2')
        raw = source.tobytes()
        self.arrays['kernel_bias'] = np.linspace(-6, 6, 52).tolist()

        def quantize(y):
            return np.rint(30000*y/np.max(np.abs(y))).astype('<i2').tobytes()

        for ratio in (1.2, .8):
            with self.subTest(ratio=ratio):
                self.arrays['ratio'] = ratio
                self.save()
                profile = self.profile.read_bytes()
                # Historical source-only carrier, computed by the actual full mapper.
                variants = adapter.trajectory.convert(source.astype(float)/32768,
                                                      adapter.load(self.profile))
                expected = quantize(variants['pitch'])
                self.assertNotEqual(expected, quantize(variants['kernel']))
                with patch.object(adapter.trajectory, 'convert',
                                  side_effect=AssertionError('learned mapper called by control')):
                    actual = adapter.render_pitch_control_pcm(raw, profile)
                self.assertIs(type(actual), bytes)
                self.assertEqual(len(actual), len(raw))
                self.assertEqual(actual, expected)
                self.assertEqual(adapter.render_source_pcm(raw, profile), quantize(variants['kernel']))

    def test_actual_callbacks_compose_in_matched_diagnostic(self):
        # Keep the dependency-light Windows/source-only fixture. It exercises
        # the same mapper variants with a known same-time correspondence.
        names = ("envelope_db", "delta_db")
        acoustic = adapter.trajectory.acoustic

        def wave(raw):
            return np.frombuffer(raw, dtype="<i2").astype(float)/32768

        def acoustic_scores(source, rendered, target):
            # Same two envelope/adjacent-error formulas as trajectory_study,
            # but an intentionally known same-time frame correspondence. Do
            # not import that corpus runner or claim its alignment equivalence.
            s = acoustic.features(wave(source), 16000)
            out = acoustic.features(wave(rendered), 16000)[0]
            ref = acoustic.features(wave(target), 16000)[0]
            self.assertEqual(out.shape, ref.shape)
            active = s[2] > .035*s[2].max()
            adjacent = active[1:] & active[:-1]
            self.assertTrue(active.any() and adjacent.any())
            delta = np.diff(out, axis=0) - np.diff(ref, axis=0)
            return {"envelope_db": float(np.abs(out-ref)[active].mean()),
                    "delta_db": float(np.abs(delta)[adjacent].mean())}

        self._check_matched_callbacks(names, acoustic_scores)

    def test_actual_historical_scorer_composes_in_matched_diagnostic(self):
        # The Linux research job installs the existing pinned WORLD extra;
        # Windows profile smoke intentionally exercises source-only callbacks.
        import importlib.util
        import sys
        if sys.platform == "win32" and importlib.util.find_spec("pyworld") is None:
            self.skipTest("WORLD extra not installed in Windows profile smoke")
        from diagnostic_scorer import METRICS, score_pair

        self._check_matched_callbacks(METRICS, score_pair)

    def _check_matched_callbacks(self, names, score_pair):
        # Bounded synthetic-only composition: stationary non-speech harmonics,
        # declarative spectral parameters, no recordings or trained voice identity.
        # Full 72/48 panel policy behavior is tested separately with test doubles.
        from statistics import fmean
        from unittest.mock import Mock, call
        import prospective_diagnostic as diagnostic

        t = np.arange(11200)/16000
        self.arrays["kernel_bias"] = np.linspace(-6, 6, 52).tolist()

        def pcm(f0, phase, weights):
            envelope = .9 + .1*np.cos(2*np.pi*2*t + phase)
            samples = envelope * sum(w*np.sin(2*np.pi*f0*h*t + phase)
                                     for w, h in zip(weights, (1, 8, 16)))
            return np.rint(samples).astype("<i2").tobytes()

        def waveform(raw):
            return np.frombuffer(raw, dtype="<i2").astype(float)/32768

        def quantize(y):
            return np.rint(30000*y/np.max(np.abs(y))).astype("<i2").tobytes()

        original_sizes = dict(diagnostic.SIZES)
        for direction, ratio, start in (("deep-to-bright", 1.2, 150),
                                         ("bright-to-deep", .8, 210)):
            with self.subTest(direction=direction):
                self.arrays["ratio"] = ratio
                self.arrays["cutoff"] = 85 if ratio > 1 else 44
                profile = json.dumps(dict(schema="trajectory-kernel-v1",
                                          arrays=self.arrays)).encode()
                digest = diagnostic.digest
                policies = dict(version="matched-diagnostic-policy-v2",
                                direction=direction, profile_sha256=digest(profile),
                                metrics=list(names),
                                implementations={r: digest(("fixture:"+r).encode())
                                                 for r in ("candidate", "control", "scorer")})
                panels = {}
                for phase, offsets in (("diagnostic", (0, 11)), ("final", (23,))):
                    pairs = tuple((digest(f"fixture:{direction}:{phase}:{i}".encode()),
                                   pcm(start+i, .1+i/100, (8000, 5000, 2500)),
                                   pcm((start+i)*ratio, .5+i/100, (7000, 2400, 5000)))
                                  for i in offsets)
                    panels[phase] = pairs
                    inventory = [dict(entry_sha256=e, source_pcm_sha256=digest(s),
                                      target_pcm_sha256=digest(z)) for e, s, z in pairs]
                    split = dict(receipt_sha256=digest((phase+":receipt").encode()),
                                 reserved_manifest_sha256=digest((phase+":manifest").encode()),
                                 reserved_inventory=inventory)
                    split["reserved_snapshot_sha256"] = diagnostic.inventory_commitment(
                        split["reserved_manifest_sha256"], inventory)
                    policies[phase] = split
                split = policies["diagnostic"]
                pairs = panels["diagnostic"]
                report = dict(version="paired-preflight-v2",
                              profile_sha256=policies["profile_sha256"],
                              direction=direction, reserved_pairs=len(pairs),
                              verified="local snapshots only; no evaluation", **split)
                loader = Mock(return_value=(report, profile, pairs))

                # Compute direct legacy variants independently of the v2 entry
                # point; both actual immutable-byte callbacks must match.
                model = adapter.validate(adapter.decode_doc(profile))
                expected = []
                expected_scores = []
                for _, source, target in pairs:
                    variants = adapter.trajectory.convert(waveform(source), model)
                    a, b = (quantize(variants[k]) for k in ("kernel", "pitch"))
                    self.assertNotEqual(a, b)
                    expected.append((a, b))
                    expected_scores.append((score_pair(source, a, target),
                                            score_pair(source, b, target)))
                expected_calls = [call(tuple(names), score_pair, source, output, target)
                                  for (_, source, target), outputs in zip(pairs, expected)
                                  for output in outputs]

                commitments = policies["implementations"]
                registry = {commitments["candidate"]: adapter.render_source_pcm,
                            commitments["control"]: adapter.render_pitch_control_pcm,
                            commitments["scorer"]: score_pair}
                raw = json.dumps(policies).encode()
                # Small panels only in this integration fixture; no production
                # count or evaluation policy change.
                with patch.dict(diagnostic.SIZES, {"diagnostic": 2, "final": 1}, clear=True), \
                     patch.object(diagnostic, "_checked_scores",
                                  wraps=diagnostic._checked_scores) as checked:
                    result = diagnostic.run_matched_diagnostic(
                        "diagnostic", raw, digest(raw), loader, registry)
                self.assertEqual(diagnostic.SIZES, original_sizes)
                self.assertEqual(checked.call_args_list, expected_calls)
                loader.assert_called_once_with(split["receipt_sha256"],
                                               split["reserved_snapshot_sha256"],
                                               split["reserved_manifest_sha256"])
                self.assertEqual(result["direction"], direction)
                self.assertEqual(result["policy_sha256"], digest(raw))
                self.assertEqual(result["profile_sha256"], digest(profile))
                self.assertEqual(result["snapshot_sha256"], split["reserved_snapshot_sha256"])
                self.assertEqual(result["receipt_sha256"], split["receipt_sha256"])
                self.assertEqual(result["diagnostic_pairs"], 2)
                self.assertFalse(result["authorization"])
                self.assertEqual(result["implementations"], commitments)
                self.assertEqual(result["metric_means"], {
                    "candidate": {n: fmean(a[n] for a, b in expected_scores) for n in names},
                    "control": {n: fmean(b[n] for a, b in expected_scores) for n in names},
                    "candidate_minus_control": {
                        n: fmean(a[n]-b[n] for a, b in expected_scores) for n in names}})

    def test_pitch_control_reuses_input_and_output_guards(self):
        self.save()
        profile = self.profile.read_bytes()
        raw = b'\x01\x00' * 640
        with patch.object(adapter.trajectory, 'carrier',
                          side_effect=AssertionError('unexpected DSP')) as carrier:
            for bad_pcm, bad_profile in ((bytearray(raw), profile), (raw[:-2], profile),
                                         (bytes(len(raw)), profile), (raw, b'{}'),
                                         (raw, bytearray(profile)), (raw, self.profile)):
                with self.subTest(pcm_type=type(bad_pcm), profile_type=type(bad_profile)), self.assertRaises(ValueError):
                    adapter.render_pitch_control_pcm(bad_pcm, bad_profile)
            carrier.assert_not_called()
        for invalid in (np.full(640,np.nan), np.ones(639), np.zeros(640)):
            with patch.object(adapter.trajectory, 'carrier', return_value=invalid), self.assertRaises(ValueError):
                adapter.render_pitch_control_pcm(raw, profile)

    def test_declared_pause_controls_and_bounds(self):
        from pause_diagnostic import measure_declared_pause as measure

        start, stop = 1000, 2000
        source = np.full(3000, 1000, dtype="<i2")
        source[start:stop] = 0
        raw = source.tobytes()
        def report(render, a=start, b=stop):
            return measure(raw, render.tobytes(), a, b)
        clean = {"samples": 360, "peak_pcm16": 0, "rms_pcm16": 0.0}
        self.assertEqual(report(source), clean)
        render = source.copy()
        # Both discarded guard boundaries lie strictly outside the measurement.
        render[start+319], render[stop-320] = -32768, 32767
        self.assertEqual(report(render), clean)
        render[start+320:stop-320] = np.tile([120, -120], 180)
        self.assertEqual(report(render), dict(clean, peak_pcm16=120, rms_pcm16=120.0))
        render[start+320:stop-320] = 0
        render[stop-321] = -32768
        click = report(render)
        self.assertEqual(click["peak_pcm16"], 32768)
        self.assertAlmostEqual(click["rms_pcm16"], 32768/np.sqrt(360))
        np.testing.assert_array_equal(render[:start], source[:start])
        np.testing.assert_array_equal(render[stop:], source[stop:])
        self.assertEqual(raw, source.tobytes())

        tiny = np.ones(1281, dtype="<i2")
        tiny[320:961] = 0
        self.assertEqual(measure(tiny.tobytes(), tiny.tobytes(), 320, 961)["samples"], 1)
        for a, b in [(0, stop), (start, len(source)), (start, start+640),
                     (start, start-1), (True, stop), (start, 2000.0)]:
            with self.subTest(bounds=(a,b)), self.assertRaises(ValueError):
                measure(raw, raw, a, b)
        for bad in [bytearray(raw), memoryview(raw), raw[:-1], b"", bytes(960002)]:
            with self.assertRaises(ValueError): measure(bad, raw, start, stop)
            with self.assertRaises(ValueError): measure(raw, bad, start, stop)
        for invalid_slice, value in [(slice(start+1, start+2), 1),
                                     (slice(start-320, start), 0), (slice(stop, stop+320), 0)]:
            bad = source.copy()
            bad[invalid_slice] = value
            with self.assertRaises(ValueError):
                measure(bad.tobytes(), raw, start, stop)

    def test_real_callbacks_measure_declared_synthetic_pause(self):
        from pause_diagnostic import measure_declared_pause as measure

        # Fixed, held-back test seeds, never fit/tuned: non-speech pulse-like
        # bursts plus noise. No recordings, speaker labels or perceptual claims.
        t = np.arange(16000)/16000
        self.arrays["kernel_bias"] = np.linspace(-6, 6, 52).tolist()
        a, b = 6000, 10000
        for ratio, seeds in ((1.2, (46301, 46309)), (.8, (46327, 46337))):
            self.arrays.update(ratio=ratio, cutoff=85 if ratio > 1 else 44)
            profile = json.dumps(dict(schema="trajectory-kernel-v1", arrays=self.arrays)).encode()
            for seed in seeds:
                rng = np.random.default_rng(seed)
                f = rng.uniform(130, 165) if ratio > 1 else rng.uniform(200, 235)
                burst = (7200*np.sin(2*np.pi*f*t)
                         + 1800*np.sin(2*np.pi*7*f*t) + rng.uniform(-500, 500, len(t)))
                src = np.rint(burst).astype("<i2")
                src[a:b] = 0
                raw = src.tobytes()
                for renderer in (adapter.render_source_pcm, adapter.render_pitch_control_pcm):
                    with self.subTest(ratio=ratio, seed=seed, renderer=renderer.__name__):
                        out = renderer(raw, profile)
                        m = measure(raw, out, a, b)
                        signal = np.frombuffer(out, dtype="<i2")
                        self.assertTrue(signal[:a].any() and signal[b:].any())
                        x = signal[a+320:b-320].tolist()
                        self.assertEqual(m["samples"], len(x))
                        self.assertEqual(m["peak_pcm16"], max(abs(v) for v in x))
                        self.assertAlmostEqual(m["rms_pcm16"], (sum(v*v for v in x)/len(x))**.5)
                        self.assertEqual(raw, src.tobytes())
                        print(f"synthetic-pause ratio={ratio} seed={seed} {renderer.__name__}: "
                              f"peak={m['peak_pcm16']} rms={m['rms_pcm16']:.4f} PCM16 units")

    def test_synthetic_pause_localize_renderer_stages(self):
        from pause_diagnostic import measure_declared_pause as measure

        # Fresh held-back nonspeech fixtures, independent of the pause probe.
        # Observe the real callbacks without substituting any DSP output.
        traj = adapter.trajectory
        real_call, real_filter = traj.call, traj.signal.sosfiltfilt
        real_carrier, real_convert = traj.carrier, traj.convert
        a, b = 5600, 10400
        t = np.arange(16000)/16000
        interior = slice(a+320, b-320)

        def float_stats(x):
            self.assertEqual(x.shape, t.shape)
            self.assertTrue(np.isfinite(x).all())
            w = x[interior]
            return np.max(np.abs(w)), np.sqrt(np.mean(w*w))

        self.arrays["kernel_bias"] = np.linspace(-6, 6, 52).tolist()
        for ratio, seed in ((1.2, 58121), (1.2, 58129), (.8, 58147), (.8, 58153)):
            rng = np.random.default_rng(seed)
            f = rng.uniform(130, 165) if ratio > 1 else rng.uniform(200, 235)
            burst = (6200*np.sin(2*np.pi*f*t) + 1900*np.sin(2*np.pi*5*f*t)
                     + rng.uniform(-450, 450, len(t)))
            source = np.rint(burst).astype("<i2")
            source[a:b] = 0
            raw = source.tobytes()
            self.arrays.update(ratio=ratio, cutoff=85 if ratio > 1 else 44)
            profile = json.dumps(dict(schema="trajectory-kernel-v1", arrays=self.arrays)).encode()
            for renderer in (adapter.render_source_pcm, adapter.render_pitch_control_pcm):
                with self.subTest(ratio=ratio, seed=seed, renderer=renderer.__name__):
                    seen = {}

                    def capture_call(*args, **kwargs):
                        result = real_call(*args, **kwargs)
                        if args[1] == "Get resynthesis (overlap-add)":
                            self.assertNotIn("psola", seen)
                            self.assertEqual(result.sampling_frequency, 16000)
                            seen["psola"] = result.values[0].copy()
                        return result

                    def capture_filter(sos, x, *args, **kwargs):
                        self.assertNotIn("highpass", seen)
                        np.testing.assert_array_equal(x, seen["psola"])
                        result = real_filter(sos, x, *args, **kwargs)
                        seen["highpass"] = result.copy()
                        return result

                    def capture_carrier(x, *args, **kwargs):
                        self.assertNotIn("source", seen)
                        seen["source"] = x.copy()
                        result = real_carrier(x, *args, **kwargs)
                        np.testing.assert_array_equal(result, seen["highpass"])
                        return result

                    def capture_convert(x, *args, **kwargs):
                        result = real_convert(x, *args, **kwargs)
                        np.testing.assert_array_equal(result["pitch"], seen["highpass"])
                        seen["kernel"] = result["kernel"].copy()
                        return result

                    with patch.object(traj, "call", side_effect=capture_call), \
                         patch.object(traj.signal, "sosfiltfilt", side_effect=capture_filter), \
                         patch.object(traj, "carrier", side_effect=capture_carrier), \
                         patch.object(traj, "convert", side_effect=capture_convert), \
                         patch.object(traj.signal, "resample_poly", wraps=traj.signal.resample_poly) as resample:
                        out = renderer(raw, profile)
                    resample.assert_not_called()
                    # Exact output equivalence to the uninstrumented callback.
                    self.assertEqual(out, renderer(raw, profile))
                    self.assertEqual(raw, source.tobytes())
                    np.testing.assert_array_equal(seen["source"], source.astype(float)/32768)
                    final_float = seen.get("kernel", seen["highpass"])
                    gain = 30000/np.max(np.abs(final_float))
                    scaled = 30000*final_float/np.max(np.abs(final_float))
                    seen["scaled"] = scaled
                    expected = np.rint(scaled).astype("<i2").tobytes()
                    self.assertEqual(out, expected)
                    self.assertLessEqual(np.max(np.abs(np.frombuffer(out,dtype="<i2")-scaled)), .5)
                    self.assertEqual(float_stats(seen["source"]), (0.0, 0.0))
                    self.assertEqual("kernel" in seen, renderer is adapter.render_source_pcm)
                    m = measure(raw, out, a, b)
                    reports = []
                    for name, samples in seen.items():
                        peak, rms = float_stats(samples)
                        # Raw floating-point stages are expressed in input
                        # PCM units; 'scaled' is already in output PCM units.
                        factor = 1 if name == "scaled" else 32768
                        reports.append(f"{name}={peak*factor:.9g}/{rms*factor:.9g}")
                    print(f"pause-stages seed={seed} ratio={ratio} {renderer.__name__} "
                          + " ".join(reports) + f" gain={gain/32768:.9g}"
                          + f" quantized={m['peak_pcm16']}/{m['rms_pcm16']:.9g}")

    def test_controlled_pause_offset_and_explicit_taper(self):
        from pause_diagnostic import measure_declared_pause as measure

        # Deliberate test-only attenuation: exact declared digital silence,
        # not an automatic detector or a production renderer. Keep 20-ms
        # guards unchanged; taper a further 20 ms into the guarded interior.
        def taper(raw, out, a, b):
            measure(raw, out, a, b)
            if b-a <= 1280:
                raise ValueError("pause too short for guarded tapers")
            y = np.frombuffer(out, dtype="<i2").astype(np.int64)
            start, stop = a+320, b-320
            w = np.ones(y.size)
            edge = .5*(1+np.cos(np.linspace(0, np.pi, 320)))
            w[start:start+320] = edge
            w[start+320:stop-320] = 0
            w[stop-320:stop] = edge[::-1]
            changed = np.rint(y*w).astype("<i2")
            np.testing.assert_array_equal(changed[:start], y[:start])
            np.testing.assert_array_equal(changed[stop:], y[stop:])
            self.assertFalse(changed[start+320:stop-320].any())
            self.assertTrue(np.all(np.abs(changed.astype(np.int64)) <= np.abs(y)))
            # The first difference contains the original attenuated first
            # difference, a bounded window slope term, and rounding <=1 LSB.
            d = np.diff(changed.astype(np.int64)).astype(float)
            residual = d - w[1:]*np.diff(y)
            self.assertTrue(np.all(np.abs(residual) <=
                                   np.abs(np.diff(w)*y[:-1])+1+1e-9))
            self.assertEqual(d[start-1], y[start]-y[start-1])
            self.assertEqual(d[stop-1], y[stop]-y[stop-1])
            return changed.tobytes()

        traj = adapter.trajectory
        real_call = traj.call
        a, b = 5600, 10400
        t = np.arange(16000)/16000
        active = np.ones(t.size, dtype=bool)
        active[a:b] = False
        self.arrays["kernel_bias"] = np.linspace(-6, 6, 52).tolist()
        for ratio, seed in ((1.2, 60101), (1.2, 60119), (.8, 60137), (.8, 60161)):
            rng = np.random.default_rng(seed)
            f = rng.uniform(130, 165) if ratio > 1 else rng.uniform(200, 235)
            burst = np.rint(6200*np.sin(2*np.pi*f*t)+1900*np.sin(2*np.pi*5*f*t)
                            + rng.uniform(-450, 450, len(t))).astype(np.int64)
            burst[a:b] = 0
            # Construct the exact zero-mean control, then change active
            # samples only by a known signed DC offset; keep the pause zero.
            quotient, remainder = divmod(int(burst.sum()), int(active.sum()))
            burst[active] -= quotient
            burst[np.flatnonzero(active)[:remainder]] -= 1
            self.assertEqual(burst.sum(), 0)
            self.arrays.update(ratio=ratio, cutoff=85 if ratio > 1 else 44)
            profile = json.dumps(dict(schema="trajectory-kernel-v1", arrays=self.arrays)).encode()
            for offset in (-256, 0, 256):
                source = burst.copy()
                source[active] += offset
                self.assertEqual(source.sum(), offset*active.sum())
                self.assertLess(np.abs(source).max(), 32768)
                raw = source.astype("<i2").tobytes()
                for renderer in (adapter.render_source_pcm, adapter.render_pitch_control_pcm):
                    with self.subTest(ratio=ratio, seed=seed, offset=offset, renderer=renderer.__name__):
                        seen = []
                        def capture_call(*args, **kwargs):
                            result = real_call(*args, **kwargs)
                            if args[1] == "Get resynthesis (overlap-add)":
                                self.assertEqual(result.sampling_frequency, 16000)
                                self.assertEqual(result.values.shape, (1, len(t)))
                                seen.append(result.values[0,a+320:b-320].copy()*32768)
                            return result
                        with patch.object(traj, "call", side_effect=capture_call):
                            out = renderer(raw, profile)
                        self.assertEqual(len(seen), 1)
                        self.assertTrue(np.isfinite(seen[0]).all())
                        y = seen[0]
                        mean, spread = np.mean(y), np.ptp(y)
                        changed = taper(raw, out, a, b)
                        before, after = measure(raw,out,a,b), measure(raw,changed,a,b)
                        self.assertLessEqual(after["peak_pcm16"],before["peak_pcm16"])
                        self.assertLessEqual(after["rms_pcm16"],before["rms_pcm16"])
                        self.assertEqual(raw,source.astype("<i2").tobytes())
                        print(f"pause-offset ratio={ratio} seed={seed} offset={offset} "
                              f"{renderer.__name__} srcmean={source.mean():.9g} "
                              f"psola_mean={mean:.9g} psola_range={spread:.9g} "
                              f"before={before['peak_pcm16']}/{before['rms_pcm16']:.6g} "
                              f"after={after['peak_pcm16']}/{after['rms_pcm16']:.6g}")
            quiet = burst.copy()
            quiet[a:b] = 1
            with self.assertRaises(ValueError):
                taper(quiet.astype("<i2").tobytes(),raw,a,b)
            # Short declared internal pause is not enough for this taper.
            short = burst.copy()
            short[b-3600:b] = 1
            with self.assertRaises(ValueError):
                taper(short.astype("<i2").tobytes(),raw,a,b-3600)

    def test_cli_both_directions(self):
        import subprocess, sys
        cli = str(Path(__file__).with_name("profile_cli.py"))
        src = self.root/"source.wav"
        wavfile.write(src,16000,(10000*np.sin(2*np.pi*150*np.arange(16000)/16000)).astype(np.int16))
        for direction,ratio,other in [("deep-to-bright",1.2,"bright-to-deep"),("bright-to-deep",.8,"deep-to-bright")]:
            self.arrays["ratio"]=ratio
            self.save()
            env=self.root/(direction+".json")
            out=self.root/(direction+".wav")
            enroll = [sys.executable, cli, "import", self.profile, env, "--authorized",
                      "--direction", direction, "--provenance", "synthetic"]
            subprocess.run(enroll, check=True)
            imported = env.read_bytes()
            self.assertNotEqual(subprocess.run(enroll, capture_output=True).returncode, 0)
            self.assertEqual(env.read_bytes(), imported)
            cmd=[sys.executable,cli,"render",env,out,"--source",src,"--direction"]
            self.assertNotEqual(subprocess.run(cmd+[other],capture_output=True).returncode,0)
            self.assertFalse(out.exists())
            subprocess.run(cmd+[direction],check=True)
            rate, y = wavfile.read(out)
            self.assertEqual((rate, y.shape, y.dtype), (16000, (16000,), np.int16))
            self.assertTrue(y.any())
            rendered = out.read_bytes()
            self.assertNotEqual(subprocess.run(cmd+[direction], capture_output=True).returncode, 0)
            self.assertEqual(out.read_bytes(), rendered)
            doc=json.loads(env.read_text());doc["authorization"]=False;env.write_text(json.dumps(doc))
            cmd[4]=self.root/"bad.wav"
            self.assertNotEqual(subprocess.run(cmd+[direction],capture_output=True).returncode,0)
            self.assertFalse(cmd[4].exists())
