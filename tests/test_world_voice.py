import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
from world_voice import WorldProfile, transform_parameters, render_world, process_world_wav


class ParameterTests(unittest.TestCase):
    def test_independent_controls_and_unvoiced_preservation(self):
        f0 = np.array([100., 0., 120., 140.])
        sp = np.ones((4, 513))
        ap = np.full_like(sp, .1)
        sp[:, 40] = 10
        p = WorldProfile("female", target_pitch_hz=180, formant_scale=1.2, breathiness=.1)
        f, s, a = transform_parameters(f0, sp, ap, 24000, p)
        self.assertAlmostEqual(np.median(f[f > 0]), 180)
        self.assertEqual(f[1], 0)
        self.assertGreater(np.argmax(s[0]), np.argmax(sp[0]))
        self.assertGreater(a[0, -1], ap[0, -1])
        np.testing.assert_array_equal(s[1], sp[1])
        np.testing.assert_array_equal(a[1], ap[1])
        np.testing.assert_array_equal(f0, [100., 0., 120., 140.])
        self.assertEqual(sp[0, 40], 10)
        self.assertEqual(ap[0, -1], .1)

    def test_invalid_parameters(self):
        for kwargs in ({"formant_scale": 0}, {"target_pitch_hz": 500},
                       {"breathiness": float("nan")},
                       {"target_pitch_hz": 180, "pitch_semitones": 3}):
            with self.assertRaises(ValueError):
                WorldProfile("invalid", **kwargs)

    def test_neutral_parameters(self):
        f0 = np.array([100., 0., 120.])
        sp = np.ones((3, 513))
        ap = np.full_like(sp, .2)
        actual = transform_parameters(f0, sp, ap, 24000, WorldProfile("neutral"))
        for got, expected in zip(actual, (f0, sp, ap)):
            np.testing.assert_allclose(got, expected)

    def test_silent_audio(self):
        x = np.zeros(24000)
        np.testing.assert_array_equal(render_world(x, 24000, WorldProfile("silent")), x)


@unittest.skipUnless(importlib.util.find_spec("pyworld"), "WORLD not installed")
class RealEngineTests(unittest.TestCase):
    def test_real_world_wav_roundtrip(self):
        from scipy.io import wavfile
        rate = 24000
        t = np.arange(rate) / rate
        x = sum(np.sin(2 * np.pi * 120 * k * t) / k for k in range(1, 8)) * .1
        x *= np.sin(np.pi * t) ** 2
        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / "input.wav"
            destination = Path(root) / "output.wav"
            wavfile.write(source, rate, (x * 32767).astype(np.int16))
            before = source.read_bytes()
            process_world_wav(source, destination, WorldProfile("test", target_pitch_hz=180, formant_scale=1.18))
            actual_rate, y = wavfile.read(destination)
            self.assertEqual(actual_rate, rate)
            self.assertEqual(y.shape, x.shape)
            self.assertGreater(np.max(np.abs(y.astype(np.float64))), 100)
            self.assertEqual(source.read_bytes(), before)
            with self.assertRaises(FileExistsError):
                process_world_wav(source, destination, WorldProfile("test"))


class RefinementTests(unittest.TestCase):
    def test_pitch_octave_spike_and_unvoiced_gap(self):
        from world_refinement import stabilize_pitch
        raw = np.r_[np.linspace(100., 120., 31), 0., 0., np.linspace(125., 140., 31)]
        raw[15] *= 2
        result = stabilize_pitch(raw, raw)
        self.assertLess(abs(result[15] - 110), 5)
        self.assertEqual(result[31], 0)
        self.assertEqual(result[32], 0)
        self.assertGreater(result[-1] - result[0], 25)
        self.assertEqual(raw[15], 220)

    def test_missed_voicing_does_not_restore_deep_fundamental(self):
        from world_refinement import preserve_consonants
        rate = 24000
        t = np.arange(rate) / rate
        original = .4 * np.sin(2 * np.pi * 100 * t)
        converted = .3 * np.sin(2 * np.pi * 200 * t)
        times = np.arange(201) * .005
        f0 = np.zeros(len(times))
        f0[:20] = 100
        y = preserve_consonants(original, converted, rate, times, f0)
        np.testing.assert_allclose(y, converted, atol=1e-6)

    def test_high_band_preservation_only_in_unvoiced_region(self):
        from world_refinement import preserve_consonants
        rate = 24000
        t = np.arange(rate) / rate
        original = .4 * np.sin(2 * np.pi * 6000 * t)
        converted = np.zeros_like(t)
        times = np.arange(201) * .005
        f0 = np.zeros(len(times))
        f0[:50] = 100
        y = preserve_consonants(original, converted, rate, times, f0)
        self.assertLess(np.max(np.abs(y[:rate // 5])), 1e-8)
        self.assertGreater(np.max(np.abs(y[rate // 2:])), .2)


@unittest.skipUnless(importlib.util.find_spec("pyworld"), "WORLD not installed")
class StabilizedEngineTests(unittest.TestCase):
    def test_stabilized_synthesis_is_finite_and_preserves_length(self):
        rate = 24000
        t = np.arange(rate) / rate
        x = .15 * np.sin(2 * np.pi * 110 * t) + .08 * np.sin(2 * np.pi * 220 * t)
        x *= np.sin(np.pi * t) ** 2
        y = render_world(x, rate, WorldProfile("stable", target_pitch_hz=185,
                                              formant_scale=1.24, stabilized=True))
        self.assertEqual(y.shape, x.shape)
        self.assertTrue(np.isfinite(y).all())
        self.assertGreater(np.max(np.abs(y)), .1)
