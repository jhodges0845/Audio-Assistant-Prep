"""Small deterministic tests requiring only NumPy, SciPy and Praat."""

import unittest
import numpy as np
from trajectory import FS, BANDS, apply, carrier, features, membership, predict
from trajectory_balance import bands, inputs, correct


class TrajectoryTests(unittest.TestCase):
    def setUp(self):
        t = np.arange(FS) / FS
        self.y = 0.1 * np.sin(2 * np.pi * 125 * t) + 0.03 * np.sin(2 * np.pi * 500 * t)

    def test_carrier_preserves_duration_both_directions(self):
        for ratio, cutoff in ((1.8, 85), (0.55, 44)):
            v = carrier(self.y, ratio, cutoff)
            self.assertEqual(len(v), len(self.y))
            self.assertTrue(np.isfinite(v).all())
            self.assertGreater(v.std(), 0)

    def test_zero_correction_roundtrip(self):
        _, level, _, _ = features(self.y, self.y)
        v = apply(self.y, level, np.zeros((len(level), len(BANDS))))
        np.testing.assert_allclose(v, self.y, atol=1e-10)

    def test_gain_and_silence(self):
        y = np.r_[np.zeros(FS // 2), self.y, np.zeros(FS // 2)]
        _, level, _, _ = features(y, y)
        change = np.full((len(level), len(BANDS)), 1000.0)
        v = apply(y, level, change)
        self.assertEqual(len(v), len(y))
        self.assertTrue(np.isfinite(v).all())
        self.assertLess(abs(v[: FS // 4]).max(), 1e-8)

    def test_membership_is_stable(self):
        p = membership(
            np.array([[1000.0, 1000.0], [0.0, 0.0]]), np.array([[2.0, 3.0], [0.0, 0.0]])
        )
        np.testing.assert_allclose(p.sum(1), 1)
        self.assertTrue((p >= 0).all())

    def test_prediction_shapes(self):
        _, _, frame, context = features(self.y, self.y)
        model = {"pooled": np.zeros(len(BANDS))}
        for name, x in (("frame", frame), ("trajectory", context)):
            model.update(
                {
                    name + "_mean": np.zeros(x.shape[1]),
                    name + "_scale": np.ones(x.shape[1]),
                    name + "_coef": np.zeros((x.shape[1], len(BANDS))),
                    name + "_bias": np.zeros(len(BANDS)),
                }
            )
        model.update(
            centers=np.zeros((2, 26)),
            residual=np.zeros((2, len(BANDS))),
            projection=np.zeros((context.shape[1], 3)),
            phase=np.zeros(3),
            kernel_coef=np.zeros((3, len(BANDS))),
            kernel_bias=np.zeros(len(BANDS)),
        )
        for name in ("pooled", "frame", "trajectory", "kernel"):
            np.testing.assert_array_equal(
                predict(frame, context, model, name), np.zeros((len(frame), len(BANDS)))
            )

    def test_balance_zero_correction(self):
        _, x = inputs(self.y, self.y)
        m = dict(
            mean=np.zeros(x.shape[1]),
            scale=np.ones(x.shape[1]),
            coef=np.zeros((x.shape[1], 6)),
            bias=np.zeros(6),
        )
        np.testing.assert_allclose(correct(self.y, self.y, m), self.y, atol=1e-10)
        self.assertEqual(bands(self.y).shape, (len(x), 6))

    def test_invalid_carrier(self):
        for y in (np.zeros(100), np.zeros((800, 2)), np.full(800, np.nan)):
            with self.assertRaises(ValueError):
                carrier(y, 1.8, 85)


if __name__ == "__main__":
    unittest.main()
