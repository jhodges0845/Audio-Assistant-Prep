"""Small DSP invariants. Synthetic tests do not establish speaker identity."""

import unittest
import numpy as np
from highband_gate import FS, correct, observations


class GateTests(unittest.TestCase):
    def setUp(self):
        t = np.arange(16007) / FS
        self.x = 0.14 * np.sin(2 * np.pi * 130 * t) + 0.02 * np.sin(
            2 * np.pi * 4550 * t
        )
        n = observations(self.x)[0].shape[1]
        self.m = dict(
            mean=np.zeros(n),
            scale=np.ones(n),
            coef=np.zeros(n),
            bias=0.0,
            voiced_db=0.0,
        )

    def test_zero_change_and_odd_length(self):
        for mode in ("voiced", "fricative", "both"):
            np.testing.assert_allclose(
                correct(self.x, self.m, mode), self.x, atol=1e-10
            )

    def test_low_band_preserved_while_voiced_upper_changes(self):
        self.m["voiced_db"] = 3
        y = correct(self.x, self.m, "voiced")
        t = np.arange(len(y)) / FS
        use = slice(1600, -1600)

        def amp(y, f):
            return abs(np.mean(y[use] * np.exp(-2j * np.pi * t[use] * f)))

        self.assertLess(abs(20 * np.log10(amp(y, 130) / amp(self.x, 130))), 0.01)
        self.assertGreater(20 * np.log10(amp(y, 4550) / amp(self.x, 4550)), 2.5)

    def test_silent_input_and_reference_free_gate(self):
        self.m.update(voiced_db=99.0, bias=-1e4)
        np.testing.assert_allclose(
            correct(np.zeros(FS), self.m, "both"), 0.0, atol=1e-12
        )
        with self.assertRaises(ValueError):
            correct(self.x, self.m, "target")


if __name__ == "__main__":
    unittest.main()
