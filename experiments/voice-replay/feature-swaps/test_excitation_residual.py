"""Offline invariants; small synthetic inputs do not establish quality."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from trajectory import FS, BANDS, features
from excitation_residual import contrast, inputs, render


class ExcitationTests(unittest.TestCase):
    def setUp(self):
        t = np.arange(16003) / FS
        self.y = 0.08 * np.sin(2 * np.pi * 125 * t) + 0.05 * np.sin(2 * np.pi * 625 * t)
        n = inputs(self.y, self.y)[0].shape[1]
        self.model = {}
        for prefix, dims in [("hr", 4), ("env", len(BANDS))]:
            self.model.update(
                {
                    prefix + "mean": np.zeros(n),
                    prefix + "scale": np.ones(n),
                    prefix + "coef": np.zeros((n, dims)),
                    prefix + "bias": np.zeros(dims),
                }
            )

    def test_neutral_roundtrip_odd_length(self):
        for mode in ("joint", "excitation", "envelope"):
            np.testing.assert_allclose(
                render(self.y, self.y, self.model, mode), self.y, atol=1e-10
            )

    def test_contrast_gate_and_silence(self):
        y = np.zeros(FS)
        ratio, voiced, comb, spec, f = contrast(y)
        self.assertFalse(voiced.any())
        self.assertTrue(np.isfinite(ratio).all())
        self.assertFalse(comb.any())
        self.model["hrbias"][:] = 1e4
        np.testing.assert_allclose(render(y, y, self.model, "joint"), y)

    def test_source_only_cli(self):
        # Sandbox contains only the source waveform and two numeric profiles.
        # No target or parallel transcript is passed by the inference CLI.
        prog = Path(__file__).resolve().with_name("excitation_residual.py")
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source = root / "input.wav"
            wavfile.write(source, FS, np.rint(32767 * self.y).astype(np.int16))
            model = {"ratio": 1.05, "cutoff": 85, "pooled": np.zeros(len(BANDS))}
            _, _, f, c = features(self.y, self.y)
            for variant, x in [("frame", f), ("trajectory", c)]:
                n = x.shape[1]
                model.update(
                    {
                        variant + "_mean": np.zeros(n),
                        variant + "_scale": np.ones(n),
                        variant + "_coef": np.zeros((n, len(BANDS))),
                        variant + "_bias": np.zeros(len(BANDS)),
                    }
                )
            model.update(
                centers=np.zeros((1, 26)),
                residual=np.zeros((1, len(BANDS))),
                projection=np.zeros((c.shape[1], 2)),
                phase=np.zeros(2),
                kernel_coef=np.zeros((2, len(BANDS))),
                kernel_bias=np.zeros(len(BANDS)),
            )
            np.savez(root / "kernel.npz", **model)
            np.savez(root / "res.npz", ratio=1.05, **self.model)
            cmd = [
                sys.executable,
                str(prog),
                "input.wav",
                "kernel.npz",
                "res.npz",
                "out.wav",
            ]
            subprocess.run(cmd, cwd=root, check=True, capture_output=True)
            sr, pcm = wavfile.read(root / "out.wav")
            self.assertEqual((sr, pcm.shape, pcm.dtype), (FS, self.y.shape, np.int16))
            self.assertGreater(pcm.std(), 0)
            before = (root / "out.wav").read_bytes()
            self.assertNotEqual(
                subprocess.run(cmd, cwd=root, capture_output=True).returncode, 0
            )
            self.assertEqual((root / "out.wav").read_bytes(), before)
            np.savez(root / "res.npz", ratio=0.55, **self.model)
            bad = subprocess.run(
                cmd[:-1] + ["wrong.wav"], cwd=root, capture_output=True
            )
            self.assertNotEqual(bad.returncode, 0)
            self.assertFalse((root / "wrong.wav").exists())


if __name__ == "__main__":
    unittest.main()
