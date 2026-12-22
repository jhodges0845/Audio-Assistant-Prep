"""Confirm source-only WAV equality in both directions with private fitted profiles."""

from pathlib import Path
import sys, subprocess, tempfile
import numpy as np
from scipy.io import wavfile
from highband_gate_study import s, holdout
from highband_gate import FS, base_render, residual_render, correct


def main():
    prog = Path(__file__).resolve().with_name("highband_gate.py")
    for k, db in enumerate((s.source, s.target)):
        y = s.wav(db[holdout[0]])
        with np.load(f"trajectory{k}.npz", allow_pickle=False) as km, np.load(
            f"excitation{k}.npz", allow_pickle=False
        ) as rm, np.load(f"highband{k}.npz", allow_pickle=False) as hm:
            v = correct(
                residual_render(y, base_render(y, km)[1], rm, "joint"), hm, "both"
            )
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            wavfile.write(p / "in.wav", FS, np.rint(y * 32768).astype("int16"))
            for n in ("trajectory", "excitation", "highband"):
                (p / (n + ".npz")).write_bytes(Path(n + str(k) + ".npz").read_bytes())
            cmd = [
                sys.executable,
                str(prog),
                "in.wav",
                "trajectory.npz",
                "excitation.npz",
                "highband.npz",
                "out.wav",
            ]
            subprocess.run(cmd, cwd=p, check=True, capture_output=True)
            sr, actual = wavfile.read(p / "out.wav")
            assert sr == FS
            np.testing.assert_array_equal(
                actual, np.rint(30000 * v / abs(v).max()).astype("int16")
            )
            assert subprocess.run(cmd, cwd=p, capture_output=True).returncode != 0
            print("verified isolated direction", k, len(actual), "samples")


if __name__ == "__main__":
    main()
