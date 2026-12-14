import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np
from audio_core import VoiceProfile, render_voice, process_wav


class AudioCoreTests(unittest.TestCase):
    def setUp(self):
        self.rate = 48000
        self.audio = (0.1 * np.sin(2 * np.pi * 220 * np.arange(self.rate) / self.rate)).astype("float32")[None, :]

    def test_pitch_changes_without_changing_duration(self):
        out = render_voice(self.audio, self.rate, VoiceProfile("deep", -3))
        self.assertEqual(out.shape, self.audio.shape)
        frequency = np.argmax(np.abs(np.fft.rfft(out[0, 12000:36000]))) * 2
        self.assertAlmostEqual(frequency, 220 * 2 ** (-3 / 12), delta=5)
        self.assertAlmostEqual(float(np.max(np.abs(out))), 10 ** (-3 / 20), places=5)
        self.assertAlmostEqual(float(np.max(np.abs(self.audio))), 0.1, places=5)

    def test_silence_and_stereo(self):
        silent = np.zeros((2, 4800), dtype="float32")
        out = render_voice(silent, self.rate, VoiceProfile("neutral"))
        np.testing.assert_array_equal(out, silent)

    def test_reject_invalid_profile(self):
        for invalid in (13, float("nan"), True):
            with self.assertRaises(ValueError):
                VoiceProfile("invalid", invalid)

    def test_wav_roundtrip_preserves_source_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.wav"
            target = Path(directory) / "output.wav"
            with wave.open(str(source), "wb") as writer:
                writer.setparams((1, 2, self.rate, 0, "NONE", "not compressed"))
                writer.writeframes((self.audio[0] * 32767).astype("<i2").tobytes())
            original = source.read_bytes()
            profile = VoiceProfile("neutral")
            process_wav(source, target, profile)
            self.assertEqual(source.read_bytes(), original)
            with wave.open(str(target), "rb") as reader:
                self.assertEqual(reader.getframerate(), self.rate)
                self.assertEqual(reader.getnframes(), self.rate)
                self.assertEqual(reader.getnchannels(), 1)
            with self.assertRaises(FileExistsError):
                process_wav(source, target, profile)
            with self.assertRaises(FileExistsError):
                process_wav(source, source, profile)


if __name__ == "__main__":
    unittest.main()
