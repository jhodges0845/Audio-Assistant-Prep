import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

CLI = Path(__file__).resolve().parents[1] / 'experiments/voice-replay/feature-swaps/lexical_coverage.py'


class CoverageTests(unittest.TestCase):
    def invoke(self, rows, vocab='known\n'):
        with tempfile.TemporaryDirectory() as tmp:
            meta, lex = [Path(tmp) / name for name in ('private-meta', 'private-vocab')]
            meta.write_bytes(rows if isinstance(rows, bytes) else rows.encode())
            lex.write_bytes(vocab if isinstance(vocab, bytes) else vocab.encode())
            return subprocess.run([sys.executable, CLI, meta, lex], capture_output=True, text=True)

    def test_counts(self):
        rows = "a\tKnown, known!\nb\tUnknown known.\n"
        p = self.invoke(rows)
        self.assertEqual(p.returncode, 0)
        self.assertEqual(p.stderr, '')
        self.assertEqual(p.stdout, self.invoke(rows).stdout)
        self.assertEqual(json.loads(p.stdout), dict(prompts=2, fully_covered_prompts=1,
                         known_occurrences=3, unknown_occurrences=1))

    def test_private_rejections(self):
        for rows, vocab in [('Secret\tword\nsecret\tother','word'), ('a\tWORD!\nb\tword','word'),
                            ('private malformed','word'), ('a\t123','word'), ('a\tword','bad word'),
                            ('a\t'+'x'*1048576,'word')]:
            with self.subTest():
                p = self.invoke(rows, vocab)
                self.assertNotEqual(p.returncode, 0)
                self.assertEqual(p.stdout, '')
                self.assertEqual(p.stderr.strip(), 'Invalid local metadata or vocabulary; see docs/roadmap.md.')

    def test_bounded_and_invalid_inputs(self):
        cases = [(b'private\xff', 'word'), ('a\tword', b'private\xff'),
                 ('', 'word'), ('a\tword', ''), ('a\t' + 'w' * 4097, 'word'),
                 ('a\tword', 'word\n' * 2000000), ('a\x00b\tword', 'word'),
                 ('\n'.join(f'{i}\tword ' + ' '.join(chr(97 + int(d)) for d in str(i))
                             for i in range(10001)), 'word')]
        for rows, vocab in cases:
            with self.subTest():
                p = self.invoke(rows, vocab)
                self.assertNotEqual(p.returncode, 0)
                self.assertEqual(p.stdout, '')
                self.assertEqual(p.stderr.strip(), 'Invalid local metadata or vocabulary; see docs/roadmap.md.')

    def test_missing_and_nonregular_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for path in (folder, folder / 'private-missing'):
                p = subprocess.run([sys.executable, CLI, path, path], capture_output=True, text=True)
                self.assertNotEqual(p.returncode, 0)
                self.assertEqual(p.stdout, '')
                self.assertEqual(p.stderr.strip(), 'Invalid local metadata or vocabulary; see docs/roadmap.md.')
