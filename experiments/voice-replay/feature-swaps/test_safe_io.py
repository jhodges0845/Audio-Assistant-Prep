import tempfile,unittest, wave
from pathlib import Path
from safe_io import publish,pcm16
class SafeIO(unittest.TestCase):
 def test_publish(self):
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'out'
        with self.assertRaises(RuntimeError):
            with publish(p) as f: f.write(b'partial'); raise RuntimeError
        self.assertEqual(list(p.parent.iterdir()),[])
        with publish(p) as f: f.write(b'first')
        with self.assertRaises(FileExistsError):
            with publish(p) as f: f.write(b'wrong')
        self.assertEqual(p.read_bytes(),b'first')
        self.assertEqual(list(p.parent.iterdir()),[p])
 def test_input(self):
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'in'
        with wave.open(str(p),'wb') as w:
            w.setparams((1,2,16000,0,'NONE','')); w.writeframes(b'\x01\x00'*640)
        self.assertEqual(pcm16(p)[1].size,640)
        p.write_bytes(p.read_bytes()[:-2])
        with self.assertRaises(ValueError): pcm16(p)
        p.write_bytes(bytes(970001))
        with self.assertRaises(ValueError): pcm16(p)
 def test_link_unavailable(self):
    from unittest.mock import patch
    with tempfile.TemporaryDirectory() as d, patch('safe_io.os.link',side_effect=OSError('unsupported')):
        with self.assertRaises(OSError):
            with publish(Path(d)/'out') as f: f.write(b'complete')
        self.assertEqual(list(Path(d).iterdir()),[])
 def test_closed_on_error_before_unlink(self):
    from unittest.mock import patch
    import os
    unlink=os.unlink
    with tempfile.TemporaryDirectory() as d:
        def refuse_open(name):
            self.assertTrue(f.closed)
            unlink(name)
        with patch('safe_io.os.unlink',side_effect=refuse_open),self.assertRaises(RuntimeError):
            with publish(Path(d)/'out') as f: f.write(b'x'); raise RuntimeError
        self.assertEqual(list(Path(d).iterdir()),[])
