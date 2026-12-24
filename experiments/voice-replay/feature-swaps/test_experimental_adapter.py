"""Local tests use declarative synthetic parameters; no external model needed."""
import json
from pathlib import Path
import tempfile
import unittest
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
        before=out.read_bytes()
        with self.assertRaises(FileExistsError): adapter.render(src,self.profile,out)
        self.assertEqual(before,out.read_bytes())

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
