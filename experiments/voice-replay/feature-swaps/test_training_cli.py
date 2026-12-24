"""Technical non-speech fixture, no speech or external source."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
from scipy.io import wavfile
from training_cli import align, manifest, train
from experimental_adapter import read_doc, render_model, validate

class TrainingTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.doc=dict(version="paired-training-v1",direction="deep-to-bright",authorization=True,provenance="synthetic-fixture",reserved=[dict(id="reserved",text="fixture held")],training=[])
        for k in range(3):
            t=np.arange(16000)/16000
            for side,f in (("source",115),("target",205)):
                y=10000*np.sin(2*np.pi*(f*t+2*np.sin((k+1)*t)))+.1*10000*np.sin(2*np.pi*2*f*t)
                wavfile.write(self.root/f"{side}{k}.wav",16000,y.astype(np.int16))
            self.doc["training"].append(dict(id=f"pair{k}",source=f"source{k}.wav",target=f"target{k}.wav",source_text=f"fixture {k}",target_text=f"fixture {k}"))
        self.path=self.root/"manifest.json"
    def save(self):
        self.path.write_text(json.dumps(self.doc))
    def cmd(self,*args,ok=True):
        result=subprocess.run([sys.executable,*map(str,args)],capture_output=True,text=True)
        self.assertEqual(result.returncode==0,ok,result.stderr)
    def test_alignment(self):
        from scipy.spatial.distance import cdist
        rng=np.random.default_rng(4)
        for n,m in [(1,3),(4,1),(4,6),(7,2),(5,5)]:
            a=(rng.normal(size=(n,3)),rng.normal(size=(n,2)))
            b=(rng.normal(size=(m,3)),rng.normal(size=(m,2)))
            cost=cdist(a[1],b[1],"sqeuclidean")/2
            cost+=2*abs(np.linspace(0,1,n)[:,None]-np.linspace(0,1,m))
            back=np.zeros((n,m),"uint8")
            for i in range(n):
                for j in range(m):
                    if not i and not j:continue
                    best=cost[i-1,j-1] if i and j else 1e30
                    direction=0
                    if i and cost[i-1,j]+.3<best:best=cost[i-1,j]+.3;direction=1
                    if j and cost[i,j-1]+.3<best:best=cost[i,j-1]+.3;direction=2
                    cost[i,j]+=best;back[i,j]=direction
            i,j=n-1,m-1
            indices=[[] for _ in range(n)]
            while i>=0 and j>=0:
                indices[i].append(j)
                k=back[i,j];i-=k!=2;j-=k!=1
            np.testing.assert_array_equal(align(a,b),np.stack([b[0][x].mean(0) for x in indices]))
    def test_manifest_refusal(self):
        self.save()
        with self.assertRaises(ValueError):manifest(self.path,"deep-to-bright",False)
        for field,value in [("id","reserved"),("source_text","mismatch"),("source","../outside.wav"),("source","source1.wav")]:
            old=self.doc["training"][0][field];self.doc["training"][0][field]=value;self.save()
            with self.assertRaises(ValueError):manifest(self.path,"deep-to-bright",True)
            self.doc["training"][0][field]=old
        self.save()
        profile=self.root/"profile.json"
        self.cmd("training_cli.py",self.path,profile,"--direction","deep-to-bright",ok=False)
        self.assertFalse(profile.exists())
        self.path.write_bytes(b" "*8_000_001)
        self.cmd("training_cli.py",self.path,profile,"--direction","deep-to-bright","--authorized",ok=False)
        self.assertFalse(profile.exists())
        self.save()
        (self.root/"target0.wav").write_bytes(b" "*970001)
        with self.assertRaises(ValueError):manifest(self.path,"deep-to-bright",True)
    def test_end_to_end(self):
        for direction in ("deep-to-bright","bright-to-deep"):
            self.doc["direction"]=direction
            if direction=="bright-to-deep":
                for item in self.doc["training"]:
                    item["source"],item["target"]=item["target"],item["source"]
            self.save()
            _,pairs=manifest(self.path,direction,True)
            expected=train(pairs,direction)
            p=self.root/f"{direction}.json"
            env=self.root/f"{direction}-env.json"
            out=self.root/f"{direction}.wav"
            direct=self.root/f"{direction}-direct.wav"
            src=self.root/self.doc["training"][0]["source"]
            args=("training_cli.py",self.path,p,"--direction",direction,"--authorized")
            self.cmd(*args)
            got=read_doc(p)
            # Float arithmetic can vary across process/thread launch.
            for key,val in expected["arrays"].items():
                np.testing.assert_allclose(got["arrays"][key],val,rtol=1e-9,atol=1e-10)
            before=p.read_bytes();self.cmd(*args,ok=False);self.assertEqual(p.read_bytes(),before)
            self.cmd("profile_cli.py","import",p,env,"--direction",direction,"--authorized","--provenance","synthetic-fixture")
            self.cmd("profile_cli.py","render",env,out,"--direction",direction,"--source",src)
            render_model(src,validate(got),direct)
            self.assertEqual(out.read_bytes(),direct.read_bytes())
            self.assertTrue(wavfile.read(out)[1].any())
