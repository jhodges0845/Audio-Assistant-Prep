import tempfile, unittest
from pathlib import Path
import numpy as np
import parselmouth as pm
import reference_conversion as r


def tone(f,seconds=1.6):
    t=np.arange(int(seconds*r.RATE))/r.RATE
    return .08*sum(np.sin(2*np.pi*f*k*t)/k for k in range(1,10))*(.75+.25*np.sin(2*np.pi*2*t)**2)


class Tests(unittest.TestCase):
    def test_low_pitch_is_resynthesized(self):
        x=tone(48,1.6); y=r.pitch_control(x)
        self.assertEqual(y.shape,x.shape); self.assertTrue(np.isfinite(y).all())
        p=pm.Sound(y,sampling_frequency=r.RATE).to_pitch_ac(time_step=.005,pitch_floor=40,pitch_ceiling=450)
        f=p.selected_array['frequency']; self.assertGreater(np.count_nonzero(f),100)
        self.assertGreater(np.median(f[f>0]),145)
        self.assertLess(abs(np.corrcoef(x,y)[0,1]),.4)
    def test_silence(self):
        x=np.zeros(r.RATE); f,sp,ap,c=r.analyze(x); self.assertFalse(f.any()); self.assertTrue(np.isfinite(r.pitch_control(x)).all())
    def test_direct_target_mapper(self):
        rng=np.random.default_rng(42); x=rng.normal(size=(1000,r.ORDER)); y=x*.4+x[:,::-1]*.2+.3
        m=r.Mapper().fit(x[:800],y[:800]); self.assertLess(np.mean((m.predict(x[800:])-y[800:])**2),.03)
    def test_paired_training_and_conversion(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d); pairs=[]
            for i in range(2):
                a=d/f'a{i}.wav'; b=d/f'b{i}.wav'; r.write(a,tone(90+i*10));r.write(b,tone(170+i*10));pairs.append((a,b))
            m,stats,n=r.train(pairs);self.assertGreater(n,300)
            x=tone(96); y=r.convert(x,m,stats); z=r.convert(x,m,stats,0)
            for a in (y,z):self.assertEqual(a.shape,x.shape);self.assertTrue(np.isfinite(a).all());self.assertGreater(np.max(abs(a)),.001)
            self.assertGreater(np.mean((y-z)**2),1e-10)

if __name__=='__main__':unittest.main()
