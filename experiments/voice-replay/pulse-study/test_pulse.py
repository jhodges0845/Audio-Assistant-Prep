import unittest,numpy as np
from pulse import convert,analyze
class PulseTests(unittest.TestCase):
 def setUp(self):
  self.m=np.random.default_rng(8).normal(size=(4,48)); self.x=.2*np.sin(np.arange(16000)*2*np.pi/91)
 def test_identity(self):np.testing.assert_array_equal(self.x,convert(self.x,self.m,0))
 def test_silence(self):np.testing.assert_array_equal(np.zeros(16000),convert(np.zeros(16000),self.m,1))
 def test_zero_profile(self):np.testing.assert_array_equal(self.x,convert(self.x,self.m*0,1))
 def test_short(self):np.testing.assert_array_equal(self.x[:120],convert(self.x[:120],self.m,1))
 def test_deterministic(self):
  a=convert(self.x,self.m,1);b=convert(self.x,self.m,1);np.testing.assert_array_equal(a,b);self.assertEqual(a.shape,self.x.shape);self.assertTrue(np.isfinite(a).all());self.assertGreater(np.linalg.norm(a-self.x),1e-6)
if __name__=='__main__':unittest.main()
