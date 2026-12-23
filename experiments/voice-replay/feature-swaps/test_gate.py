from paired_gate import select
import unittest
class Tests(unittest.TestCase):
 def runpanel(self,vals):
    return select([(1,i,g,*v) for i,triplet in enumerate(vals) for g,v in zip((-4,0,4),triplet)],range(len(vals)))
 def test_cases(self):
    a=(1,1,1,1); bad=(float('nan'),1,1,1)
    for panel,g,rank in [([[bad]*3],0,False),([[a]*3,[bad,a,a]],0,False),([[a]*3],0,True),([[(0,2,1,1),a,a]],0,True),([[(0,1,1,1),a,a]],-4,True)]:
        with self.subTest(panel=panel):
            r=self.runpanel(panel);self.assertEqual((r['gain'],r['ranked']),(g,rank))
