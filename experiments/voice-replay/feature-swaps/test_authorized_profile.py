import json,tempfile,unittest
from pathlib import Path
from profile_cli import check,enroll,read_doc
class ProfileTest(unittest.TestCase):
 def test_bad_docs(self):
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'in'
        for raw in ['{"a":1,"a":2}', '['*300+'0'+']'*300,'{"a":Infinity}', '{"a":NaN}']:
            p.write_text(raw)
            with self.assertRaises(ValueError): read_doc(p)
 def test_wrong_metadata(self):
    doc=dict(version='authorized-trajectory-v2',direction='deep-to-bright',authorization=True,provenance='research',profile={})
    for k,v in [('version','v3'),('direction','bright-to-deep'),('authorization',False),('provenance','')]:
        with self.assertRaisesRegex(ValueError,'envelope|provenance'): check(dict(doc,**{k:v}),'deep-to-bright')
 def test_research_pair_direction(self):
    from unittest.mock import patch
    for direction,valid,invalid in [('deep-to-bright',1.2,.8),('bright-to-deep',.8,1.2)]:
        doc=dict(version='authorized-trajectory-v2',direction=direction,authorization=True,provenance='research',profile={})
        with patch('profile_cli.validate',return_value={'ratio':valid}): self.assertEqual(check(doc,direction)['ratio'],valid)
        for ratio in (1,invalid):
            with patch('profile_cli.validate',return_value={'ratio':ratio}), self.assertRaises(ValueError): check(doc,direction)
