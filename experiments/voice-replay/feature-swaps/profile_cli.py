"""Local research-only import/render interface. An attestation records, not verifies, rights."""
import argparse,json,re
from pathlib import Path
from experimental_adapter import read_doc, validate, render_model
from safe_io import publish
DIRECTIONS=('deep-to-bright','bright-to-deep')
VERSION='authorized-trajectory-v2'
def check(doc,direction):
    if type(doc)!=dict or set(doc)!={'version','direction','authorization','provenance','profile'} or doc['version']!=VERSION or direction not in DIRECTIONS or doc['direction']!=direction or doc['authorization'] is not True:
        raise ValueError('invalid profile envelope or direction')
    if not isinstance(doc['provenance'],str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9 .:_/-]{0,159}',doc['provenance']):
        raise ValueError('invalid provenance reference')
    model = validate(doc['profile'])
    ratio = model['ratio']
    if not (ratio > 1 if direction == 'deep-to-bright' else ratio < 1):
        raise ValueError('pitch ratio conflicts with this research pair direction')
    return model
def enroll(src,out,direction,provenance,authorized):
    doc=dict(version=VERSION,direction=direction,authorization=authorized,provenance=provenance,profile=read_doc(src))
    check(doc,direction)
    with publish(out) as f: f.write(json.dumps(doc,allow_nan=False,separators=(',',':')).encode())
def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='cmd',required=True)
    i=sub.add_parser('import'); r=sub.add_parser('render')
    for q in (i,r):
        q.add_argument('profile',type=Path); q.add_argument('out',type=Path); q.add_argument('--direction',choices=DIRECTIONS,required=True)
    i.add_argument('--provenance',required=True); i.add_argument('--authorized',action='store_true',required=True)
    r.add_argument('--source',required=True,type=Path)
    a=p.parse_args()
    if a.cmd=='import': enroll(a.profile,a.out,a.direction,a.provenance,a.authorized)
    else: render_model(a.source,check(read_doc(a.profile),a.direction),a.out)
if __name__=='__main__': main()
