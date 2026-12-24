"""Opt-in local non-neural fit; paired training manifest is an operator attestation."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from scipy.spatial.distance import cdist

from experimental_adapter import read_doc, validate
from profile_cli import check, DIRECTIONS, VERSION
from safe_io import pcm16, publish
from trajectory import acoustic, FS, pitch_center, carrier, features
from trajectory_fit import fit_profile

MAX_PAIRS = 480
MAX_SAMPLES = 51_000_000

def key(s):
    if type(s) is not str or len(s) > 1000:
        raise ValueError("invalid text")
    k = " ".join(re.findall(r"\w+", s.casefold()))
    if not k:
        raise ValueError("empty text")
    return k

def align(a, b):
    """Same costs, tie order and traceback as r17/dtw.c; vectorized diagonals."""
    cost = cdist(a[1], b[1], "sqeuclidean") / a[1].shape[1]
    n,m = cost.shape
    cost += 2 * abs(np.linspace(0,1,n)[:,None]-np.linspace(0,1,m))
    back = np.zeros((n,m),dtype=np.uint8)
    padded = np.pad(cost,((1,0),(1,0)),constant_values=1e30)
    for d in range(1,n+m-1):
        i = np.arange(max(0,d-m+1),min(n,d+1))+1
        j = d-i+2
        diag = padded[i-1,j-1]
        up = padded[i-1,j]+.3
        left = padded[i,j-1]+.3
        best = np.minimum(diag,up)
        direction = np.where(up<diag,1,0)
        direction = np.where(left<best,2,direction)
        padded[i,j] += np.minimum(best,left)
        back[i-1,j-1] = direction
    i,j=n-1,m-1
    indices=[[] for _ in range(n)]
    while i>=0 and j>=0:
        indices[i].append(j)
        k=back[i,j]
        i-=k!=2
        j-=k!=1
    return np.stack([b[0][group].mean(0) for group in indices])

def rows(y,t,ratio,cutoff):
    base=carrier(y,ratio,cutoff)
    be,level,frame,context=features(y,base)
    dest=align(acoustic.features(y,FS),acoustic.features(t,FS))
    active=level>-34
    return frame[active],context[active],(dest-be)[active].clip(-20,20)

def entry_commitment(id_, text):
    payload = json.dumps([id_, key(text)], ensure_ascii=False,
                         separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def read_training(path, direction, authorized):
    if authorized is not True:
        raise ValueError("rights attestation required")
    doc=read_doc(path)
    if type(doc) is not dict or set(doc)!={"version","direction","authorization","provenance","training","reserved"} or doc["version"]!="paired-training-v1" or doc["direction"]!=direction or doc["authorization"] is not True:
        raise ValueError("invalid manifest")
    # Check attestation and provenance before opening any recordings.
    if type(doc["provenance"]) is not str or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 .:_/-]{0,159}",doc["provenance"]):
        raise ValueError("invalid provenance")
    training,reserved=doc["training"],doc["reserved"]
    if type(training) is not list or not 2<=len(training)<=MAX_PAIRS or type(reserved) is not list or not 1<=len(reserved)<=2000:
        raise ValueError("invalid split size")
    ids=set(); texts=set()
    def add(id_, text):
        if type(id_) is not str or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}",id_) or id_ in ids or text in texts:
            raise ValueError("duplicate or invalid ID/text")
        ids.add(id_); texts.add(text)
    for item in reserved:
        if type(item) is not dict or set(item)!={"id","text"}:
            raise ValueError("invalid reserved ID")
        add(item["id"],key(item["text"]))
    # Validate entire split before decoding training WAVs; reserved recordings never opened.
    for item in training:
        if type(item) is not dict or set(item)!={"id","source","target","source_text","target_text"} or key(item["source_text"])!=key(item["target_text"]):
            raise ValueError("invalid or mismatched pair")
        add(item["id"],key(item["source_text"]))
        for field in ("source","target"):
            v=item[field]
            if type(v) is not str or not v or len(v)>512 or Path(v).is_absolute() or ".." in Path(v).parts:
                raise ValueError("expected local relative WAV path")
    pairs=[]; seen=set(); total=0; pcm_order=[]
    root=Path(path).resolve().parent
    for item in training:
        pair=[]
        for field in ("source","target"):
            p=(root/item[field]).resolve()
            if not p.is_relative_to(root) or not p.is_file():
                raise ValueError("expected file within manifest directory")
            _,pcm=pcm16(p)
            digest=hashlib.sha256(pcm.tobytes()).digest()
            if digest in seen or not pcm.any():
                raise ValueError("duplicate or silent WAV")
            seen.add(digest); pcm_order.append(digest.hex()); total+=len(pcm)
            if total>MAX_SAMPLES:
                raise ValueError("training sample budget exceeded")
            pair.append(pcm.astype(float)/32768)
        pairs.append(pair)
    # Index commitments derive from the same parsed records and decoded PCM used
    # for fitting. Do not reopen paths to construct the training receipt.

    commitments = dict(
        training_entries=[entry_commitment(item["id"], item["source_text"]) for item in training],
        reserved_entries=sorted(entry_commitment(item["id"], item["text"]) for item in reserved),
        training_pcm_sha256=list(zip(pcm_order[::2], pcm_order[1::2])),
    )
    return doc["provenance"], pairs, commitments


def manifest(path, direction, authorized):
    provenance, pairs, _ = read_training(path, direction, authorized)
    return provenance, pairs

def train(pairs,direction):
    centers=np.median([[pitch_center(y),pitch_center(t)] for y,t in pairs],axis=0)
    ratio=float(centers[1]/centers[0])
    if not .4<=ratio<=2.5 or not (ratio>1 if direction=="deep-to-bright" else ratio<1):
        raise ValueError("invalid research direction pitch ratio")
    cutoff=85 if direction=="deep-to-bright" else 44
    observations=[rows(y,t,ratio,cutoff) for y,t in pairs]
    if sum(len(r[2]) for r in observations)<32:
        raise ValueError("insufficient active frames")
    model=fit_profile(ratio,cutoff,observations,True)
    doc=dict(schema="trajectory-kernel-v1",arrays={k:np.asarray(v).tolist() for k,v in model.items()})
    validate(doc)
    return doc

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--direction",choices=DIRECTIONS,required=True)
    p.add_argument("--authorized",action="store_true",required=True)
    p.add_argument("--split-receipt", action="store_true",
                   help="include private split commitments in stdout JSON")
    a=p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    provenance,pairs,commitments=read_training(a.manifest,a.direction,a.authorized)
    doc=train(pairs,a.direction)
    check(dict(version=VERSION,direction=a.direction,authorization=True,provenance=provenance,profile=doc),a.direction)
    data=json.dumps(doc,allow_nan=False,separators=(",",":")).encode()
    if len(data)>8_000_000:
        raise ValueError("profile too large")
    with publish(a.out) as out:
        out.write(data)
    report = dict(training_pairs=len(pairs), profile_sha256=hashlib.sha256(data).hexdigest(),
                  direction=a.direction, authorization="operator attested; not verified")
    if a.split_receipt:
        report.update(version="paired-split-receipt-v1",
                      provenance_sha256=hashlib.sha256(provenance.encode()).hexdigest(),
                      **commitments)
    print(json.dumps(report))

if __name__=="__main__":
    main()
