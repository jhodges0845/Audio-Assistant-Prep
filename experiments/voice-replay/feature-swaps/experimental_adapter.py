"""Private research proof; no application imports or default renderer changes."""
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile
import trajectory
from safe_io import pcm16, publish

SHAPES = dict(ratio=(), cutoff=(), pooled=(52,), frame_mean=(53,),
              frame_scale=(53,), frame_coef=(53,52), frame_bias=(52,),
              trajectory_mean=(157,), trajectory_scale=(157,),
              trajectory_coef=(157,52), trajectory_bias=(52,),
              centers=(32,26), residual=(32,52), projection=(157,1024),
              phase=(1024,), kernel_coef=(1024,52), kernel_bias=(52,))

def unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate profile field")
    return result

def numeric(value):
    if isinstance(value, list):
        return all(numeric(item) for item in value)
    return type(value) in (float, int)

def bounded_bytes(path):
    with Path(path).open("rb") as f:
        raw = f.read(8_000_001)
    if len(raw) > 8_000_000:
        raise ValueError("profile too large")
    return raw

def read_doc(path):
    return decode_doc(bounded_bytes(path))

def decode_doc(raw):
    if len(raw) > 8_000_000:
        raise ValueError("profile too large")
    # Bound nesting before the JSON decoder allocates its object graph.
    depth=0; quoted=False; escaped=False
    for c in raw.decode("utf-8"):
        if quoted:
            if escaped: escaped=False
            elif c==chr(92): escaped=True
            elif c=='"': quoted=False
        elif c=='"': quoted=True
        elif c in "[{":
            depth+=1
            if depth>8: raise ValueError("excessive nesting")
        elif c in "]}": depth-=1
    def reject(_): raise ValueError("nonfinite token")
    return json.loads(raw,object_pairs_hook=unique,parse_constant=reject)

def load(path):
    return validate(read_doc(path))

def validate(doc):
    if not isinstance(doc,dict) or set(doc) != {"schema","arrays"} or doc["schema"] != "trajectory-kernel-v1":
        raise ValueError("unsupported profile schema")
    if not isinstance(doc["arrays"], dict) or set(doc["arrays"]) != set(SHAPES):
        raise ValueError("unexpected profile fields")
    model = {}
    for name, shape in SHAPES.items():
        if not numeric(doc["arrays"][name]):
            raise ValueError(f"invalid numeric value: {name}")
        a = np.asarray(doc["arrays"][name])
        if a.dtype.kind not in "ifu" or a.shape != shape or not np.isfinite(a).all() or np.any(np.abs(a.astype(float)) > 10000):
            raise ValueError(f"invalid {name}")
        if name.endswith("_scale") and np.any(a < 1e-6):
            raise ValueError("invalid scale")
        model[name] = a.astype(float)
    if not 0.4 <= model["ratio"] <= 2.5 or not 20 <= model["cutoff"] <= 120:
        raise ValueError("invalid carrier settings")
    return model

def render(source, profile, destination):
    return render_model(source,load(profile),destination)

def render_model(source, model, destination):
    rate, pcm = pcm16(source)
    if rate != 16000 or pcm.ndim != 1 or pcm.dtype != np.int16 or not 640 <= pcm.size <= rate*30 or not pcm.any():
        raise ValueError("expected non-silent mono 16 kHz PCM16, 40 ms to 30 s")
    y = trajectory.convert(pcm.astype(float)/32768,model)["kernel"]
    if y.shape != pcm.shape or not np.isfinite(y).all() or not np.max(np.abs(y)):
        raise ValueError("invalid conversion output")
    with publish(destination) as f:
        wavfile.write(f,rate,np.rint(30000*y/np.max(np.abs(y))).astype("int16"))

