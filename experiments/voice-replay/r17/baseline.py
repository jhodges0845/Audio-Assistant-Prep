"""Run inside r17 with the two CMU ARCTIC parquets and compiled dtw.so."""
import ctypes, io, json, subprocess
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from scipy import signal, ndimage
from scipy.io import wavfile
from scipy.spatial.distance import cdist
from sklearn.neighbors import NearestNeighbors
import previous as acoustic

fs=16000
held=['b0495','b0460','b0465','b0470','b0475','b0480','b0485','b0500']
def table(sp):
    return {r['file'].split('-')[1][:5]:r for r in pq.read_table(sp+'.parquet').to_pylist()}
source,target=table('rms'),table('slt')
def wav(row):
    sr,v=wavfile.read(io.BytesIO(row['audio']['bytes']))
    assert sr==fs and v.dtype==np.int16 and v.ndim==1
    return v.astype(float)/32768

lib=ctypes.CDLL(str(Path('dtw.so').resolve()))
def align(a,b):
    dist=cdist(a[1],b[1],'sqeuclidean')/a[1].shape[1]
    n,m=dist.shape
    dist+=2*abs(np.linspace(0,1,n)[:,None]-np.linspace(0,1,m))
    back=np.zeros((n,m),'uint8')
    lib.accumulate(ctypes.c_void_p(dist.ctypes.data),ctypes.c_void_p(back.ctypes.data),n,m)
    i,j=n-1,m-1
    indices=[[] for _ in range(n)]
    while i>=0 and j>=0:
        indices[i].append(j)
        k=back[i,j];i-=k!=2;j-=k!=1
    return np.stack([b[0][group].mean(0) for group in indices])

def context(a):
    env=a[0]
    padded=np.pad(env,((4,4),(0,0)),mode='edge')
    return np.column_stack([env[:,::2],.5*padded[:-8,::3],.5*padded[8:,::3]])
rng=np.random.default_rng(3017)
withheld_text={source[i]['text'].casefold() for i in held}
pool=[i for i in sorted(source.keys()&target.keys()) if i not in held and source[i]['text']==target[i]['text'] and source[i]['text'].casefold() not in withheld_text]
train=sorted(rng.choice(pool,160,replace=False).tolist())
xs=[]; ys=[]
for i in train:
    a,b=[acoustic.features(wav(db[i]),fs) for db in (source,target)]
    active=a[2]>max(a[2])*.018
    xs.append(context(a)[active])
    ys.append((align(a,b)-a[0])[active])
x=np.concatenate(xs); labels=np.concatenate(ys)
scale=np.maximum(x.std(0),4)
neighbors=NearestNeighbors(n_neighbors=24,algorithm='brute').fit(x/scale)
def predict(a):
    distances,idx=neighbors.kneighbors(context(a)/scale)
    w=(distances+.15)**-3
    delta=np.sum(labels[idx]*(w/w.sum(1,keepdims=True))[:,:,None],axis=1)
    return a[0]+ndimage.gaussian_filter1d(delta,.8,axis=0)

def carrier(s):
    padded=np.pad(s,(fs,fs)).astype('<f4')
    cmd=['ffmpeg','-loglevel','error','-f','f32le','-ar','16000','-ac','1','-i','pipe:0','-af','rubberband=pitch=1.72:formant=preserved:pitchq=quality','-f','f32le','pipe:1']
    return np.frombuffer(subprocess.run(cmd,input=padded.tobytes(),stdout=subprocess.PIPE,check=True).stdout,dtype='<f4')[fs:fs+len(s)].astype(float)
def convert(base,env,s):
    f,t,z=acoustic.spectrum(base,fs)
    delta=ndimage.gaussian_filter1d(env-acoustic.envelope(f,z,fs),.8,axis=0)
    gain=10**(np.stack([np.interp(f,acoustic.BANDS,np.clip(row,-24,24)) for row in delta],axis=1)/20)
    _,out=signal.istft(z*gain,fs,nperseg=640,noverlap=480,nfft=2048)
    out=out[:len(s)]
    rms=lambda y:np.sqrt(np.maximum(ndimage.uniform_filter1d(y*y,800),1e-10))
    return out*ndimage.gaussian_filter1d(np.clip(rms(s)/rms(out),.12,6),80)
