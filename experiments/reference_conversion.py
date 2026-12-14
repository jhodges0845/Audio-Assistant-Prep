"""Experimental CPU-only paired WORLD conversion. Never copies source waveform.
Usage: python reference_conversion.py SOURCE_DIR TARGET_DIR OUTPUT_DIR
Matching WAV basenames must contain identical text; hold out entire utterances.
"""
import argparse
from pathlib import Path
from math import gcd
import numpy as np
from scipy import fft, ndimage, signal
from scipy.io import wavfile
from scipy.spatial.distance import cdist
import pyworld as world

RATE=24000
PERIOD=5.0
ORDER=24


def read(path):
    rate,x=wavfile.read(path)
    if x.dtype.kind=='u':
        mid=2**(8*x.dtype.itemsize-1); x=(x.astype(float)-mid)/mid
    elif x.dtype.kind=='i': x=x.astype(float)/2**(8*x.dtype.itemsize-1)
    else: x=x.astype(float)
    if x.ndim==2: x=x.mean(axis=1)
    if rate!=RATE:
        g=gcd(rate,RATE); x=signal.resample_poly(x,RATE//g,rate//g)
    if x.ndim!=1 or len(x)<RATE//10 or not np.isfinite(x).all(): raise ValueError('Invalid WAV')
    return np.ascontiguousarray(x)


def analyze(x):
    x=np.ascontiguousarray(x,dtype=float)
    f,t=world.dio(x,RATE,f0_floor=40,f0_ceil=600,frame_period=PERIOD)
    refined=world.stonemask(x,f,t,RATE)
    f=np.where((refined>=40)&(refined<=600),refined,f)
    # Separate autocorrelation detector can recover creaky/low voiced frames
    # rejected by DIO. Never fill arbitrary pitch gaps.
    import parselmouth
    p=parselmouth.Sound(x,sampling_frequency=RATE).to_pitch_ac(time_step=.005,pitch_floor=40,pitch_ceiling=600)
    k=np.searchsorted(p.xs(),t).clip(0,len(p.xs())-1)
    k0=np.maximum(k-1,0); k=np.where(abs(p.xs()[k0]-t)<abs(p.xs()[k]-t),k0,k)
    freq=p.selected_array['frequency'][k]; confidence=p.selected_array['strength'][k]
    recover=(f==0)&(freq>=40)&(confidence>=.72)&(abs(p.xs()[k]-t)<=.008)
    f[recover]=freq[recover]
    mask=f>0
    edges=np.flatnonzero(np.diff(np.r_[False,mask,False]))
    for lo,hi in zip(edges[::2],edges[1::2]):
        v=np.log2(f[lo:hi]); med=ndimage.median_filter(v,size=9,mode='nearest'); delta=v-med; octaves=np.rint(delta)
        v-=np.where((abs(octaves)>=1)&(abs(delta-octaves)<.20),octaves,0)
        f[lo:hi]=2**ndimage.gaussian_filter1d(v,.8,mode='nearest')
    sp=world.cheaptrick(x,f,t,RATE,f0_floor=40)
    ap=world.d4c(x,f,t,RATE,fft_size=2*(sp.shape[1]-1))
    c=fft.dct(np.log(np.maximum(sp,1e-16)),type=2,norm='ortho',axis=1)
    return f,sp,ap,c


def synth(x,f,sp,ap):
    y=world.synthesize(np.ascontiguousarray(f),np.ascontiguousarray(sp),np.ascontiguousarray(ap),RATE,frame_period=PERIOD)
    y=np.pad(y[:len(x)],(0,max(0,len(x)-len(y))))
    if not np.isfinite(y).all(): raise RuntimeError('Invalid synthesis')
    return y


def pitch_control(x,target=170):
    f,sp,ap,_=analyze(x); mask=f>0
    if mask.any(): f[mask]=np.clip(target*(f[mask]/np.median(f[mask]))**.95,120,330)
    return synth(x,f,sp,ap)


def align(a,b):
    def features(c):
        v=c[:,1:13]; return (v-v.mean(0))/np.maximum(v.std(0),.1)
    aa,bb=features(a[3]),features(b[3]); n,m=len(aa),len(bb)
    cost=cdist(aa,bb,'sqeuclidean')/12+2*((a[0][:,None]>0)!=(b[0][None,:]>0))
    cost+=.5*abs(np.arange(n)[:,None]/max(n-1,1)-np.arange(m)[None,:]/max(m-1,1))
    dp=np.full((n+1,m+1),np.inf); dp[0,0]=0; back=np.zeros((n,m),np.uint8)
    for i in range(1,n+1):
        for j in range(1,m+1):
            opts=(dp[i-1,j-1],dp[i-1,j]+.25,dp[i,j-1]+.25); k=min(range(3),key=opts.__getitem__)
            dp[i,j]=cost[i-1,j-1]+opts[k]; back[i-1,j-1]=k
    i,j=n-1,m-1; pairs=[]
    while i>=0 and j>=0:
        pairs.append((i,j)); k=back[i,j]
        if k!=2:i-=1
        if k!=1:j-=1
    p=np.array(pairs[::-1]); return p[:,0],p[:,1]


class Mapper:
    """Local ridge regression predicts target envelope directly, not a delta."""
    def fit(self,x,y,components=8):
        from sklearn.mixture import GaussianMixture
        self.mean=x.mean(0); self.scale=np.maximum(x.std(0),.1)
        z=(x-self.mean)/self.scale
        self.gmm=GaussianMixture(n_components=min(components,max(1,len(x)//150)),covariance_type='diag',reg_covar=.01,random_state=42,max_iter=200).fit(z)
        p=self.gmm.predict_proba(z); design=np.c_[np.ones(len(z)),z]
        ridge=np.eye(design.shape[1])*8; ridge[0,0]=.01
        self.weights=np.stack([np.linalg.solve(design.T@(q[:,None]*design)+ridge,design.T@(q[:,None]*y)) for q in p.T])
        self.low,self.high=np.quantile(y,[.005,.995],axis=0)
        return self
    def predict(self,x):
        z=np.clip((x-self.mean)/self.scale,-5,5); p=self.gmm.predict_proba(z)
        return np.clip(np.einsum('nk,nd,kdf->nf',p,np.c_[np.ones(len(z)),z],self.weights),self.low,self.high)


def train(pairs):
    xs=[]; ys=[]; fs=[]; ft=[]
    for source,target in pairs:
        a,b=analyze(read(source)),analyze(read(target)); i,j=align(a,b)
        keep=(a[0][i]>0)&(b[0][j]>0)
        xs.append(a[3][i[keep],1:ORDER+1]); ys.append(b[3][j[keep],1:ORDER+1]); fs.extend(a[0][a[0]>0]); ft.extend(b[0][b[0]>0])
    x,y=np.vstack(xs),np.vstack(ys)
    if len(x)<300 or not len(fs) or not len(ft): raise ValueError('Insufficient paired voiced frames')
    s,t=np.log(fs),np.log(ft)
    return Mapper().fit(x,y),(s.mean(),max(s.std(),.05),t.mean(),t.std()),len(x)


def convert(x,model,stats,strength=1.):
    if not 0<=strength<=1: raise ValueError('strength must be in [0,1]')
    f,sp,ap,c=analyze(x); mask=f>0
    if not mask.any():return synth(x,f,sp,ap)
    new=model.predict(c[mask,1:ORDER+1]); cnew=c.copy(); cnew[mask,1:ORDER+1]=new
    edges=np.flatnonzero(np.diff(np.r_[False,mask,False]))
    for lo,hi in zip(edges[::2],edges[1::2]):
        cnew[lo:hi,1:ORDER+1]=ndimage.gaussian_filter1d(cnew[lo:hi,1:ORDER+1],1.5,axis=0,mode='nearest')
    # Replace voiced envelope, including suppression of source fine cepstral detail.
    # Preserve frame energy by normalizing power after reconstruction.
    cnew[mask,ORDER+1:]=0
    logsp=fft.idct((1-strength)*c+strength*cnew,type=2,norm='ortho',axis=1)
    new_sp=np.exp(np.clip(logsp,-45,30)); new_sp*=sp.sum(1,keepdims=True)/np.maximum(new_sp.sum(1,keepdims=True),1e-20)
    sp[mask]=new_sp[mask]
    sm,ss,tm,ts=stats; mapped=tm+np.clip(ts/ss,.5,1.8)*(np.log(f[mask])-sm)
    # Identical target F0 across pitch-only and envelope ablations.
    center=np.exp(tm)
    f[mask]=np.clip(np.exp(mapped),max(40,.70*center),min(600,2*center))
    return synth(x,f,sp,ap)


def write(path,y):
    with Path(path).open('xb') as out: wavfile.write(out,RATE,np.round(np.clip(y,-1,1)*32767).astype(np.int16))


def match_levels(items):
    rms=[np.sqrt(np.mean(y*y)) for y in items]; out=[y*.05/max(e,1e-12) for y,e in zip(items,rms)]
    gain=min(1,.95/max(np.max(abs(y)) for y in out)); return [y*gain for y in out]


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('source_dir',type=Path); p.add_argument('target_dir',type=Path); p.add_argument('output',type=Path); p.add_argument('--train-count',type=int,default=40); p.add_argument('--held-count',type=int,default=10); a=p.parse_args()
    names=sorted({x.name for x in a.source_dir.glob('*.wav')} & {x.name for x in a.target_dir.glob('*.wav')})
    if a.train_count<2 or a.held_count<1 or len(names)<a.train_count+a.held_count:p.error('Need sufficient matching distinct utterances for the requested train/holdout split')
    training=names[:a.train_count]; held=names[a.train_count:a.train_count+a.held_count]
    model,stats,n=train([(a.source_dir/s,a.target_dir/s) for s in training]); a.output.mkdir(parents=True,exist_ok=False)
    for name in held:
        x=read(a.source_dir/name); target=read(a.target_dir/name); f,sp,ap,_=analyze(x)
        ys=match_levels([x,target,synth(x,f,sp,ap),convert(x,model,stats,0),convert(x,model,stats,.7),convert(x,model,stats,1)])
        for label,y in zip(('source','target','neutral','pitch-only','moderate','replacement'),ys):write(a.output/(Path(name).stem+'-'+label+'.wav'),y)
    (a.output/'split.txt').write_text('Training: '+', '.join(training)+'\nHeld out: '+', '.join(held)+'\nAligned voiced frames: '+str(n)+'\n')

if __name__=='__main__':main()
