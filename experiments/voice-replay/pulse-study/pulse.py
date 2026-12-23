"""Voiced-only periodic LPC-residual pulse-shape transfer, 16 kHz mono."""
import numpy as np
from scipy import signal,linalg
W=640
N=48
def analyze(x):
 x=np.asarray(x,dtype=float)
 if len(x)!=W or np.std(x)<.001:return
 r=signal.correlate(x-x.mean(),x-x.mean(),method='fft')[W-1:]
 p=np.arange(42,201); score=r[p]/(r[0]+1e-12)*W/(W-p)
 peaks=signal.find_peaks(score)[0]
 if not len(peaks):return
 h=max(score[peaks])
 if h<.68:return
 period=p[peaks[score[peaks]>.94*h][0]]
 v=x*np.hanning(W); c=signal.correlate(v,v,method='fft')[W-1:W+16]
 try:a=np.r_[1,-linalg.solve_toeplitz(np.r_[c[0]*1.01,c[1:16]],c[1:17])]
 except linalg.LinAlgError:return
 e=signal.lfilter(a,[1],x); anchor=period+np.argmax(abs(e[period:2*period]))
 pol=1 if e[anchor]>=0 else -1
 starts=np.arange(anchor%period,W-period,period)
 starts=starts[starts>=16]
 grid=np.arange(N)/N
 if len(starts)<2:return
 tmpl=np.mean([np.interp(s+grid*period,np.arange(W),pol*e) for s in starts],axis=0)
 tmpl-=tmpl.mean()
 rms=np.sqrt(np.mean(e[16:]**2))
 if rms<1e-6:return
 fft=abs(np.fft.rfft(v))**2
 center=np.dot(fft,np.fft.rfftfreq(W,1/16000))/(sum(fft)+1e-12)
 return tmpl/rms,int(np.digitize(center,[650,1200,2100])),period,anchor,pol,a,rms
def fit(files):
 deltas=[[[] for b in range(4)] for k in range(2)]
 for f in files:
  with np.load(f,allow_pickle=False) as d:
   ys=d['y0'],d['y1']
   for s,n,t,m in d['segments']:
    if min(n,m)<5:continue
    frames=[analyze(y[int((s+n/2)*160)-320:int((s+n/2)*160)+320]) for y,s,n in zip(ys,[s,t],[n,m])]
    if any(f is None for f in frames):continue
    for k in range(2):
     src,dst=frames[k],frames[1-k];deltas[k][src[1]].append(dst[0]-src[0])
 return np.stack([[np.median(v,axis=0) if len(v)>=15 else np.zeros(N) for v in row] for row in deltas]),[[len(v) for v in row] for row in deltas]
def convert(x,m,strength):
 if strength==0:return x.copy()
 out=np.zeros(len(x));weights=np.zeros(len(x));win=np.hanning(W)
 for i in range(0,len(x)-W+1,160):
  f=analyze(x[i:i+W]);weights[i:i+W]+=win
  if f is None:continue
  _,b,p,anchor,pol,a,rms=f
  phase=((np.arange(W)-anchor)%p)/p
  d=np.interp(phase,np.arange(N+1)/N,np.r_[m[b],m[b][0]])*pol*rms
  d*=min(1,.15*rms/(np.sqrt(np.mean(d*d))+1e-14))*strength
  out[i:i+W]+=win*signal.lfilter([1],a,d)
 return x+out/np.maximum(weights,1)
