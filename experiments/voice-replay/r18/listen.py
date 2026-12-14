"""Run from r17 with the Round 17 data, dependencies and compiled DTW."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import baseline as b
import parselmouth as pm
from parselmouth.praat import call
import numpy as np
from scipy import ndimage,signal
from scipy.io import wavfile

fs=b.fs
s=b.wav(b.source['b0495'])
pred=b.predict(b.acoustic.features(s,fs))
old=b.carrier(s)
snd=pm.Sound(s,sampling_frequency=fs); manip=call(snd,'To Manipulation',.005,45,350)
tier=call(manip,'Extract pitch tier')
call(tier,'Multiply frequencies',0,snd.duration,1.72)
call([tier,manip],'Replace pitch tier')
new=call(manip,'Get resynthesis (overlap-add)').values[0].copy()[:len(s)]
def gentle(carrier):
    f,t,z=b.acoustic.spectrum(carrier,fs)
    env=b.acoustic.envelope(f,z,fs)
    delta=ndimage.gaussian_filter(pred-env,(1.35,1.25))
    pitch=pm.Sound(s,sampling_frequency=fs).to_pitch(time_step=.01,pitch_floor=45,pitch_ceiling=350)
    v=np.interp(t,pitch.xs(),(pitch.selected_array['frequency']>0).astype(float),left=0,right=0)
    v=ndimage.gaussian_filter1d(v,.8)
    correction=np.stack([np.interp(f,b.acoustic.BANDS,row) for row in 13*np.tanh(delta/13)],axis=1)
    # Concentrate the correction in the vowel bands. Preserve some variation on unvoiced frames.
    weight=(.13+.87*v)[None,:]*np.interp(f,[0,120,350,3200,6000,8000],[0,.5,1,1,.18,.12])[:,None]
    edited=z*10**(weight*correction/20)
    _,out=signal.istft(edited,fs,nperseg=640,noverlap=480,nfft=2048)
    out=out[:len(s)]
    return out
clips=[b.convert(old,pred,s),gentle(old),gentle(new)]
ref=wavfile.read('Held-out-audition.wav')[1][round((len(s)/fs+.6)*2*fs):][:len(s)].astype(float)
corr=np.corrcoef(ref,clips[0])[0,1]
assert corr>.999
root=Path('../r18'); loud=.10
items=[v/np.sqrt(np.mean(v*v)) for v in clips]
scale=min(loud,.9/max(abs(v).max() for v in items))
for v in items:
    assert np.isfinite(v).all() and len(v)==len(s)
    v[:80]*=np.linspace(0,1,80); v[-80:]*=np.linspace(1,0,80)
def save(name,v):
    pcm=np.rint(v*scale*32767).astype('<i2')
    wavfile.write(root/name,fs,pcm)
    assert np.array_equal(pcm,wavfile.read(root/name)[1])
save('Texture-comparison.wav',np.hstack([items[0],np.zeros(9600),items[1],np.zeros(9600),items[2]]))
print('starts',0,(len(s)/fs+.6),2*(len(s)/fs+.6),'baseline correlation',corr)
