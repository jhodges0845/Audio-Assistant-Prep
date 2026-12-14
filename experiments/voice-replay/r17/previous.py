"""Run from the folder containing rms0.wav through jmk2.wav and r14 inputs."""
from pathlib import Path
from functools import lru_cache
from math import gcd
import subprocess
import numpy as np
from scipy import signal, ndimage
from scipy.io import wavfile
from scipy.spatial.distance import cdist

OUT = Path(__file__).resolve().parent
BANDS = np.geomspace(110, 7600, 52)

def read(path, rate):
    fs, data = wavfile.read(path)
    assert data.dtype == np.int16 and data.ndim == 1
    ratio = gcd(fs, rate)
    return signal.resample_poly(data.astype(float)/32768, rate//ratio, fs//ratio)

def spectrum(y, rate):
    return signal.stft(y, rate, nperseg=rate*40//1000, noverlap=rate*30//1000, nfft=2048)

def envelope(freq, spec, rate):
    logmag = 20*np.log10(np.maximum(abs(spec), 1e-6))
    cep = np.fft.irfft(logmag, axis=0)
    q = np.minimum(np.arange(2048), 2048-np.arange(2048))/rate
    smooth = np.fft.rfft(cep*np.clip((.003-q)/.001, 0, 1)[:,None],axis=0).real
    env = np.array([np.interp(BANDS, freq, frame) for frame in smooth.T])
    return env-env.mean(1,keepdims=True)

def features(y, rate):
    f, t, spec = spectrum(y, rate)
    env = envelope(f, spec, rate)
    level = np.sqrt(np.sum(abs(spec)**2, axis=0))
    normalized = (env-np.median(env,axis=0))/np.maximum(env.std(0),4)
    shape = ndimage.gaussian_filter1d(normalized, 1, axis=0)
    return env, np.c_[shape[:,::2], 2*np.gradient(shape[:,::3],axis=0)], level

