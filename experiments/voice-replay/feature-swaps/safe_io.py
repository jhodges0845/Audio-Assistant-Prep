import io, os, tempfile, wave
from pathlib import Path
from contextlib import contextmanager
import numpy as np

def pcm16(path):
    with open(path,'rb') as f:
        data=f.read(970001)
    if len(data)>970000: raise ValueError('oversize WAV')
    with wave.open(io.BytesIO(data),'rb') as w:
        n=w.getnframes()
        if (w.getframerate(),w.getnchannels(),w.getsampwidth(),w.getcomptype())!=(16000,1,2,'NONE') or not 640<=n<=480000:
            raise ValueError('unsupported WAV')
        raw=w.readframes(n)
        if len(raw)!=2*n: raise ValueError('truncated WAV')
        return 16000,np.frombuffer(raw,dtype='<i2')

@contextmanager
def publish(path):
    path=Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as tmp:
        try:
            yield tmp
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp.close()
            os.link(tmp.name,path)
        finally:
            tmp.close()
            os.unlink(tmp.name)
