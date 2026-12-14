from baseline import *

scores=[]; timings=[]
for i in held:
    s=wav(source[i]);a=acoustic.features(s,fs)
    predicted=predict(a); base=carrier(s)
    candidate=convert(base,predicted,s)
    # Only the benchmark and scoring below this point use the matching target.
    oracle_env=align(a,acoustic.features(wav(target[i]),fs))
    oracle=convert(base,oracle_env,s)
    active=a[2]>max(a[2])*.035
    error=lambda y:float(np.abs(acoustic.features(y,fs)[0][active]-oracle_env[active]).mean())
    scores.append([i,*map(error,[base,candidate,oracle])])
    if i==held[0]:
        order=np.random.default_rng(742).permutation(['pitch','prediction','matched']).tolist()
        names=['source']+order
        items=[dict(source=s,pitch=base,prediction=candidate,matched=oracle)[key].copy() for key in names]
        items=[v/np.sqrt(np.mean(v*v)) for v in items]
        gain=min(.11,.9/max(abs(v).max() for v in items))
        buf=[];pos=0
        for key,v in zip(names,items):
            timings.append((key,round(pos/fs,2)))
            v[:80]*=np.linspace(0,1,80);v[-80:]*=np.linspace(1,0,80)
            buf.extend([v*gain,np.zeros(9600)]);pos+=len(v)+9600
        out=np.rint(np.concatenate(buf[:-1])*32767).astype('<i2')
        wavfile.write('Held-out-audition.wav',fs,out)
        assert np.array_equal(wavfile.read('Held-out-audition.wav')[1],out)
print(timings,scores,flush=True)
Path('results.json').write_text(json.dumps(dict(train=train,held=held,metrics=['pitch','prediction','matched'],scores=scores,timings=timings),indent=2))
