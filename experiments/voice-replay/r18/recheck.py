"""Make a shuffled, level-matched four-way audition using the two verified renders."""
import json
import secrets
from pathlib import Path
import numpy as np
from scipy.io import wavfile

root = Path(__file__).resolve().parent
rate, texture = wavfile.read(root / 'Texture-comparison.wav')
source_rate, earlier = wavfile.read(root.parent / 'r17' / 'Held-out-audition.wav')
assert source_rate == rate == 16000
gap = round(.6 * rate)
length, remainder = divmod(len(texture) - 2 * gap, 3)
assert remainder == 0 and len(earlier) == 4 * length + 3 * gap
takes = {name: texture[k*(length+gap):k*(length+gap)+length] for k, name in enumerate('ABC')}
takes['D'] = earlier[:length]
order = list(takes)
secrets.SystemRandom().shuffle(order)
items = [takes[key].astype(float) for key in order]
items = [v / np.sqrt(np.mean(v*v)) for v in items]
gain = min(.10, .9 / max(np.max(np.abs(v)) for v in items))
samples = [np.r_[v * gain, np.zeros(gap)] for v in items]
out = np.rint(np.concatenate(samples)[:-gap] * 32767).astype('<i2')
wavfile.write(root / 'Four-way-recheck.wav', rate, out)
(root / 'private-key.json').write_text(json.dumps(order))
