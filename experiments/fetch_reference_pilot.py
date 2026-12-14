"""Optional tiny feasibility dataset: 2 train pairs and 1 held-out pair.
Original CMU ARCTIC recordings; review corpus terms before using. No CI.
"""
from pathlib import Path
from urllib.request import urlopen
from urllib.parse import quote
import argparse, io, wave

BASE='https://r9y9.github.io/demos/audio/icassp2021-pwg-vuvd/bonus/'


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('destination',type=Path);a=p.parse_args()
    a.destination.mkdir(parents=True,exist_ok=False)
    for sp in ('rms','slt'):
        d=a.destination/sp;d.mkdir()
        for i in range(3):
            name=f'arctic_b049{i}.wav'
            path=f'{sp}/AnaSyn/[Test0{i+1}]-{sp}_arctic_b049{i}_ref-Recording.wav'
            with urlopen(BASE+quote(path),timeout=30) as response:data=response.read(2_000_001)
            if len(data)>2_000_000:raise ValueError('Unexpected size')
            with wave.open(io.BytesIO(data),'rb') as w:
                if w.getnchannels()!=1 or w.getsampwidth()!=2 or w.getframerate()!=16000:raise ValueError('Unexpected WAV format')
                if len(w.readframes(w.getnframes()))!=w.getnframes()*2:raise ValueError('Truncated WAV')
            (d/name).write_bytes(data)
    (a.destination/'SOURCE.txt').write_text('CMU ARCTIC original reference recordings via '+BASE+'\nResearch demo: https://r9y9.github.io/demos/projects/icassp2021/\nCorpus: http://www.festvox.org/cmu_arctic/\nTwo training sentences b0490/b0491; one held-out b0492. Not a quality benchmark.\n')

if __name__=='__main__':main()
