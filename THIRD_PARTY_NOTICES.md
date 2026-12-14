# Third-party notices

Audio Assistant's GPL-3.0-only license applies to project-authored material, not to third-party software, recordings or data. Dependencies are installed separately; their upstream terms and notices apply. This is a source-level inventory, not a complete binary distribution license audit.

| Component | License / upstream |
| --- | --- |
| Pedalboard | GPLv3; [Spotify](https://github.com/spotify/pedalboard/blob/master/LICENSE) (includes other components; see upstream notices) |
| NumPy | BSD-3-Clause; [license](https://github.com/numpy/numpy/blob/main/LICENSE.txt) |
| SciPy | BSD-3-Clause; [license](https://github.com/scipy/scipy/blob/main/LICENSE.txt) |
| scikit-learn | BSD-3-Clause; [license](https://github.com/scikit-learn/scikit-learn/blob/main/COPYING) |
| PyWORLD | MIT; [upstream](https://github.com/JeremyCCHsu/Python-Wrapper-for-World-Vocoder) |
| WORLD | BSD-3-Clause; [upstream](https://github.com/mmorise/World) |
| Praat / Parselmouth | GPLv3 or later; [Praat](https://praat.org/manual/License.html), [Parselmouth](https://github.com/YannickJadoul/Parselmouth) |
| PyArrow | Apache-2.0; [upstream](https://github.com/apache/arrow/blob/main/LICENSE.txt) |
| FFmpeg | Configuration-dependent LGPL/GPL; [legal information](https://ffmpeg.org/legal.html) |
| Rubber Band Library | GPL or commercial license; [upstream](https://breakfastquay.com/rubberband/) |

## Reference recordings

- LibriSpeech / LibriVox: sample 5703-47212-0000, Garth Comira reading *Ashiel Mystery, A Detective Story*, chapter 2. [Corpus (CC BY 4.0)](https://openslr.org/12), [source audio](https://librosa.org/data/audio/5703-47212-0000.hq.ogg). Example renders modify the source; preserve attribution and indicate transformations when distributing.
- CMU ARCTIC: Carnegie Mellon University, copyright 2003; [corpus and license information](http://festvox.org/cmu_arctic/), [license text mirror](https://huggingface.co/datasets/kth-tmh/cmu_arctic/blob/main/LICENSE), [replay dataset mirror](https://huggingface.co/datasets/NathanRoll/cmu-arctic), [reference demo](https://r9y9.github.io/demos/projects/icassp2021/). Verify original notices and mirror provenance, including RMS/SLT speaker-specific terms, before uploading or distributing any audio, derived audition or trained voice profile. Do not assume a corpus copyright license establishes permission to impersonate a speaker or commercially exploit their identity. Keep datasets and generated clips local unless separately cleared.

## Distribution

Before publishing binary packages, bundled dependencies, wheels or public listening artifacts, review all applicable notices, source-code obligations, and audio permissions. Preserve original copyright and license notices. Project branding, story content and personal recordings are not included in this source-code grant.
