"""Cut click-aligned turn samples out of a recording of someone turning a puzzle.

A "bank" is a list of (click_index, samples) at 44.1 kHz mono, where click_index is the sample
offset of the sharp click at which the layer lands.
"""
import os
import subprocess
import warnings

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, find_peaks, sosfilt

SR = 44100


def to_wav(src, dst, sr=SR):
    """Any audio file macOS can read (m4a, mp3, wav...) -> 16-bit mono WAV via afconvert.

    afconvert's output varied slightly (a few dozen samples, inaudible) with the OUTPUT file name,
    which breaks reproducible builds; decoding to a fixed name in a fresh folder was stable in testing.
    """
    import shutil
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        tmp = os.path.join(d, "decoded.wav")
        subprocess.run(["afconvert", "-f", "WAVE", "-d", f"LEI16@{sr}", "-c", "1", os.path.abspath(src), tmp],
                       check=True)
        shutil.move(tmp, dst)
    return dst


def read_wav(path):
    sr, x = wavfile.read(path)
    x = x.astype(float) / 32768
    if x.ndim > 1:
        x = x.mean(1)
    return sr, x


def extract_bank(wav_path, verbose=True):
    """Detect clicks (sharp 4 kHz+ transients well above the local rustle) and cut a sample around each."""
    warnings.filterwarnings("ignore")
    sr, x = wavfile.read(wav_path)
    x = x.astype(float) / 32768
    x = sosfilt(butter(2, 150, btype="high", fs=sr, output="sos"), x)
    hp = sosfilt(butter(4, 4000, btype="high", fs=sr, output="sos"), x)
    win = int(0.002 * sr)
    env = np.sqrt(np.convolve(hp ** 2, np.ones(win) / win, mode="same"))
    slow = np.sqrt(np.convolve(hp ** 2, np.ones(int(0.04 * sr)) / int(0.04 * sr), mode="same"))
    pk, _ = find_peaks(env, height=np.percentile(env, 97) * 0.9, distance=int(0.07 * sr))
    pk = [p for p in pk if env[p] > 2.2 * slow[p] and 0.15 * sr < p < len(x) - 0.3 * sr]
    segs = []
    for k, p in enumerate(pk):
        prev = pk[k - 1] if k else 0
        s0 = max(p - int(0.11 * sr), prev + int(0.03 * sr))
        s1 = p + int(0.045 * sr)
        if k + 1 < len(pk):
            s1 = min(s1, pk[k + 1] - int(0.09 * sr))
        if p - s0 < int(0.035 * sr) or s1 - p < int(0.02 * sr):
            continue
        seg = x[s0:s1].copy()
        fi, fo = int(0.006 * sr), int(0.012 * sr)
        seg[:fi] *= np.linspace(0, 1, fi)
        seg[-fo:] *= np.linspace(1, 0, fo)
        segs.append((seg, p - s0))
    if verbose:
        print(f"bank: {len(pk)} clicks found, {len(segs)} usable samples")
    return [(c, s) for s, c in segs]


def save_bank(bank, path):
    np.save(path, np.array([np.concatenate([[c], s]) for c, s in bank], dtype=object), allow_pickle=True)


def load_bank(path):
    return [(int(r[0]), np.asarray(r[1:], float)) for r in np.load(path, allow_pickle=True)]
