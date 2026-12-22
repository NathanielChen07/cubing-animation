"""Build the turn-sound track from real turn samples cut out of a recording.
usage: python3 sound_samples.py <bank.npy> <recording.wav> <out.wav> [room_start room_end | none]
bank.npy: array of [click_index, *samples] rows (44.1 kHz mono), click aligned.
"""
import sys
import warnings
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

import render as R

warnings.filterwarnings("ignore")
SR = 44100
rng = np.random.default_rng(29)
HUM_HP = butter(4, 400, btype="high", fs=SR, output="sos")
bank = [(int(r[0]), sosfilt(HUM_HP, np.asarray(r[1:], float))) for r in np.load(sys.argv[1], allow_pickle=True)]
# normalise each sample's click peak so turns are even, keeping natural variation small
bank = [(c, s / np.abs(s[max(0, c - 200):c + 200]).max()) for c, s in bank]
long_pre = [b for b in bank if b[0] > 0.07 * SR] or bank

total = R.TL["end"] + 0.5
out = np.zeros((int(total * SR), 2))


def add(sig, t, pan=0.0):
    i = int(round(t * SR))
    if i < 0:
        sig, i = sig[-i:], 0
    sig = sig[: len(out) - i]
    out[i:i + len(sig), 0] += sig * np.sqrt(0.5 * (1 - pan))
    out[i:i + len(sig), 1] += sig * np.sqrt(0.5 * (1 + pan))


def repitch(s, c, f):
    """play back at speed f (f<1 = lower and longer)."""
    n = int(len(s) / f)
    s2 = np.interp(np.arange(n) * f, np.arange(len(s)), s)
    return s2, int(c / f)


last = [-1]


def pick(pool):
    while True:
        k = int(rng.integers(len(pool)))
        if pool is not bank or k != last[0] or len(pool) == 1:
            last[0] = k if pool is bank else last[0]
            return pool[k]


def hit(t_click, vol, pan, speed=1.0, pool=None):
    c, s = pick(pool or bank)
    s, c = repitch(s, c, speed * rng.uniform(0.96, 1.04))
    add(s * vol, t_click - c / SR, pan)


for e in R.EVENTS:
    a0, a1 = e.a0, e.a1
    dur = a1 - a0
    pan = rng.uniform(-0.25, 0.25)
    vol = rng.uniform(0.85, 1.1)
    mv = e.move
    if mv.get("kind") == "rot":
        # regrip: just the rustle part of a sample, quiet
        c, s = pick(long_pre)
        pre = s[: max(10, c - int(0.008 * SR))].copy()
        fo = min(len(pre), int(0.015 * SR))
        pre[-fo:] *= np.linspace(1, 0, fo)
        add(pre * 0.35 * vol, a1 - len(pre) / SR, pan)
        continue
    wide = e.phase == "scr" and mv["side"] < 0
    quarters = abs(round(mv["angle"] / np.radians(72)))
    speed = 0.88 if wide else 1.0
    if quarters >= 2:
        hit(a0 + dur * 0.5, 0.6 * vol, pan, speed)
    hit(a1, vol, pan, speed, pool=long_pre if quarters >= 2 else None)

# faint room tone from the quiet start of the recording, under the scramble and solve
USE_BED = not (len(sys.argv) > 4 and sys.argv[4] == "none")
sr0, rec = wavfile.read(sys.argv[2])
rec = rec.astype(float) / 32768
if rec.ndim > 1:
    rec = rec.mean(1)
rec = sosfilt(butter(2, 150, btype="high", fs=SR, output="sos"), rec)
rs, re_ = (float(sys.argv[4]), float(sys.argv[5])) if len(sys.argv) > 5 and USE_BED else (0.15, 1.35)
room = rec[int(rs * SR):int(re_ * SR)]
ref_peak = np.percentile([np.abs(s[max(0, c - 200):c + 200]).max() for c, s in
                          [(int(r[0]), np.asarray(r[1:], float)) for r in np.load(sys.argv[1], allow_pickle=True)]], 50)
room = room / ref_peak  # same scale as the normalised samples
t0, t1 = R.TL["scr_start"] - 0.3, R.TL["solve_end"] + 0.4
n = int((t1 - t0) * SR)
bed = np.zeros(n)
xf = min(int(0.1 * SR), len(room) // 3)
pos = 0
while pos < n:
    seg = room.copy()
    seg[:xf] *= np.linspace(0, 1, xf)
    seg[-xf:] *= np.linspace(1, 0, xf)
    m = min(len(seg), n - pos)
    bed[pos:pos + m] += seg[:m]
    pos += len(seg) - xf
fade = int(0.3 * SR)
bed[:fade] *= np.linspace(0, 1, fade)
bed[-fade:] *= np.linspace(1, 0, fade)
if USE_BED:
    add(bed, t0, 0.0)

peak = np.max(np.abs(out))
out = np.tanh(out / peak * 1.1) / np.tanh(1.1) * 0.85
wavfile.write(sys.argv[3], SR, (out * 32767).astype(np.int16))
print("wrote", sys.argv[3], f"{len(out) / SR:.2f}s", "samples in bank:", len(bank))
