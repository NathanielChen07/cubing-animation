"""Turn-sound track built from a recording of smooth (click-less) turns.
usage: python3 sound_whoosh.py <recording.wav 44.1k mono> <out.wav> [plot.png]
Each turn in the recording is detected; for every move in the video a window is cut from
around the loud part of a random turn, sized to that move's animation, and centred on it.
"""
import sys
import warnings
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

import render as R

warnings.filterwarnings("ignore")
SR = 44100
rng = np.random.default_rng(20)
_, x = wavfile.read(sys.argv[1])
x = x.astype(float) / 32768
if x.ndim > 1:
    x = x.mean(1)
x = sosfilt(butter(2, 300, btype="high", fs=SR, output="sos"), x)
x[int(len(x) - 0.25 * SR):] = 0  # drop the end-of-file pop

# --- detect turns ------------------------------------------------------------
w = int(0.02 * SR)
env = np.sqrt(np.convolve(x ** 2, np.ones(w) / w, mode="same"))
live = env[env > 1e-9]
floor = np.median(live)
on = env > floor * 4
events = []
i = 0
while i < len(on):
    if on[i]:
        j = i
        while j < len(on) and on[j]:
            j += 1
        events.append([i, j])
        i = j
    else:
        i += 1
merged = []
for s, e in events:
    if merged and s - merged[-1][1] < 0.06 * SR:
        merged[-1][1] = e
    else:
        merged.append([s, e])
turns = [(s, e) for s, e in merged if e - s > 0.06 * SR]
pad = int(0.015 * SR)
turns = [(max(0, s - pad), min(len(x), e + pad)) for s, e in turns]
peaks = [np.percentile(np.abs(x[s:e]), 99) for s, e in turns]
print("turns found:", len(turns), [f"{s / SR:.2f}-{e / SR:.2f}" for s, e in turns])

# quiet bed from a stretch with no turns
gaps = [(turns[k][1], turns[k + 1][0]) for k in range(len(turns) - 1)]
gs, ge = max(gaps, key=lambda g: g[1] - g[0])
bed_src = x[gs + int(0.05 * SR):ge - int(0.05 * SR)]
ref = np.median(peaks)


def window(length, speed=1.0):
    """a window of `length` s (output time) from a random turn, around its loud part."""
    k = int(rng.integers(len(turns)))
    s, e = turns[k]
    seg = x[s:e] / peaks[k]  # normalise turn loudness
    n_src = int(length * SR * speed)
    if n_src >= len(seg):
        cut = seg
    else:
        # centre near the energy peak, with random jitter
        cen = int(np.argmax(np.convolve(seg ** 2, np.ones(w), mode="same")))
        lo = int(np.clip(cen - n_src // 2 + rng.integers(-n_src // 3, n_src // 3 + 1), 0, len(seg) - n_src))
        cut = seg[lo:lo + n_src]
    n = int(len(cut) / speed)
    cut = np.interp(np.arange(n) * speed, np.arange(len(cut)), cut)
    # smooth turn-shaped envelope
    t = np.linspace(0, 1, n)
    envw = np.sin(np.pi * t) ** 1.1
    return cut * envw


total = R.TL["end"] + 0.5
out = np.zeros((int(total * SR), 2))


def add(sig, t, pan=0.0):
    i = int(round(t * SR))
    if i < 0:
        sig, i = sig[-i:], 0
    sig = sig[: len(out) - i]
    out[i:i + len(sig), 0] += sig * np.sqrt(0.5 * (1 - pan))
    out[i:i + len(sig), 1] += sig * np.sqrt(0.5 * (1 + pan))


for e in R.EVENTS:
    a0, a1 = e.a0, e.a1
    dur = a1 - a0
    mid = (a0 + a1) / 2
    pan = rng.uniform(-0.25, 0.25)
    vol = rng.uniform(0.85, 1.1)
    pitch = rng.uniform(0.95, 1.05)
    mv = e.move
    if mv.get("kind") == "rot":
        sig = window(max(dur, 0.15) * 1.2, pitch * 0.9) * 0.3 * vol
    else:
        wide = e.phase == "scr" and mv["side"] < 0
        length = max(dur * 1.15, 0.10)
        sig = window(length, pitch * (0.9 if wide else 1.0)) * vol
    add(sig, mid - len(sig) / SR / 2, pan)

# faint room tone under scramble + solve, at the recording's own level
t0, t1 = R.TL["scr_start"] - 0.3, R.TL["solve_end"] + 0.4
n = int((t1 - t0) * SR)
bed = np.zeros(n)
xf = min(int(0.1 * SR), len(bed_src) // 3)
src = bed_src / ref
pos = 0
while pos < n:
    seg = src.copy()
    seg[:xf] *= np.linspace(0, 1, xf)
    seg[-xf:] *= np.linspace(1, 0, xf)
    m = min(len(seg), n - pos)
    bed[pos:pos + m] += seg[:m]
    pos += len(seg) - xf
f = int(0.3 * SR)
bed[:f] *= np.linspace(0, 1, f)
bed[-f:] *= np.linspace(1, 0, f)
add(bed, t0)

peak = np.max(np.abs(out))
out = np.tanh(out / peak * 1.1) / np.tanh(1.1) * 0.85
wavfile.write(sys.argv[2], SR, (out * 32767).astype(np.int16))
print("wrote", sys.argv[2], f"{len(out) / SR:.2f}s")

if len(sys.argv) > 3:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, 1, figsize=(13, 8))
    ax[0].plot(np.arange(len(x)) / SR, x / np.abs(x).max(), lw=0.3)
    for s, e2 in turns:
        ax[0].axvspan(s / SR, e2 / SR, color="y", alpha=0.3)
    ax[0].set_title("recording with detected turns")
    m = out.mean(1)
    for a, (ta, tb, ttl) in zip(ax[1:], [(20, 21.5, "new track: solve"), (4, 5.2, "new track: scramble")]):
        i0, i1 = int(ta * SR), int(tb * SR)
        a.plot(np.arange(i0, i1) / SR, m[i0:i1], lw=0.4)
        for ev in R.EVENTS:
            if ta <= ev.a1 <= tb:
                a.axvspan(ev.a0, ev.a1, color="y", alpha=0.2)
        a.set_title(ttl)
    plt.tight_layout()
    plt.savefig(sys.argv[3], dpi=65)
