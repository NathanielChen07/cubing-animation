"""Synthesize megaminx turning sounds synced to the render timeline -> WAV."""
import sys
import numpy as np
from scipy.signal import butter, sosfilt
from scipy.io import wavfile

import render as R

SR = 44100
rng = np.random.default_rng(2017)
total = R.TL["end"] + 0.5
out = np.zeros((int(total * SR), 2))


def bp(x, lo, hi, order=2):
    sos = butter(order, [lo, hi], btype="band", fs=SR, output="sos")
    return sosfilt(sos, x)


def add(sig, t, pan=0.0):
    i = int(t * SR)
    if i >= len(out):
        return
    sig = sig[: len(out) - i]
    out[i:i + len(sig), 0] += sig * np.sqrt(0.5 * (1 - pan))
    out[i:i + len(sig), 1] += sig * np.sqrt(0.5 * (1 + pan))


def click(amp, pitch=1.0, heavy=False):
    n = int(0.07 * SR)
    t = np.arange(n) / SR
    burst = bp(rng.normal(0, 1, n), 1800 * pitch, 9000, 2) * np.exp(-t / 0.0025)
    s = burst * 0.9
    base = [1350, 2450, 3900, 5600] if not heavy else [900, 1700, 2900, 4300]
    for f in base:
        f *= pitch * rng.uniform(0.93, 1.07)
        s += np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28)) * np.exp(-t / rng.uniform(0.006, 0.016)) * rng.uniform(0.25, 0.6)
    return amp * s / 2.2


def thunk(amp, pitch=1.0):
    n = int(0.08 * SR)
    t = np.arange(n) / SR
    f = 210 * pitch * rng.uniform(0.9, 1.1)
    return amp * np.sin(2 * np.pi * f * t) * np.exp(-t / 0.022)


def rustle(dur, amp, lo, hi, grains=60):
    n = max(1, int(dur * SR))
    t = np.linspace(0, 1, n)
    env = np.sin(np.pi * np.clip(t, 0, 1)) ** 0.8  # follows the turn speed (fast in the middle)
    noise = bp(rng.normal(0, 1, n), lo, hi, 2)
    # crackle: sparse plastic-on-plastic micro clicks
    crack = np.zeros(n)
    k = int(grains * dur)
    if k:
        idx = rng.integers(0, n, k)
        crack[idx] = rng.normal(0, 1, k) * 3
        crack = bp(crack, 2000, 8000, 2)
    return amp * env * (0.55 * noise + 0.45 * crack)


for e in R.EVENTS:
    a0, a1 = e.a0, e.a1
    dur = a1 - a0
    pitch = rng.uniform(0.9, 1.12)
    pan = rng.uniform(-0.35, 0.35)
    vol = rng.uniform(0.85, 1.15)
    mv = e.move
    if mv.get("kind") == "rot":
        # regrip / puzzle rotation: soft handling noise
        add(rustle(dur, 0.04 * vol, 250, 2200, grains=25), a0, pan)
        add(click(0.06 * vol, 0.7), a1 - 0.01, pan)
        continue
    wide = e.phase == "scr" and mv["side"] < 0
    quarters = abs(round(mv["angle"] / np.radians(72)))
    if wide:
        add(rustle(dur, 0.085 * vol, 700, 4800, grains=140), a0, pan)
        add(click(0.22 * vol, pitch * 0.85, heavy=True), a0, pan)
        add(click(0.34 * vol, pitch * 0.9, heavy=True), a0 + dur * 0.5, pan)
        add(click(0.62 * vol, pitch * 0.85, heavy=True), a1, pan)
        add(thunk(0.30 * vol, pitch * 0.85), a1, pan)
    else:
        add(rustle(dur, 0.06 * vol, 1100, 6500, grains=90), a0, pan)
        add(click(0.22 * vol, pitch), a0, pan)
        if quarters >= 2:
            add(click(0.30 * vol, pitch * 1.03), a0 + dur * 0.5, pan)
        add(click(0.55 * vol, pitch), a1, pan)
        add(thunk(0.18 * vol, pitch), a1, pan)

# gentle limiter + normalise
peak = np.max(np.abs(out))
out = np.tanh(out / peak * 1.15) / np.tanh(1.15) * 0.85
wavfile.write(sys.argv[1], SR, (out * 32767).astype(np.int16))
print("wrote", sys.argv[1], f"{len(out) / SR:.2f}s")
