"""Build a stereo turn-sound track that follows a Timeline.

Strategies:
  samples  real turn sounds from a recording (see bank.py), click placed when each action lands
  synth    procedural clicks + rustle (no recording needed)
Both read only Event timings and the puzzle's SoundCue for each action.
"""
from dataclasses import dataclass, fields
from typing import Optional

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

from .bank import SR, read_wav


@dataclass
class AudioConfig:
    strategy: str = "samples"          # samples | synth | none
    recording: str = ""                # audio file with turning sounds (samples strategy)
    seed: int = 29
    highpass_hz: Optional[float] = 400  # removes hum/rumble from samples; None/0 to disable
    room_tone: Optional[list] = None   # [start, end] seconds of quiet room noise in the recording to loop as a bed
    heavy_speed: float = 0.88          # playback speed for heavy actions (lower, slower)
    mid_volume: float = 0.6
    regrip_volume: float = 0.35
    place_volume: float = 0.6          # the knock when a staged puzzle is put down
    pan: float = 0.25
    volume: tuple = (0.85, 1.1)
    pitch: tuple = (0.96, 1.04)
    tail: float = 0.5                  # seconds of audio after the video ends

    @classmethod
    def from_dict(cls, d=None):
        d = dict(d or {})
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown [audio] keys: {sorted(unknown)}")
        for k in ("volume", "pitch"):
            if k in d:
                d[k] = tuple(d[k])
        return cls(**d)


class _Mixer:
    def __init__(self, seconds):
        self.out = np.zeros((int(seconds * SR), 2))

    def add(self, sig, t, pan=0.0):
        out = self.out
        i = int(round(t * SR))
        if i < 0:
            sig, i = sig[-i:], 0
        sig = sig[: len(out) - i]
        out[i:i + len(sig), 0] += sig * np.sqrt(0.5 * (1 - pan))
        out[i:i + len(sig), 1] += sig * np.sqrt(0.5 * (1 + pan))

    def finish(self, drive=1.1):
        peak = np.max(np.abs(self.out))
        if peak == 0:
            return self.out
        return np.tanh(self.out / peak * drive) / np.tanh(drive) * 0.85


def _repitch(s, c, f):
    """Play back at speed f (f<1 = lower and longer)."""
    n = int(len(s) / f)
    s2 = np.interp(np.arange(n) * f, np.arange(len(s)), s)
    return s2, int(c / f)


def _add_stage_cues(mix, cues, cfg, bank=None):
    """Staging sounds: a quiet rustle on pickup, a soft knock when the puzzle lands on the mat.
    Uses its own random stream so the turn sounds are the same with or without staging."""
    rng = np.random.default_rng(cfg.seed + 1000)
    for t, kind in cues:
        gain = {"place": 1.0, "drop": 1.25, "bounce": 0.35, "cover": 0.45}.get(kind, 0.0) * cfg.place_volume
        if gain:
            n = int(0.16 * SR)
            x = np.arange(n) / SR
            thump = np.sin(2 * np.pi * (150 * x - 180 * x ** 2)) * np.exp(-x / 0.028) * np.minimum(1, x / 0.002)
            mix.add(thump * gain, t)
        if bank:
            c, s = bank[int(rng.integers(len(bank)))]
            if kind != "pickup":
                s, c = _repitch(s, c, 0.68)
                mix.add(s * 0.9 * gain, t - c / SR)
            else:
                pre = s[: max(10, c - int(0.008 * SR))].copy()
                fo = min(len(pre), int(0.015 * SR))
                pre[-fo:] *= np.linspace(1, 0, fo)
                mix.add(pre * cfg.regrip_volume, t + 0.05)


def build_samples_track(timeline, puzzle, bank, cfg: AudioConfig, recording_wav=None, stage_cues=()):
    rng = np.random.default_rng(cfg.seed)
    raw_bank = bank
    if cfg.highpass_hz:
        hp = butter(4, cfg.highpass_hz, btype="high", fs=SR, output="sos")
        bank = [(c, sosfilt(hp, s)) for c, s in bank]
    # normalise each sample's click peak so turns are even, keeping natural variation small
    bank = [(c, s / np.abs(s[max(0, c - 200):c + 200]).max()) for c, s in bank]
    long_pre = [b for b in bank if b[0] > 0.07 * SR] or bank
    mix = _Mixer(timeline.marks["end"] + cfg.tail)
    last = [-1]

    def pick(pool):
        while True:
            k = int(rng.integers(len(pool)))
            if pool is not bank or k != last[0] or len(pool) == 1:
                last[0] = k if pool is bank else last[0]
                return pool[k]

    def hit(t_click, vol, pan, speed=1.0, pool=None):
        c, s = pick(pool or bank)
        s, c = _repitch(s, c, speed * rng.uniform(*cfg.pitch))
        mix.add(s * vol, t_click - c / SR, pan)

    for e in timeline.events:
        a0, a1 = e.a0, e.a1
        dur = a1 - a0
        pan = rng.uniform(-cfg.pan, cfg.pan)
        vol = rng.uniform(*cfg.volume)
        cue = puzzle.sound_cue(e.action, e.phase)
        if cue.kind == "none":
            continue
        if cue.kind == "regrip":
            # handling noise only: the rustle before a sample's click, quiet
            c, s = pick(long_pre)
            pre = s[: max(10, c - int(0.008 * SR))].copy()
            fo = min(len(pre), int(0.015 * SR))
            pre[-fo:] *= np.linspace(1, 0, fo)
            mix.add(pre * cfg.regrip_volume * vol, a1 - len(pre) / SR, pan)
            continue
        speed = cfg.heavy_speed if cue.heavy else 1.0
        for f in cue.mid_hits:
            hit(a0 + dur * f, cfg.mid_volume * vol, pan, speed)
        hit(a1, vol, pan, speed, pool=long_pre if cue.mid_hits else None)

    _add_stage_cues(mix, stage_cues, cfg, long_pre)
    if cfg.room_tone and recording_wav:
        mix.add(_room_bed(timeline, raw_bank, recording_wav, cfg.room_tone), timeline.marks["scr_start"] - 0.3, 0.0)
    return mix.finish(1.1)


def _room_bed(timeline, bank, recording_wav, span):
    sr, rec = read_wav(recording_wav)
    rec = sosfilt(butter(2, 150, btype="high", fs=SR, output="sos"), rec)
    room = rec[int(span[0] * SR):int(span[1] * SR)]
    ref_peak = np.percentile([np.abs(s[max(0, c - 200):c + 200]).max() for c, s in bank], 50)
    room = room / ref_peak
    t0, t1 = timeline.marks["scr_start"] - 0.3, timeline.marks["solve_end"] + 0.4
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
    return bed


# ---------------------------------------------------------------------------- synth strategy
def build_synth_track(timeline, puzzle, cfg: AudioConfig, stage_cues=()):
    rng = np.random.default_rng(cfg.seed)
    mix = _Mixer(timeline.marks["end"] + cfg.tail)

    def bp(x, lo, hi, order=2):
        return sosfilt(butter(order, [lo, hi], btype="band", fs=SR, output="sos"), x)

    def click(amp, pitch=1.0, heavy=False):
        n = int(0.07 * SR)
        t = np.arange(n) / SR
        s = bp(rng.normal(0, 1, n), 1800 * pitch, 9000, 2) * np.exp(-t / 0.0025) * 0.9
        for f in ([1350, 2450, 3900, 5600] if not heavy else [900, 1700, 2900, 4300]):
            f *= pitch * rng.uniform(0.93, 1.07)
            s += np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28)) * np.exp(-t / rng.uniform(0.006, 0.016)) * rng.uniform(0.25, 0.6)
        return amp * s / 2.2

    def thunk(amp, pitch=1.0):
        n = int(0.08 * SR)
        t = np.arange(n) / SR
        return amp * np.sin(2 * np.pi * 210 * pitch * rng.uniform(0.9, 1.1) * t) * np.exp(-t / 0.022)

    def rustle(dur, amp, lo, hi, grains=60):
        n = max(1, int(dur * SR))
        t = np.linspace(0, 1, n)
        env = np.sin(np.pi * np.clip(t, 0, 1)) ** 0.8
        noise = bp(rng.normal(0, 1, n), lo, hi, 2)
        crack = np.zeros(n)
        k = int(grains * dur)
        if k:
            idx = rng.integers(0, n, k)
            crack[idx] = rng.normal(0, 1, k) * 3
            crack = bp(crack, 2000, 8000, 2)
        return amp * env * (0.55 * noise + 0.45 * crack)

    for e in timeline.events:
        a0, a1 = e.a0, e.a1
        dur = a1 - a0
        pitch = rng.uniform(0.9, 1.12)
        pan = rng.uniform(-0.35, 0.35)
        vol = rng.uniform(0.85, 1.15)
        cue = puzzle.sound_cue(e.action, e.phase)
        if cue.kind == "none":
            continue
        if cue.kind == "regrip":
            mix.add(rustle(dur, 0.04 * vol, 250, 2200, grains=25), a0, pan)
            mix.add(click(0.06 * vol, 0.7), a1 - 0.01, pan)
            continue
        if cue.heavy:
            mix.add(rustle(dur, 0.085 * vol, 700, 4800, grains=140), a0, pan)
            mix.add(click(0.22 * vol, pitch * 0.85, heavy=True), a0, pan)
            for f in cue.mid_hits or (0.5,):
                mix.add(click(0.34 * vol, pitch * 0.9, heavy=True), a0 + dur * f, pan)
            mix.add(click(0.62 * vol, pitch * 0.85, heavy=True), a1, pan)
            mix.add(thunk(0.30 * vol, pitch * 0.85), a1, pan)
        else:
            mix.add(rustle(dur, 0.06 * vol, 1100, 6500, grains=90), a0, pan)
            mix.add(click(0.22 * vol, pitch), a0, pan)
            for f in cue.mid_hits:
                mix.add(click(0.30 * vol, pitch * 1.03), a0 + dur * f, pan)
            mix.add(click(0.55 * vol, pitch), a1, pan)
            mix.add(thunk(0.18 * vol, pitch), a1, pan)
    _add_stage_cues(mix, stage_cues, cfg)
    return mix.finish(1.15)


def write_wav(path, stereo):
    wavfile.write(path, SR, (stereo * 32767).astype(np.int16))
