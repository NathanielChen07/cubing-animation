"""Build and run the small Swift/AVFoundation helpers (no ffmpeg needed).

encoder: raw BGRA frames on stdin -> H.264 MP4
mux:     video + audio -> MP4 (passthrough)
probe:   duration/size/tracks, optional PNG frames
Binaries are compiled once into ~/.cache/reconkit/bin and rebuilt when the source changes.
"""
import hashlib
import os
import subprocess

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "native")
CACHE = os.path.join(os.path.expanduser("~"), ".cache", "reconkit", "bin")


def tool(name):
    src = os.path.join(HERE, f"{name}.swift")
    with open(src, "rb") as f:
        digest = hashlib.sha1(f.read()).hexdigest()[:10]
    os.makedirs(CACHE, exist_ok=True)
    exe = os.path.join(CACHE, f"{name}-{digest}")
    if not os.path.exists(exe):
        print(f"compiling {name}.swift ...", flush=True)
        subprocess.run(["swiftc", "-O", src, "-o", exe], check=True)
    return exe


def open_encoder(width, height, fps, out_path):
    return subprocess.Popen([tool("encoder"), str(width), str(height), str(fps), out_path], stdin=subprocess.PIPE)


def wav_to_aac(wav, m4a, bitrate=192000):
    subprocess.run(["afconvert", "-f", "m4af", "-d", "aac", "-b", str(bitrate), wav, m4a], check=True)


def mux(video, audio, out):
    subprocess.run([tool("mux"), video, audio, out], check=True)


def probe(movie, frames_prefix=None, times=()):
    args = [tool("probe"), movie]
    if frames_prefix and times:
        args += [frames_prefix] + [str(t) for t in times]
    r = subprocess.run(args, check=True, capture_output=True, text=True)
    vals = r.stdout.split()
    return {vals[i]: float(vals[i + 1]) for i in range(0, len(vals) - 1, 2)}
