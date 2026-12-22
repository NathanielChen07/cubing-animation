"""Render every frame of a project in worker processes and stream them to the encoder."""
import os
from multiprocessing import get_context

from .native import open_encoder

_COMP = None


def _init(project_path, overrides):
    global _COMP
    from ..project import load_project
    _COMP = load_project(project_path, **overrides).compositor()


def _frame(fi):
    return _COMP.frame_bgra(fi)


def render_video(project, out_path, workers=None, chunksize=8, frames=None):
    L = project.layout
    n = project.timeline.n_frames(L.fps) if frames is None else frames
    enc = open_encoder(L.width, L.height, L.fps, out_path)
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    ctx = get_context("spawn")
    with ctx.Pool(workers, initializer=_init, initargs=(project.path, project.overrides)) as pool:
        for k, buf in enumerate(pool.imap(_frame, range(n), chunksize=chunksize)):
            enc.stdin.write(buf)
            if k % 150 == 0:
                print(f"frame {k}/{n}", flush=True)
    enc.stdin.close()
    if enc.wait() != 0:
        raise RuntimeError("encoder failed")
    return n
