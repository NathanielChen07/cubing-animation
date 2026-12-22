"""Command line:  python3 -m reconkit <command> <project> [...]

  info    <project>                 summary: moves, TPS, timeline marks
  check   <project>                 replay step by step; report broken step goals
  fix     <project>                 search single-action edits that make the reconstruction work
  stills  <project> t1 t2 ...       render PNG frames at these times (seconds) into out/
  audio   <project>                 build the turn-sound track (out/turn_audio.wav)
  render  <project> [--no-audio] [--workers N] [--out file.mp4]
  new     <dir> --puzzle <name>     start a project from a puzzle's template
"""
import argparse
import os
import shutil
import sys
import tempfile
import time


def _load(path, strict=True):
    from .project import load_project
    return load_project(path, **({} if strict else {"timeline.require_solved": False}))


def cmd_info(a):
    p = _load(a.project, strict=False)
    r, tl = p.recon, p.timeline
    print(f"{p.name}: puzzle={p.puzzle.name} steps={len(r.steps)} moves={r.move_count} "
          f"result={r.result} tps={r.tps:.2f} solved={p.puzzle.is_solved(tl.final_state)}")
    print("marks:", {k: round(v, 3) for k, v in tl.marks.items()})
    print("frames:", tl.n_frames(p.layout.fps), "at", p.layout.fps, "fps")


def cmd_check(a):
    from .core.verify import check
    p = _load(a.project, strict=False)
    reports, solved = check(p)
    for r in reports:
        note = f"   (temporarily disturbed: {', '.join(r.disturbed)})" if r.disturbed else ""
        print(f"{r.index:2d} {r.name:10s} {'ok' if r.ok else 'GOAL NOT MET'}{note}")
    print("solved at the end:", solved)
    return 0 if solved and all(r.ok for r in reports) else 1


def cmd_fix(a):
    from .core.verify import find_fixes
    p = _load(a.project, strict=False)
    fixes = find_fixes(p, max_results=a.max)
    if not fixes:
        print("no single-action fix found (or nothing to fix)")
        return 1
    for desc, _ in fixes:
        print("candidate:", desc)


def cmd_stills(a):
    p = _load(a.project)
    c = p.compositor()
    for t in a.times:
        out = p.out_path(f"still_{t:06.2f}.png")
        c.render_frame(int(round(t * p.layout.fps))).convert("RGB").save(out)
        print("wrote", out)


def build_audio(p, out_wav):
    from .audio import bank as B
    from .audio.track import build_samples_track, build_synth_track, write_wav
    cfg = p.audio
    if cfg.strategy == "none":
        return None
    if cfg.strategy == "synth":
        write_wav(out_wav, build_synth_track(p.timeline, p.puzzle, cfg, p.stage_cues()))
        return out_wav
    if cfg.strategy != "samples":
        raise ValueError(f"unknown audio strategy {cfg.strategy!r}")
    if not cfg.recording:
        raise ValueError("[audio] strategy 'samples' needs recording = <file>")
    src = p.asset(cfg.recording)
    st = os.stat(src)
    tag = f"{os.path.basename(src)}-{st.st_size}-{int(st.st_mtime)}"
    rec_wav = p.out_path("cache", f"{tag}.wav")
    bank_path = p.out_path("cache", f"{tag}.bank.npy")
    if not os.path.exists(rec_wav):          # convert + cut samples once per recording
        os.makedirs(os.path.dirname(rec_wav), exist_ok=True)
        B.to_wav(src, rec_wav)
    if os.path.exists(bank_path):
        bank = B.load_bank(bank_path)
    else:
        bank = B.extract_bank(rec_wav)
        B.save_bank(bank, bank_path)
    write_wav(out_wav, build_samples_track(p.timeline, p.puzzle, bank, cfg, rec_wav, p.stage_cues()))
    return out_wav


def cmd_audio(a):
    p = _load(a.project)
    out = build_audio(p, p.out_path("turn_audio.wav"))
    print("wrote", out)


def cmd_render(a):
    from .video import native
    from .video.pipeline import render_video
    p = _load(a.project)
    out = a.out or p.out_path(f"{p.name}.mp4")
    t = time.time()
    tmp = tempfile.mkdtemp(prefix="reconkit_")
    try:
        silent = os.path.join(tmp, "silent.mp4")
        n = render_video(p, silent if not a.no_audio else out, workers=a.workers)
        print(f"rendered {n} frames in {time.time() - t:.0f}s")
        if not a.no_audio and p.audio.strategy != "none":
            wav = build_audio(p, p.out_path("turn_audio.wav"))
            m4a = os.path.join(tmp, "audio.m4a")
            native.wav_to_aac(wav, m4a)
            native.mux(silent, m4a, out)
        elif not a.no_audio:
            shutil.move(silent, out)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("probe:", native.probe(out))
    print("wrote", out)


def cmd_new(a):
    from .project import load_puzzle_class
    P = load_puzzle_class(a.puzzle)
    mod = sys.modules[P.__module__]
    tpl = os.path.join(os.path.dirname(mod.__file__), "template.toml")
    if not os.path.exists(tpl):
        raise SystemExit(f"puzzle {a.puzzle!r} has no template.toml")
    os.makedirs(os.path.join(a.dir, "assets"), exist_ok=True)
    dst = os.path.join(a.dir, "project.toml")
    if os.path.exists(dst):
        raise SystemExit(f"{dst} already exists")
    shutil.copy(tpl, dst)
    print("created", dst)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="reconkit", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("info", "check", "audio"):
        s = sub.add_parser(name)
        s.add_argument("project")
    s = sub.add_parser("fix")
    s.add_argument("project")
    s.add_argument("--max", type=int, default=10)
    s = sub.add_parser("stills")
    s.add_argument("project")
    s.add_argument("times", nargs="+", type=float)
    s = sub.add_parser("render")
    s.add_argument("project")
    s.add_argument("--no-audio", action="store_true")
    s.add_argument("--workers", type=int)
    s.add_argument("--out")
    s = sub.add_parser("new")
    s.add_argument("dir")
    s.add_argument("--puzzle", required=True)
    a = ap.parse_args(argv)
    rc = globals()[f"cmd_{a.cmd}"](a)
    sys.exit(rc or 0)


if __name__ == "__main__":
    main()
