"""A project = one reconstruction video: a folder with project.toml (+ assets/, out/).

project.toml tables:
  [project]         puzzle = "<plugin>"  (a puzzles/<name> package, or "module:Class")
  [puzzle]          options passed to the plugin
  [meta]            solver, competition, ... (used for default overlay text)
  [reconstruction]  scramble, solution ("moves // step name" lines), result, [reconstruction.splits]
  [timeline] [layout] [staging] [theme] [overlays.*] [steps] [audio] [verify]   all optional
"""
import importlib
import os
import sys
import tomllib
from dataclasses import dataclass, field, fields
from typing import Optional

from .core.puzzle import StepInfo
from .core.reconstruction import build_reconstruction
from .core.timeline import Timeline, TimelineConfig
from .audio.track import AudioConfig
from .render.cards import ScrambleCardConfig, SolveCardConfig
from .render.compositor import Layout
from .render.staging import Stage, StagingConfig
from .render.theme import Theme
from .render.blindfold import BlindfoldConfig
from .render.titles import BadgeConfig, BannerConfig, CalloutConfig, TitleConfig

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_puzzle_class(spec, project_dir=None):
    """"megaminx" -> puzzles.megaminx.PUZZLE ; "pkg.mod:Class" -> that class."""
    for p in (ROOT, project_dir):
        if p and p not in sys.path:
            sys.path.insert(0, p)
    if ":" in spec:
        mod, cls = spec.split(":", 1)
        return getattr(importlib.import_module(mod), cls)
    return importlib.import_module(f"puzzles.{spec}").PUZZLE


def _dc(cls, d):
    d = dict(d or {})
    names = {f.name for f in fields(cls)}
    unknown = set(d) - names
    if unknown:
        raise ValueError(f"unknown keys for {cls.__name__}: {sorted(unknown)}")
    return cls(**d)


@dataclass
class Overlays:
    timer: str = "stackmat_gen4"
    timer_decimals: int = 3
    timer_final: Optional[float] = None   # reading when stopped, if finer than the official result (e.g. 2.766 -> 2.76)
    title: TitleConfig = field(default_factory=TitleConfig)
    scramble_card: ScrambleCardConfig = field(default_factory=ScrambleCardConfig)
    solve_card: SolveCardConfig = field(default_factory=SolveCardConfig)
    badge: Optional[BadgeConfig] = None
    callout: Optional[CalloutConfig] = None
    banner: Optional[BannerConfig] = None
    blindfold: Optional[BlindfoldConfig] = None      # needs [staging]
    tiles: dict = field(default_factory=dict)   # extra outro tiles for title.stats: name -> [value, label, accent?]


def _join(*parts):
    return "  ·  ".join(str(p) for p in parts if p)


def build_overlays(d, meta, recon):
    d = dict(d or {})
    rec = meta.get("record", "")
    puzzle_label = meta.get("event", "")
    title = dict(pill={"WR": "WORLD RECORD", "CR": "CONTINENTAL RECORD", "NR": "NATIONAL RECORD"}.get(rec, rec or "RECONSTRUCTION"),
                 label=_join(puzzle_label.upper(), meta.get("type", "").upper()),
                 time_text=f"{recon.result:.2f}",
                 name=meta.get("solver", "").upper(),
                 event=_join(meta.get("competition"), meta.get("location"), meta.get("year")))
    title.update(d.pop("title", {}) or {})
    scr = dict(subtitle=meta.get("scramble_source", ""), footer=_join(meta.get("round"), meta.get("attempt")))
    scr.update(d.pop("scramble_card", {}) or {})
    sol = dict(footer=_join(meta.get("solver"), meta.get("competition")))
    sol.update(d.pop("solve_card", {}) or {})
    badge = d.pop("badge", None)
    callout = d.pop("callout", None)
    banner = d.pop("banner", None)
    blindfold = d.pop("blindfold", None)
    if badge and "size" in badge:
        badge["size"] = tuple(badge["size"])
    ov = Overlays(title=_dc(TitleConfig, title), scramble_card=_dc(ScrambleCardConfig, scr),
                  solve_card=_dc(SolveCardConfig, sol),
                  badge=_dc(BadgeConfig, badge) if badge else None,
                  callout=_dc(CalloutConfig, callout) if callout else None,
                  banner=_dc(BannerConfig, banner) if banner else None,
                  blindfold=_dc(BlindfoldConfig, blindfold) if blindfold else None)
    for k in ("timer", "timer_decimals", "timer_final", "tiles"):
        if k in d:
            setattr(ov, k, d.pop(k))
    if d:
        raise ValueError(f"unknown [overlays] keys: {sorted(d)}")
    return ov


class Project:
    def __init__(self, path, cfg, overrides=None):
        self.path = path
        self.dir = os.path.dirname(os.path.abspath(path))
        self.cfg = cfg
        self.overrides = overrides or {}
        P = load_puzzle_class(cfg["project"]["puzzle"], self.dir)
        self.puzzle = P(cfg.get("puzzle", {}))
        self.recon = build_reconstruction(cfg, self.puzzle)
        self.meta = self.recon.meta
        self.staging = StagingConfig.from_dict({**self.puzzle.staging_defaults(), **(cfg.get("staging") or {})})
        if not self.puzzle.shows_spin:
            self.staging.scramble_spin_time = 0.0
        self.timeline = Timeline(self.puzzle, self.recon, TimelineConfig.from_dict(
            {**self.staging.timeline_defaults(), **(cfg.get("timeline") or {})}))
        self.layout = Layout.from_dict(cfg.get("layout"))
        self.stage = Stage(self.staging, self.timeline, self.dir) if self.staging.enabled else None
        self.theme = Theme.from_dict(cfg.get("theme"))
        self.overlays = build_overlays(cfg.get("overlays"), self.meta, self.recon)
        self.audio = AudioConfig.from_dict(cfg.get("audio"))
        steps = cfg.get("steps", {})
        self._stage_of = {nm: stage for stage, names in (steps.get("stages") or {}).items() for nm in names}
        self._step_over = steps.get("override") or {}
        self.goals = (cfg.get("verify") or {}).get("goals") or {}

    @property
    def name(self):
        return self.cfg["project"].get("name", os.path.basename(self.dir))

    def out_path(self, *parts):
        d = os.path.join(self.dir, "out")
        os.makedirs(d, exist_ok=True)
        return os.path.join(d, *parts)

    def asset(self, rel):
        return rel if os.path.isabs(rel) else os.path.join(self.dir, rel)

    def step_view(self, name) -> StepInfo:
        info = self.puzzle.step_info(name)
        if name in self._stage_of:
            info.stage = self._stage_of[name]
        ov = self._step_over.get(name, {})
        if "display" in ov:
            info.display = ov["display"]
        if "stage" in ov:
            info.stage = ov["stage"]
        if "chips" in ov:
            info.chips = [self.puzzle.chip_color(c) for c in ov["chips"]]
        return info

    def stage_cues(self):
        return self.stage.cues() if self.stage else []

    def stats_values(self):
        r = self.recon
        return {
            "moves": (str(r.move_count), "MOVES", False),
            "tps": (f"{r.tps:.2f}", "TPS", True),
            "steps": (str(len(r.steps)), "STEPS", False),
            "time": (f"{r.result:.2f}", "SECONDS", False),
            **{k: (v[0], v[1], bool(v[2:] and v[2])) for k, v in self.overlays.tiles.items()},
        }

    def compositor(self):
        from .render.compositor import Compositor
        return Compositor(self)


def _read_config(path):
    """The project file; with [project] extends = "other.toml" it only lists what differs from that file."""
    with open(path, "rb") as f:
        cfg = tomllib.load(f)
    base = cfg.get("project", {}).pop("extends", None)
    if base is None:
        return cfg

    def merge(a, b):
        return {**a, **{k: merge(a[k], v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v for k, v in b.items()}}
    return merge(_read_config(os.path.join(os.path.dirname(os.path.abspath(path)), base)), cfg)


def load_project(path, **overrides):
    if os.path.isdir(path):
        path = os.path.join(path, "project.toml")
    cfg = _read_config(path)
    for k, v in overrides.items():          # dotted keys, e.g. {"timeline.require_solved": False}
        node = cfg
        *head, last = k.split(".")
        for h in head:
            node = node.setdefault(h, {})
        node[last] = v
    return Project(os.path.abspath(path), cfg, overrides)
