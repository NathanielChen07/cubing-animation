"""3x3 cube plugin for reconkit.

State: numpy array of 54 colour letters, in the solver's current frame (rotations re-letter it).
The scramble is applied from white top / green front, as in WCA scrambles.

Options (project file [puzzle] table):
  style              "stickerless" (default): coloured plastic pieces, rounded centres (stickerless.py)
                     "moyu": the same with a MoYu's vivid colours, squarer centres and coloured gaps (moyu.py)
                     "tornado": a QiYi Tornado V3: brighter colours, curved edge pieces, barrel centres (tornado.py)
                     "stickered": flat black cube with square stickers (render3d.py)
  size               half the cube's edge length in scene units       default 0.8
  camera             {eye_dir, distance, focal}
  held_tilt/held_sway  in-hand tilt toward the camera and sway (deg) when [staging] is on
  solve_eye_dir      view direction from the put-down before the solve on ([staging] only)
                     default [0, 0.62, 1.0]: the cube faces straight forward; false = same view as the scramble
                     (also when the project sets its own camera eye_dir)
  solve_tilt         in-hand tilt during the solve                    default 4 facing forward, else held_tilt
  intro_sway/outro_spin  presentation motion on/off                   default true
  timed_rotations    leading rotations happen while the timer runs (blindfolded: during the memo)   default false
                     true = all of them; a number = only the last so many, the ones before it are how the cube
                     was put down
  colors             {letter: [r, g, b]} overrides (W Y R O G B)
"""
import re

import numpy as np

from reconkit.core.puzzle import Puzzle, SoundCue, StepInfo
from reconkit.render.camera3d import Camera, held_pose, intro_sway, outro_spin, rot, spin_pose

from . import model as mdl
from . import moyu, stickerless, tornado
from .notation import Regrip, parse_move, parse_moves
from .render3d import CubeRenderer


class Cube3(Puzzle):
    name = "cube3"
    shows_spin = True

    def __init__(self, options=None):
        super().__init__(options)
        o = self.options
        looks = {"stickerless": (stickerless.StickerlessRenderer, stickerless.COLORS),
                 "moyu": (moyu.MoyuRenderer, moyu.COLORS),
                 "tornado": (tornado.TornadoRenderer, tornado.COLORS),
                 "stickered": (CubeRenderer, mdl.COLORS)}
        style = o.get("style", "stickerless")
        if style not in looks:
            raise ValueError(f"[puzzle] style must be one of {sorted(looks)}, not {style!r}")
        renderer, colors = looks[style]
        self.colors = dict(colors)
        self.colors.update({k: tuple(v) for k, v in (o.get("colors") or {}).items()})
        # seen a little from the right, so U, F and R are all visible
        self.cam_options = {"eye_dir": (0.62, 0.80, 0.92), "light": (0.30, 0.85, 0.62), "ambient": 0.68,
                        "diffuse": 0.34, **(o.get("camera") or {})}
        self.renderer = renderer(self.colors, Camera(**self.cam_options), size=float(o.get("size", 0.80)))
        self.intro_motion = o.get("intro_sway", True)
        self.outro_motion = o.get("outro_spin", True)
        self.held_tilt = float(o.get("held_tilt", 14.0))
        self.held_sway = float(o.get("held_sway", 2.5))
        own_view = "eye_dir" in (o.get("camera") or {})
        self.solve_eye_dir = o.get("solve_eye_dir", False if own_view else (0, 0.62, 1.0))
        self.solve_tilt = float(o.get("solve_tilt", 4.0 if self.solve_eye_dir else self.held_tilt))

    def staging_defaults(self):
        # seen from the front the cube's lower edge is higher up, so it rests a little lower
        return {"rest_center": (540, 1452)} if self.solve_eye_dir else {}

    def camera_at(self, k):
        """The camera on its way from the scramble view (k = 0) to the solving view (k = 1)."""
        if not self.solve_eye_dir or k <= 0:
            return self.renderer.cam
        a, b = (np.array(v, float) / np.linalg.norm(v) for v in (self.cam_options["eye_dir"], self.solve_eye_dir))
        return Camera(**{**self.cam_options, "eye_dir": a + (b - a) * k})

    # ------------------------------------------------------------------ notation
    def parse_scramble(self, text):
        return parse_moves(text)

    def parse_step(self, text):
        return parse_moves(text)

    # ------------------------------------------------------------------ state
    def initial_state(self):
        return mdl.solved_colors()

    def apply(self, state, action):
        for t in getattr(action.data, "turns", (action.data,)):
            state = mdl.apply(state, mdl.turn_perm(t.axis, t.layers, t.q))
        return state

    def is_solved(self, state):
        return mdl.is_solved(state)

    def state_key(self, state):
        return state.tobytes()

    # ------------------------------------------------------------------ drawing
    def render(self, state, action, progress, view):
        m = view.marks
        P = np.eye(3)
        staged = view.lift is not None
        cam = self.camera_at(view.solve_view)
        tilt = self.held_tilt + (self.solve_tilt - self.held_tilt) * view.solve_view
        if self.intro_motion and not staged and view.t < m["scr_start"]:
            P = intro_sway(view.t, m["scr_start"] - 0.2)
        elif self.outro_motion and action is None and view.t > m["solve_end"] + 0.8:
            P = outro_spin(view.t - (m["solve_end"] + 0.8))
        elif view.spin:
            P = spin_pose(cam, view.spin)
        elif view.hand is not None:
            P = view.hand
        if staged:
            P = held_pose(cam, view.lift, view.t, tilt, self.held_sway) @ P
        turn = None
        if action is not None and isinstance(action.data, Regrip):
            P = P @ rot(action.data.axis, action.data.angle * progress)
        elif action is not None:
            t = action.data
            turn = (t.axis, t.layers, np.radians(90) * t.q)
        return self.renderer.draw(state, P, turn, progress, view.size[0], view.supersample, view.scale, cam=cam)

    # ------------------------------------------------------------------ hints
    def inspection_count(self, solution):
        n, timed = super().inspection_count(solution), self.options.get("timed_rotations", False)
        return 0 if timed is True else max(0, n - int(timed))

    def sound_cue(self, action, phase):
        if action.kind == "rotation":
            return SoundCue(kind="regrip")
        return SoundCue(kind="turn", mid_hits=(0.5,) if abs(action.data.q) == 2 else ())

    def chip_color(self, key):
        return self.colors[key] if isinstance(key, str) else super().chip_color(key)

    def step_info(self, name):
        return StepInfo(display=name.upper())

    def step_goal(self, name, spec=None):
        """spec: list of piece names from [verify.goals] (e.g. ["WR", "WRG"]). Without one, common step
        names are understood: "cross", "xxcross", "3rd pair", "PLL", "ZBLL". Others are not checked."""
        if spec is not None:
            pieces = list(spec)
            return lambda st: all(mdl.piece_solved(st, p) for p in pieces)
        nm = name.strip().lower()
        m = re.fullmatch(r"(x*)[- ]?cross", nm)
        if m:
            return lambda st, n=len(m.group(1)): mdl.cross_and_pairs(st) >= n
        m = re.fullmatch(r"([1-4])(?:st|nd|rd|th) pair", nm)
        if m:
            return lambda st, n=int(m.group(1)): mdl.cross_and_pairs(st) >= n
        if re.match(r"(pll|zbll|1lll|auf)\b", nm):
            return mdl.is_solved
        return None

    def edit_alphabet(self):
        return [parse_move(f + s) for f in "RLUDFBrludfbM" for s in ("", "'", "2")]
