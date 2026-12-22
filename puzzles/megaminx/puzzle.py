"""Megaminx plugin for reconkit.

State: MinxState(colors, hold) — per-sticker colour letters plus the 3x3 matrix the puzzle is
held at. Whole-puzzle rotations ([XY]) re-letter the stickers into the canonical frame and reset
`hold`, so the hold matrix only matters while presenting (scramble angle, inspection turn).

Options (project file [puzzle] table):
  style              "stickered" (default): flat black puzzle with stickers (render3d.py)
                     "sculpted": stickerless, rounded pieces with recessed panels (sculpted.py)
  chirality          colour-scheme handedness (0/1)            default 1
  start              [top, front] colours held while scrambling default ["W", "E"]
  scramble_convention                                            default "wca"
  hold_yaw           yaw (deg) the puzzle is shown at for the scramble  default -144
  camera             {eye_dir, distance, focal}                  default legacy camera
  held_tilt/held_sway  in-hand tilt toward the camera and sway (deg) when [staging] is on
  colors             {letter: [r, g, b]} overrides
"""
import numpy as np

from reconkit.core.puzzle import Puzzle, SoundCue, StepInfo
from reconkit.render.camera3d import Camera, held_pose, intro_sway, outro_spin, rot, slerp_fn, spin_pose

from . import model as mdl
from .geometry import NORMALS, apply
from .notation import Hold, Turn, parse_moves, parse_scramble, turn_action
from .render3d import MinxRenderer

EYE3 = np.eye(3)


class MinxState:
    __slots__ = ("colors", "hold")

    def __init__(self, colors, hold):
        self.colors = colors
        self.hold = hold


class Megaminx(Puzzle):
    name = "megaminx"
    shows_spin = True

    def __init__(self, options=None):
        super().__init__(options)
        o = self.options
        self.colors = dict(mdl.COLORS)
        self.colors.update({k: tuple(v) for k, v in (o.get("colors") or {}).items()})
        self.chirality = int(o.get("chirality", 1))
        self.start = tuple(o.get("start", ("W", "E")))
        self.convention = o.get("scramble_convention", "wca")
        self.hold0 = rot(np.array([0, 1.0, 0]), np.radians(o.get("hold_yaw", -144)))
        cam = o.get("camera") or {}
        style = o.get("style", "stickered")
        if style == "sculpted":
            from .sculpted import SculptedRenderer     # needs numba, which the plain look does not
            self.renderer = SculptedRenderer(self.colors, Camera(**cam))
        elif style == "stickered":
            self.renderer = MinxRenderer(self.colors, Camera(**cam))
        else:
            raise ValueError(f"[puzzle] style must be 'stickered' or 'sculpted', not {style!r}")
        self.intro_motion = o.get("intro_sway", True)
        self.outro_motion = o.get("outro_spin", True)
        self.held_tilt = float(o.get("held_tilt", 14.0))     # deg toward the camera while held (staging)
        self.held_sway = float(o.get("held_sway", 2.5))

    # ------------------------------------------------------------------ notation
    def parse_scramble(self, text):
        return parse_scramble(text, self.convention)

    def parse_step(self, text):
        return parse_moves(text)

    # ------------------------------------------------------------------ state
    def initial_state(self):
        colors, _ = mdl.reorient(mdl.solved_colors(self.chirality), *self.start)
        return MinxState(colors, self.hold0)

    def apply(self, state, action):
        d = action.data
        if isinstance(d, Hold):
            colors, _ = mdl.reorient(state.colors, d.top, d.front)
            return MinxState(colors, EYE3)
        return MinxState(apply(state.colors, self._perm(d)), state.hold)

    @staticmethod
    def _perm(t: Turn):
        if t.side > 0 and t.axis == t.layer:
            return mdl.move_perm(t.axis, t.q)
        if t.side < 0:
            return mdl.wide_perm(t.axis, t.layer, t.q)
        raise ValueError(f"unsupported turn {t}")

    def is_solved(self, state):
        return mdl.is_solved(state.colors)

    def state_key(self, state):
        return state.colors.tobytes() + state.hold.tobytes()

    # ------------------------------------------------------------------ drawing
    def render(self, state, action, progress, view):
        m = view.marks
        extra = None
        staged = view.lift is not None            # resting on the mat / held up (see render/staging.py)
        if self.intro_motion and not staged and view.t < m["scr_start"]:
            extra = intro_sway(view.t, m["scr_start"] - 0.2)
        elif self.outro_motion and action is None and view.t > m["solve_end"] + 0.8:
            extra = outro_spin(view.t - (m["solve_end"] + 0.8))
        elif view.spin:
            extra = spin_pose(self.renderer.cam, view.spin)
        move = None
        if action is None:
            P = state.hold
        elif isinstance(action.data, Hold):
            _, target = mdl.reorient(state.colors, action.data.top, action.data.front)
            move = dict(kind="rot", slerp=slerp_fn(state.hold, target))
            P = EYE3
        else:
            t = action.data
            move = dict(plane=mdl.FI[t.layer], side=t.side, axis=NORMALS[t.axis], angle=-np.radians(72) * t.q)
            P = state.hold
        if extra is not None:
            P = extra if np.array_equal(P, EYE3) else extra @ P
        if staged:
            H = held_pose(self.renderer.cam, view.lift, view.t, self.held_tilt, self.held_sway)
            if not np.array_equal(H, EYE3):
                P = H @ P
        return self.renderer.draw(state.colors, P, move, progress, view.size[0], view.supersample, view.scale)

    # ------------------------------------------------------------------ hints
    def sound_cue(self, action, phase):
        d = action.data
        if isinstance(d, Hold):
            return SoundCue(kind="regrip")
        return SoundCue(kind="turn", heavy=(phase == "scramble" and d.side < 0),
                        mid_hits=(0.5,) if abs(d.q) >= 2 else ())

    def chip_color(self, key):
        if isinstance(key, str):
            return self.colors[key]
        return super().chip_color(key)

    def step_info(self, name):
        """Steps named by colour letters (e.g. "WRF" = the white-red-green pair) get matching chips."""
        chips = [self.colors[c] for c in name] if name and all(c in self.colors for c in name) else []
        return StepInfo(display=name, chips=chips)

    def step_goal(self, name, spec=None):
        """Pieces that must be solved after this step. spec: list of piece names from [verify.goals].
        Default for colour-letter step names: the corner (3 letters) plus the edge of its last two, or the edge."""
        if spec is None:
            if mdl.is_piece_name(name):
                spec = [name] + ([name[1:]] if len(name) == 3 else [])
            else:
                return None
        pieces = list(spec)
        return lambda st: all(mdl.piece_solved(st.colors, p) for p in pieces)

    def edit_alphabet(self):
        out = []
        for face in ["U", "R", "F", "L", "DR", "BR"]:
            for q, suf in ((1, ""), (-1, "'"), (2, "2"), (-2, "2'")):
                out.append(turn_action(face.replace("DR", "dR").replace("BR", "bR") + suf, Turn(face, face, 1, q)))
        return out
