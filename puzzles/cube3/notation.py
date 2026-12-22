"""Standard 3x3 notation -> Actions.

Faces R L U D F B, wide r l u d f b (or Rw ...), slices M E S, rotations x y z, with 2 and ' suffixes.
"z+y2" is several rotations done as one regrip: written "z y2", shown as a single smooth turn of the cube.
Parentheses only group moves and are ignored; curly quotes are accepted.
"""
import re
from dataclasses import dataclass
from typing import List

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from reconkit.core.actions import Action

from .model import FACES, quarter_matrix


@dataclass(frozen=True)
class Turn:
    axis: int        # 0 x, 1 y, 2 z
    layers: tuple    # cubie coordinates along the axis that turn
    q: int           # signed quarter turns, right-handed about +axis


@dataclass(frozen=True)
class Regrip:
    turns: tuple     # whole-cube Turns, in order
    axis: tuple      # the one rotation they add up to: unit axis and radians
    angle: float


ALL = (-1, 0, 1)
_SPECIAL = {"x": (0, ALL, -1), "y": (1, ALL, -1), "z": (2, ALL, -1),      # like R, U, F
            "M": (0, (0,), 1), "E": (1, (0,), 1), "S": (2, (0,), -1)}      # like L, D, F
_MOVE = re.compile(r"([RLUDFB]w|[RLUDFBrludfbMESxyz])(2?)('?)")


def _regrip(tok) -> Action:
    parts = [parse_move(t) for t in tok.split("+")]
    if any(p.kind != "rotation" for p in parts):
        raise ValueError(f"only rotations can be joined with +: {tok!r}")
    M = np.eye(3)
    for p in parts:
        M = quarter_matrix(p.data.axis, p.data.q) @ M
    v = Rot.from_matrix(M).as_rotvec()
    angle = float(np.linalg.norm(v))
    if angle > 3.14 and v[0] < -1e-6:      # a half turn can go either way: let the far side come up over the top
        v = -v
    axis = tuple(float(x) for x in v / angle) if angle > 1e-6 else (0.0, 1.0, 0.0)
    return Action(text=" ".join(p.text for p in parts), kind="rotation",
                  data=Regrip(tuple(p.data for p in parts), axis, angle), weight=1.5, anim=0.45)


def parse_move(tok) -> Action:
    if "+" in tok:
        return _regrip(tok)
    m = _MOVE.fullmatch(tok)
    if not m:
        raise ValueError(f"bad 3x3 move {tok!r}")
    name, amount = m.group(1), (2 if m.group(2) else 1) * (-1 if m.group(3) else 1)
    if name in _SPECIAL:
        axis, layers, sign = _SPECIAL[name]
    else:
        axis, s = FACES[name[0].upper()]
        layers = (s,) if len(name) == 1 and name.isupper() else (0, s)
        sign = -s
    turn = Turn(axis, layers, sign * amount)
    if name in "xyz":
        return Action(text=tok, kind="rotation", data=turn, weight=1.5, anim=0.30)
    double = abs(amount) == 2
    return Action(text=tok, kind="move", data=turn, weight=1.35 if double else 1.0, anim=0.20 if double else 0.15)


def parse_moves(text) -> List[Action]:
    text = text.replace("’", "'").replace("‘", "'").replace("(", " ").replace(")", " ")
    return [parse_move(t) for t in text.split()]
