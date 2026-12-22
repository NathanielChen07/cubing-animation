"""Megaminx notation -> Actions.

Scramble (WCA / Pochmann):  R++ R-- D++ D-- U U'
Reconstruction:             face turns U R F L D B BR BL DR DL DBR DBL (aliases dR bR dL bL),
                            suffix 2 for a double (144 deg), ' for anticlockwise;
                            [XY] = hold colour X on top and colour Y in front (whole-puzzle rotation).
                            '*' and '(...)' annotations are ignored; curly quotes are accepted.
"""
import re
from dataclasses import dataclass
from typing import List

from reconkit.core.actions import Action


@dataclass(frozen=True)
class Turn:
    axis: str        # face whose axis the turn is about
    layer: str       # face whose layer defines the cut
    side: int        # +1: the layer turns; -1: everything except the layer turns
    q: int           # signed fifths, clockwise seen from outside `axis`


@dataclass(frozen=True)
class Hold:
    top: str
    front: str


FACE_ALIASES = {f: f for f in ["U", "F", "R", "L", "D", "B", "BR", "BL", "DR", "DL", "DBR", "DBL"]}
FACE_ALIASES.update({"dR": "DR", "dL": "DL", "bR": "BR", "bL": "BL"})
_FACE_RE = "|".join(sorted(map(re.escape, FACE_ALIASES), key=len, reverse=True))

# Pochmann scramble conventions: which turn "R++" / "D++" are in our face frame.
# "wca" was determined by searching every interpretation/orientation for the one under which a
# known reconstruction solves (see tools/find_convention.py).
SCRAMBLE_CONVENTIONS = {
    "wca": {"R": Turn("DBL", "R", -1, 0), "D": Turn("D", "U", -1, 0)},
}


def timing(kind, q=0):
    """(weight, anim seconds) for an action: how much of a split it takes and how long it animates."""
    if kind == "rotation":
        return 1.5, 0.30
    return (1.35, 0.20) if abs(q) == 2 else (1.0, 0.15)


def turn_action(text, turn):
    w, a = timing("move", turn.q)
    return Action(text=text, kind="move", data=turn, weight=w, anim=a)


def parse_scramble(text, convention="wca"):
    conv = SCRAMBLE_CONVENTIONS[convention]
    out = []
    for tok in text.split():
        if tok in ("U", "U'"):
            out.append(turn_action(tok, Turn("U", "U", 1, 1 if tok == "U" else -1)))
            continue
        m = re.fullmatch(r"([RD])(\+\+|--)", tok)
        if not m:
            raise ValueError(f"bad megaminx scramble token {tok!r}")
        base = conv[m.group(1)]
        amt = 2 if m.group(2) == "++" else -2
        out.append(turn_action(tok, Turn(base.axis, base.layer, base.side, amt)))
    return out


def parse_moves(text) -> List[Action]:
    body = text.replace("’", "'").replace("‘", "'").replace("*", "")
    body = re.sub(r"\([^)]*\)", " ", body)
    out = []
    for t in re.findall(r"\[[A-Z]{2}\]|[a-zA-Z]+2?'?", body):
        if t.startswith("["):
            w, a = timing("rotation")
            out.append(Action(text=t, kind="rotation", data=Hold(t[1], t[2]), weight=w, anim=a))
            continue
        m = re.fullmatch(rf"({_FACE_RE})(2?)('?)", t)
        if not m:
            raise ValueError(f"bad megaminx move {t!r}")
        face = FACE_ALIASES[m.group(1)]
        amt = 2 if m.group(2) else 1
        if m.group(3):
            amt = -amt
        out.append(turn_action(t, Turn(face, face, 1, amt)))
    return out
