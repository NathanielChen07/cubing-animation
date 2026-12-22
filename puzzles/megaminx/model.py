"""Megaminx state model: colour scheme, rotation group, turn permutations, pieces.

State is a per-sticker array of colour letters (see geometry.STICKERS for sticker order).
"""
import numpy as np

from .geometry import FACE_NAMES, NARR, NORMALS, NS, STICKERS, apply, layer_mask, perm_for, rot

FI = {f: i for i, f in enumerate(FACE_NAMES)}
ALL = np.ones(NS, bool)
CENTER_IDX = {s["face"]: i for i, s in enumerate(STICKERS) if s["kind"] == "c"}

# Colour letters used by the reconstruction notation, and how they are drawn.
COLORS = {
    "W": (242, 242, 238), "Y": (255, 212, 0), "P": (128, 62, 205), "K": (255, 122, 182),
    "R": (222, 28, 40), "O": (255, 136, 28), "B": (28, 72, 205), "C": (92, 200, 242),
    "F": (0, 152, 72), "L": (152, 226, 58), "G": (142, 142, 146), "E": (240, 220, 168),
}
COLOR_NAMES = {"W": "white", "Y": "yellow", "P": "purple", "K": "pink", "R": "red", "O": "orange",
               "B": "dark blue", "C": "light blue", "F": "green", "L": "lime", "G": "grey", "E": "beige"}


# --- rotation group (60) as (matrix, perm) ---------------------------------
def gen_group():
    gens = [rot(NORMALS["U"], np.radians(72)), rot(NORMALS["F"], np.radians(72))]
    G = [np.eye(3)]
    frontier = [np.eye(3)]
    while frontier:
        nf = []
        for M in frontier:
            for g in gens:
                X = g @ M
                if not any(np.allclose(X, Y, atol=1e-6) for Y in G):
                    G.append(X)
                    nf.append(X)
        frontier = nf
    return G


GROUP = gen_group()
assert len(GROUP) == 60
GPERM = [perm_for(M, ALL) for M in GROUP]

MOVE_CACHE = {}


def move_perm(face, quarters):
    """Turn the layer of `face` by `quarters` fifths (clockwise seen from outside the face)."""
    key = (face, quarters)
    if key not in MOVE_CACHE:
        R = rot(NORMALS[face], -np.radians(72) * quarters)
        MOVE_CACHE[key] = perm_for(R, layer_mask(FI[face]))
    return MOVE_CACHE[key]


def wide_perm(axis_face, excl_face, quarters):
    """Turn everything except the layer of `excl_face` about `axis_face`'s axis (Pochmann scramble moves)."""
    key = ("w", axis_face, excl_face, quarters)
    if key not in MOVE_CACHE:
        R = rot(NORMALS[axis_face], -np.radians(72) * quarters)
        MOVE_CACHE[key] = perm_for(R, ~layer_mask(FI[excl_face]))
    return MOVE_CACHE[key]


# --- colour scheme -----------------------------------------------------------
def solved_colors(chir):
    ring = ["P", "E", "B", "R", "F"]
    pos = ["F", "R", "BR", "BL", "L"] if chir == 0 else ["F", "L", "BL", "BR", "R"]
    lower = {("P", "E"): "O", ("E", "B"): "L", ("B", "R"): "K", ("R", "F"): "G", ("F", "P"): "C"}
    face_col = {"U": "W", "D": "Y"}
    for c, p in zip(ring, pos):
        face_col[p] = c
    # lower faces: the one adjacent to two upper ring faces
    for (a, b), c in lower.items():
        pa, pb = pos[ring.index(a)], pos[ring.index(b)]
        n = NORMALS[pa] + NORMALS[pb]
        n /= np.linalg.norm(n)
        cand = max([f for f in FACE_NAMES if f.startswith("D") or f == "B"],
                   key=lambda f: NORMALS[f] @ n if f != "D" else -9)
        face_col[cand] = c
    assert len(set(face_col.values())) == 12, face_col
    return np.array([face_col[FACE_NAMES[s["face"]]] for s in STICKERS])


FACE_STICKERS = [np.array([i for i, s in enumerate(STICKERS) if s["face"] == fi]) for fi in range(12)]


def is_solved(state):
    for fi in range(12):
        if len(set(state[FACE_STICKERS[fi]])) != 1:
            return False
    return True


def center_pos(state, col):
    for fi, si in CENTER_IDX.items():
        if state[si] == col:
            return fi
    raise KeyError(col)


def reorient(state, top, front):
    """Whole-puzzle rotation so colour `top` is on U and `front` on F. Returns (new_state, matrix)."""
    ft, ff = center_pos(state, top), center_pos(state, front)
    for M, p in zip(GROUP, GPERM):
        if np.allclose(M @ NARR[ft], NORMALS["U"], atol=1e-6) and np.allclose(M @ NARR[ff], NORMALS["F"], atol=1e-6):
            return apply(state, p), M
    raise ValueError("no rotation for %s%s" % (top, front))


# --- pieces --------------------------------------------------------------------
def _pieces():
    """Group corner and edge stickers into physical pieces: {sorted face tuple: [sticker indices]}."""
    groups = {}
    for i, s in enumerate(STICKERS):
        if s["kind"] == "k":
            key = ("k",) + tuple(np.round(s["poly"][0], 5))
        elif s["kind"] == "e":
            key = ("e",) + tuple(np.round((s["poly"][0] + s["poly"][1]) / 2, 5))
        else:
            continue
        groups.setdefault(key, []).append(i)
    out = {}
    for idx in groups.values():
        out[tuple(sorted(STICKERS[i]["face"] for i in idx))] = idx
    return out


PIECES = _pieces()  # 20 corners (3 stickers) + 30 edges (2 stickers)


def piece_solved(state, colors):
    """Is the piece with these colour letters (e.g. "WPE", "PE") in its home slot, correctly twisted?"""
    faces = tuple(sorted(center_pos(state, c) for c in colors))
    idx = PIECES.get(faces)
    if idx is None:
        raise KeyError(f"{colors!r} is not a piece (those colours are not mutually adjacent)")
    return all(state[i] == state[CENTER_IDX[STICKERS[i]["face"]]] for i in idx)


def is_piece_name(colors):
    if not (2 <= len(colors) <= 3) or len(set(colors)) != len(colors) or not all(c in COLORS for c in colors):
        return False
    base = solved_colors(0)
    faces = tuple(sorted(center_pos(base, c) for c in colors))
    return faces in PIECES
