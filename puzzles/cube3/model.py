"""3x3 model: sticker positions, turn permutations, colour scheme, pieces.

Frame: x = right, y = up, z = toward the solver, in cubie units (-1, 0, 1).
State is a per-sticker array of colour letters (see STICKERS for the order).
"""
import itertools

import numpy as np

FACES = {"R": (0, 1), "L": (0, -1), "U": (1, 1), "D": (1, -1), "F": (2, 1), "B": (2, -1)}   # face -> (axis, sign)
NORMAL = {f: tuple(s if i == a else 0 for i in range(3)) for f, (a, s) in FACES.items()}

# WCA colour scheme, scrambling orientation (white top, green front)
SCHEME = {"U": "W", "D": "Y", "F": "G", "B": "B", "R": "R", "L": "O"}
COLORS = {"W": (242, 242, 238), "Y": (255, 212, 0), "R": (222, 28, 40), "O": (255, 124, 20),
          "G": (0, 158, 76), "B": (28, 72, 205)}

STICKERS = [(p, f) for f in FACES for p in itertools.product((-1, 0, 1), repeat=3)
            if p[FACES[f][0]] == FACES[f][1]]          # (cubie position, face)
INDEX = {(p, NORMAL[f]): i for i, (p, f) in enumerate(STICKERS)}
FACE_STICKERS = {f: [i for i, (_, g) in enumerate(STICKERS) if g == f] for f in FACES}
CENTER = {f: INDEX[(NORMAL[f], NORMAL[f])] for f in FACES}
PIECES = {}                                            # cubie position -> sticker indices (edges and corners)
for _i, (_p, _f) in enumerate(STICKERS):
    if sum(map(abs, _p)) > 1:
        PIECES.setdefault(_p, []).append(_i)


def quarter_matrix(axis, q):
    """Exact rotation by q quarter turns, right-handed about +axis."""
    i, j = (axis + 1) % 3, (axis + 2) % 3
    g = np.zeros((3, 3), dtype=int)
    g[axis, axis] = 1
    g[i, j], g[j, i] = -1, 1
    return np.linalg.matrix_power(g, q % 4)


_PERMS = {}


def turn_perm(axis, layers, q):
    """new_state[perm[i]] = state[i] for turning the given layers (coordinates along axis)."""
    key = (axis, tuple(layers), q % 4)
    if key not in _PERMS:
        M = quarter_matrix(axis, q)
        perm = np.arange(len(STICKERS))
        for i, (p, f) in enumerate(STICKERS):
            if p[axis] in layers:
                perm[i] = INDEX[(tuple(int(v) for v in M @ p), tuple(int(v) for v in M @ NORMAL[f]))]
        _PERMS[key] = perm
    return _PERMS[key]


def apply(state, perm):
    new = np.empty_like(state)
    new[perm] = state
    return new


def solved_colors():
    return np.array([SCHEME[f] for _, f in STICKERS])


def is_solved(state):
    return all(len(set(state[idx])) == 1 for idx in FACE_STICKERS.values())


def _pos_solved(state, pos):
    return all(state[i] == state[CENTER[STICKERS[i][1]]] for i in PIECES[pos])


def piece_solved(state, letters):
    """Is the piece with these colour letters (e.g. "WR", "WRG") home, relative to the centres?"""
    for pos, idx in PIECES.items():
        if sorted(state[CENTER[STICKERS[i][1]]] for i in idx) == sorted(letters):
            return _pos_solved(state, pos)
    raise KeyError(f"{letters!r} is not a piece")


def cross_and_pairs(state):
    """Best number of solved corner+edge pairs next to a solved cross, over all six faces (-1 = no cross)."""
    best = -1
    for a, s in FACES.values():
        edges = [p for p in PIECES if p[a] == s and sum(map(abs, p)) == 2]
        if all(_pos_solved(state, p) for p in edges):
            corners = [p for p in PIECES if p[a] == s and sum(map(abs, p)) == 3]
            n = sum(_pos_solved(state, c) and _pos_solved(state, tuple(0 if i == a else v for i, v in enumerate(c)))
                    for c in corners)
            best = max(best, n)
    return best
