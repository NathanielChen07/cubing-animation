"""Find the scramble interpretation/orientation under which the reconstruction solves the puzzle."""
import itertools
import numpy as np
from minx import *
from solve_data import parse_scramble, parse_recon

FI = {f: i for i, f in enumerate(FACE_NAMES)}
ALL = np.ones(NS, bool)
CENTER_IDX = {s["face"]: i for i, s in enumerate(STICKERS) if s["kind"] == "c"}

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
    key = (face, quarters)
    if key not in MOVE_CACHE:
        R = rot(NORMALS[face], -np.radians(72) * quarters)
        MOVE_CACHE[key] = perm_for(R, layer_mask(FI[face]))
    return MOVE_CACHE[key]


def wide_perm(axis_face, excl_face, quarters):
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


def is_solved(state):
    for fi in range(12):
        if len(set(state[[i for i, s in enumerate(STICKERS) if s["face"] == fi]])) != 1:
            return False
    return True


def center_pos(state, col):
    for fi, si in CENTER_IDX.items():
        if state[si] == col:
            return fi
    raise KeyError(col)


def reorient(state, top, front):
    """Whole-puzzle rotation so colour `top` is on U and `front` on F."""
    ft, ff = center_pos(state, top), center_pos(state, front)
    for M, p in zip(GROUP, GPERM):
        if np.allclose(M @ NARR[ft], NORMALS["U"], atol=1e-6) and np.allclose(M @ NARR[ff], NORMALS["F"], atol=1e-6):
            return apply(state, p), M
    raise ValueError("no rotation for %s%s" % (top, front))


def scramble_state(state, interp):
    toks, _ = parse_scramble()
    for t in toks:
        if t == "U":
            state = apply(state, move_perm("U", 1))
        elif t == "U'":
            state = apply(state, move_perm("U", -1))
        else:
            f, amt = t[0], (2 if t[1:] == "++" else -2)
            if f == "D":
                state = apply(state, wide_perm("D", "U", amt))
            else:
                axis, excl = interp
                state = apply(state, wide_perm(axis, excl, amt))
    return state


def run_solution(state, steps):
    for st in steps:
        for disp, kind, data in st["tokens"]:
            if kind == "rot":
                state, _ = reorient(state, *data)
            else:
                state = apply(state, move_perm(*data))
    return state


if __name__ == "__main__":
    steps = parse_recon()
    results = []
    interps = [("R", "DBL"), ("DBL", "R")]  # candidate meanings of R++ (opposite-face pairs only)
    for chir in (0, 1):
        base = solved_colors(chir)
        for gi, p in enumerate(GPERM):
            start = apply(base, p)
            for interp in interps:
                s = scramble_state(start, interp)
                end = run_solution(s, steps)
                if is_solved(end):
                    top = start[CENTER_IDX[FI["U"]]]
                    front = start[CENTER_IDX[FI["F"]]]
                    results.append((chir, gi, interp, top, front))
    print(len(results), "solving configurations")
    for r in results:
        print(r)
