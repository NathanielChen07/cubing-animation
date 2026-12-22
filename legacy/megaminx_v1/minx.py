"""Megaminx geometry + move model.

Faces are named in the standard frame (U on top, F in front):
  U, F, R, BR, BL, L  (upper)   DR, DBR, B, DBL, DL, D (lower)
Every sticker is a 3D polygon. A move rotates the stickers on one side of a
cutting plane about a face axis.
"""
import numpy as np

LAT = np.arctan(0.5)
FACE_NAMES = ["U", "F", "R", "BR", "BL", "L", "DR", "DBR", "B", "DBL", "DL", "D"]


def _normals():
    n = {"U": np.array([0.0, 1.0, 0.0]), "D": np.array([0.0, -1.0, 0.0])}
    up = ["F", "R", "BR", "BL", "L"]
    lo = ["DR", "DBR", "B", "DBL", "DL"]
    for k in range(5):
        a = np.radians(72 * k)
        n[up[k]] = np.array([np.cos(LAT) * np.sin(a), np.sin(LAT), np.cos(LAT) * np.cos(a)])
        a = np.radians(36 + 72 * k)
        n[lo[k]] = np.array([np.cos(LAT) * np.sin(a), -np.sin(LAT), np.cos(LAT) * np.cos(a)])
    return n


NORMALS = _normals()
NARR = np.array([NORMALS[f] for f in FACE_NAMES])


def rot(axis, ang):
    """Rotation matrix, right-hand rule about axis."""
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    c, s = np.cos(ang), np.sin(ang)
    C = 1 - c
    return np.array([
        [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
    ])


# --- dodecahedron vertices: each vertex is where 3 face planes meet ----------
FACE_DIST = 1.0  # inradius


def _vertices():
    verts = []
    N = NARR
    for i in range(12):
        for j in range(i + 1, 12):
            for k in range(j + 1, 12):
                A = np.array([N[i], N[j], N[k]])
                if abs(np.linalg.det(A)) < 1e-6:
                    continue
                p = np.linalg.solve(A, np.ones(3) * FACE_DIST)
                if np.all(N @ p <= FACE_DIST + 1e-6):
                    if not any(np.allclose(p, v) for v in verts):
                        verts.append(p)
    return np.array(verts)


VERTS = _vertices()  # 20


def face_polygon(fi):
    n = NARR[fi]
    idx = [i for i, v in enumerate(VERTS) if abs(v @ n - FACE_DIST) < 1e-6]
    pts = VERTS[idx]
    c = pts.mean(axis=0)
    # order counter-clockwise seen from outside
    ref = pts[0] - c
    ref /= np.linalg.norm(ref)
    ref2 = np.cross(n, ref)
    ang = [np.arctan2((p - c) @ ref2, (p - c) @ ref) for p in pts]
    order = np.argsort(ang)
    return pts[order]


def _line_intersect(p1, d1, p2, d2):
    # p1 + t d1 = p2 + s d2 (3D, coplanar)
    A = np.array([d1, -d2]).T
    ts, *_ = np.linalg.lstsq(A, p2 - p1, rcond=None)
    return p1 + ts[0] * d1


CUT_S = 0.40  # fraction of the way from an edge to its parallel diagonal


def build_stickers():
    """Returns list of dicts: face index, kind, polygon (k x 3)."""
    stickers = []
    for fi in range(12):
        P = face_polygon(fi)  # 5 x 3, ccw
        # cut line i is parallel to edge i (P[i] -> P[i+1]), shifted toward the diagonal P[i-1]->P[i+2]
        lines = []
        for i in range(5):
            a, b = P[i], P[(i + 1) % 5]
            da, db = P[(i - 1) % 5], P[(i + 2) % 5]
            pa = a + CUT_S * (da - a)
            d = b - a
            lines.append((pa, d))

        def X(i, j):
            return _line_intersect(lines[i % 5][0], lines[i % 5][1], lines[j % 5][0], lines[j % 5][1])

        def on_edge(i, j):
            # cut line j intersect with face edge i
            a, b = P[i % 5], P[(i + 1) % 5]
            return _line_intersect(a, b - a, lines[j % 5][0], lines[j % 5][1])

        # center
        center = np.array([X(i, i + 1) for i in range(5)])
        stickers.append(dict(face=fi, kind="c", poly=center))
        for i in range(5):
            # corner at vertex P[i]: between edge i-1 and edge i
            corner = np.array([P[i], on_edge(i, i - 1), X(i - 1, i), on_edge(i - 1, i)])
            stickers.append(dict(face=fi, kind="k", poly=corner))
            # edge piece on edge i
            edge = np.array([on_edge(i, i - 1), on_edge(i, i + 1), X(i, i + 1), X(i - 1, i)])
            stickers.append(dict(face=fi, kind="e", poly=edge))
    for s in stickers:
        s["cent"] = s["poly"].mean(axis=0)
    return stickers


STICKERS = build_stickers()
CENTS = np.array([s["cent"] for s in STICKERS])
NS = len(STICKERS)

# Depth of the layer cut: plane parallel to a face passing through its neighbours' cut lines.
# Compute from face 0's neighbour stickers: the cut line on a neighbour is the line between the
# strip and the rest. Equivalent: dot value of the edge-piece inner corner on a neighbour.
def _cut_depth():
    n = NARR[0]
    # dot values of all centroids; the layer = face + 15 neighbour stickers (3 per neighbour)
    dots = np.sort(CENTS @ n)[::-1]
    # 11 on face, then 15 strip stickers, then the rest
    return (dots[25] + dots[26]) / 2


CUT_D = _cut_depth()


def layer_mask(fi):
    return CENTS @ NARR[fi] > CUT_D


def perm_for(R, mask):
    """Permutation p such that new_state[p[i]] = state[i] for sticker i moved by R if mask."""
    newc = CENTS.copy()
    newc[mask] = CENTS[mask] @ R.T
    # match to nearest original centroid
    d = ((newc[:, None, :] - CENTS[None, :, :]) ** 2).sum(-1)
    p = d.argmin(1)
    assert len(set(p)) == NS, "bad permutation"
    return p


def apply(state, p):
    new = np.empty_like(state)
    new[p] = state
    return new


if __name__ == "__main__":
    print(len(VERTS), NS, CUT_D)
    for f in FACE_NAMES:
        print(f, layer_mask(FACE_NAMES.index(f)).sum())
