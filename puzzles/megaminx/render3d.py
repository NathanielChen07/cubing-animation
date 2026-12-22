"""Painter's-algorithm renderer for the megaminx (PIL polygons, supersampled).

A turn splits the puzzle into two convex groups (the turning layer and the rest), each with a
black cap at the cut. The group on the camera's side of the cut is drawn last; back faces are culled.
"""
import numpy as np
from PIL import Image, ImageDraw

from reconkit.render.camera3d import Camera

from .geometry import NARR, NS, STICKERS, VERTS, layer_mask, rot

EDGES = []
_dmin = min(np.linalg.norm(VERTS[i] - VERTS[j]) for i in range(20) for j in range(i + 1, 20))
for _i in range(20):
    for _j in range(_i + 1, 20):
        if abs(np.linalg.norm(VERTS[_i] - VERTS[_j]) - _dmin) < 1e-6:
            EDGES.append((_i, _j))

CELL = np.array([s["poly"] for s in STICKERS], dtype=object)
STK_FACE = np.array([s["face"] for s in STICKERS])
MASKS = [layer_mask(i) for i in range(12)]
# true depth of the cut plane (through the cut lines on the neighbouring faces)
CAP_D = min(v @ NARR[0] for i in np.where(MASKS[0])[0] if STICKERS[i]["face"] != 0 for v in STICKERS[i]["poly"])


def _inset(poly, n, c, g):
    """Shrink a planar polygon by a constant distance g (even gaps between stickers)."""
    k = len(poly)
    lines = []
    for i in range(k):
        a, b = poly[i], poly[(i + 1) % k]
        m = np.cross(n, b - a)
        m /= np.linalg.norm(m)
        if (c - a) @ m < 0:
            m = -m
        lines.append((a + g * m, b - a))
    out = []
    for i in range(k):
        (p1, d1), (p2, d2) = lines[i - 1], lines[i]
        A = np.array([d1, -d2]).T
        ts, *_ = np.linalg.lstsq(A, p2 - p1, rcond=None)
        out.append(p1 + ts[0] * d1)
    return np.array(out)


def cap_polygon(fi):
    n = NARR[fi]
    pts = []
    for i, j in EDGES:
        a, b = VERTS[i] @ n - CAP_D, VERTS[j] @ n - CAP_D
        if a * b < 0:
            t = a / (a - b)
            pts.append(VERTS[i] + t * (VERTS[j] - VERTS[i]))
    pts = np.array(pts)
    c = pts.mean(0)
    ref = pts[0] - c
    ref2 = np.cross(n, ref)
    ang = np.arctan2((pts - c) @ ref2, (pts - c) @ ref)
    return pts[np.argsort(ang)]


CAPS = [cap_polygon(i) for i in range(12)]


class MinxRenderer:
    def __init__(self, colors, camera: Camera = None, gap=0.022, plastic=(16, 16, 16), core=(10, 10, 10)):
        self.colors = colors
        self.cam = camera or Camera()
        self.inset = [_inset(s["poly"], NARR[s["face"]], s["cent"], gap) for s in STICKERS]
        self.plastic, self.core = plastic, core

    def draw(self, colors, P, move, frac, box, ss, scale=1.0):
        """colors: per-sticker letters. P: presentation rotation (3x3).
        move: dict(plane, side, axis, angle) for a layer turn, or dict(kind="rot", slerp=f) for a whole-puzzle turn."""
        cam = self.cam
        img = Image.new("RGBA", (box * ss, box * ss), (0, 0, 0, 0))
        dr = ImageDraw.Draw(img)
        eye = cam.eye

        def draw_group(idx, M, caps):
            for poly, normal in caps:
                nw = M @ normal
                pw = poly @ M.T
                if nw @ (eye - pw.mean(0)) <= 0:
                    continue
                dr.polygon([tuple(p) for p in cam.project(pw, box, ss, scale)], fill=self.core)
            for i in idx:
                nw = M @ NARR[STK_FACE[i]]
                cw = M @ STICKERS[i]["cent"]
                if nw @ (eye - cw) <= 0:
                    continue
                dr.polygon([tuple(p) for p in cam.project(CELL[i] @ M.T, box, ss, scale)], fill=self.plastic)
                dr.polygon([tuple(p) for p in cam.project(self.inset[i] @ M.T, box, ss, scale)],
                           fill=cam.shade(self.colors[colors[i]], nw))

        if move is None or move.get("kind") == "rot":
            M = P
            if move is not None:
                M = P @ move["slerp"](frac)
            draw_group(range(NS), M, [])
        else:
            fi, side = move["plane"], move["side"]
            mask = MASKS[fi]
            Rp = rot(move["axis"], move["angle"] * frac)
            plus = np.where(mask)[0]
            minus = np.where(~mask)[0]
            n = NARR[fi]
            cap_plus = [(CAPS[fi], -n)]   # bottom of the layer
            cap_minus = [(CAPS[fi], n)]   # top of the remainder
            Mplus = P @ (Rp if side > 0 else np.eye(3))
            Mminus = P @ (Rp if side < 0 else np.eye(3))
            cam_plus = (P @ n) @ eye > CAP_D
            groups = [(minus, Mminus, cap_minus), (plus, Mplus, cap_plus)]
            if not cam_plus:
                groups.reverse()
            for g in groups:
                draw_group(*g)
        return img.resize((box, box), Image.LANCZOS)
