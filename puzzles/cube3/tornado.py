"""The QiYi Tornado V3 look of the stickerless cube (the Angstrom Tornado of the 4.11 Roux solve): very vivid, evenly
lit colours, almost square corner pieces, edge pieces whose inner side is one wide curve, barrel-shaped centres, thin
seams, and gaps deep enough to see the coloured walls of the pieces with warm, light plastic at the bottom.

Outlines and colours are measured from a product picture showing the yellow, green and orange faces (straightened
first); red, blue and white are chosen to match.
"""
import numpy as np

from .model import FACES, STICKERS
from .render3d import _square
from .stickerless import StickerlessRenderer, _arc, _point

COLORS = {"W": (250, 250, 250), "Y": (255, 243, 0), "R": (238, 22, 30), "O": (255, 132, 8),
          "G": (0, 178, 4), "B": (0, 84, 222)}
DEEP = {"W": (158, 148, 138), "Y": (190, 142, 8), "R": (124, 26, 14), "O": (206, 88, 0),
        "G": (112, 82, 54), "B": (74, 70, 92)}                 # bottom of the gaps
CORNER_CURVE = 0.095                   # inner corner of a corner piece, as a share of a piece
EDGE_DEPTH, EDGE_POWER = 0.29, 2.7     # inner side of an edge piece: half a superellipse, this deep
CENTER_POWER = 2.55                    # centre outline: 2 = circle, higher = squarer
WALL = 0.20                            # how far down the walls in the gaps can be seen, as a share of a piece
SHEEN = 0.18                           # soft white reflection on faces that look up; the rims keep the full colour


def _super(a, b, p, angles):
    """Points of the superellipse |x/a|^p + |y/b|^p = 1 as (x, y, outward angle, None)."""
    out = []
    for t in angles:
        c, s = np.cos(t), np.sin(t)
        k = (abs(c) ** p + abs(s) ** p) ** (-1 / p)
        x, y = k * c, k * s
        g = np.sign(x) * abs(x) ** (p - 1) / a, np.sign(y) * abs(y) ** (p - 1) / b
        out.append((a * x, b * y, np.arctan2(g[1], g[0]) % (2 * np.pi), None))
    return out


class TornadoRenderer(StickerlessRenderer):
    def __init__(self, colors, camera, size=1.0):
        super().__init__(colors, camera, size=size, bevel=0.048, gloss=70.0, ambient=0.95, diffuse=0.06)
        self.deep = {tuple(colors[c]): np.array(v, float) for c, v in DEEP.items() if c in colors}

    def outline(self, kind, bevel):
        e, q = 0.5 - bevel, np.pi / 2
        if kind == "corner":
            r = CORNER_CURVE
            return (_arc(e, e, 0, 0, q, 5) + _point(-e, e, q, 2 * q)
                    + _arc(-e + r, -e + r, r, 2 * q, 3 * q, 12) + _point(e, -e, 3 * q, 4 * q))
        if kind == "edge":
            c = -e + EDGE_DEPTH
            inner = _super(e, EDGE_DEPTH, EDGE_POWER, np.linspace(2 * q + 1e-3, 4 * q - 1e-3, 48))
            return _point(e, e, 0, q) + _point(-e, e, q, 2 * q) + [(x, y + c, a, m) for x, y, a, m in inner]
        return _super(e, e, CENTER_POWER, np.linspace(0, 4 * q, 80, endpoint=False))

    def _build(self, pos, a, s, bevel):
        """The usual bevelled piece face, plus the walls that go down into the gaps next to a centre."""
        super()._build(pos, a, s, bevel)
        n = len(self.top[-1])
        rim = self.quads[-1][:n]                               # the deepest ring of the bevel comes first
        p, p2 = rim[:, 3], rim[:, 2]
        out = self.quad_n[-1][:n].copy()
        out[:, a] = 0
        out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
        n3 = np.eye(3)[a] * s
        i, j = [k for k in range(3) if k != a]

        def depth(v):                                          # full in the gaps, nothing along the seams
            d = np.hypot(np.abs(v[:, i]) / self.unit - 0.5, np.abs(v[:, j]) / self.unit - 0.5)
            return (WALL * self.unit * np.clip((0.40 - d) / 0.12, 0, 1))[:, None] * n3
        d, d2 = depth(p), depth(p2)
        quads, normals, ao = [], [], []
        for t0, t1, dark in ((0.75, 1.0, 0.40), (0.5, 0.75, 0.55), (0.25, 0.5, 0.70), (0.0, 0.25, 0.82)):
            quads.append(np.stack([p - d * t0, p2 - d2 * t0, p2 - d2 * t1, p - d * t1], 1))
            normals.append(out)
            ao.append(np.full(n, dark))
        keep = np.tile((np.abs(d) + np.abs(d2)).sum(1) > 1e-6, len(quads))
        self.quads[-1] = np.concatenate([np.concatenate(quads)[keep], self.quads[-1]])
        self.quad_n[-1] = np.concatenate([np.concatenate(normals)[keep], self.quad_n[-1]])
        self.quad_ao[-1] = np.concatenate([np.concatenate(ao)[keep], self.quad_ao[-1]])

    def _gaps(self, colors, a, sign, axis, lo, hi, project, fill, M):
        super()._gaps(colors, a, sign, axis, lo, hi, project, fill, M)
        n, j, k = np.eye(3)[a] * sign, (a + 1) % 3, (a + 2) % 3
        gap = {}                                               # floor of each gap: the mix of the four pieces around it
        for i, (p, f) in enumerate(STICKERS):
            if FACES[f] == (a, sign):
                for b0 in (-1, 1):
                    for b1 in (-1, 1):
                        key = 2 * p[j] + b0, 2 * p[k] + b1
                        if max(map(abs, key)) == 1:
                            gap.setdefault(key, []).append(DEEP.get(colors[i], (13, 13, 16)))
        for (g0, g1), around in gap.items():
            t = np.zeros(3)
            t[j], t[k] = g0 * self.unit / 2, g1 * self.unit / 2
            sq = _square(t + n * self.inner, a, 0.5 * self.unit)
            if axis is not None and axis != a:                 # only the part that belongs to this slab
                lim = (lo - 0.5) * self.unit, (hi + 0.5) * self.unit
                sq[:, axis] = np.clip(sq[:, axis], *lim)
                if np.ptp(sq[:, axis]) < 1e-6:
                    continue
            fill(project(sq, M), tuple(int(v) for v in np.mean(around, 0)))

    def _shade(self, cam, col, n, k=1.0, gloss=20.0):
        out = super()._shade(cam, col, n, 1.0, gloss)
        if np.ndim(k):                                         # rims and walls: deeper = closer to the warm gap colour
            k = np.reshape(k, (-1, 1))
            return (out * k + 0.62 * self.deep.get(tuple(col), np.zeros(3)) * (1 - k)).astype(int)
        if k != 1.0:                                           # the cut through a turning cube
            return (out * k).astype(int)
        up = float(np.clip(np.atleast_2d(n)[0, 1], 0, 1)) ** 2 * SHEEN
        return (out + (255 - out) * up).astype(int)
