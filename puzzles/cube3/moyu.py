"""The MoYu version of the stickerless cube: vivid colours, square-ish centres with rounded corners, edge pieces with
small curves toward the centre, softly rounded corner pieces, thin seams. The pieces are coloured all the way
through, so the gaps around the centre show a dark shade of each piece's own colour instead of black.

Colours and proportions are measured from MoYu's product picture of the colour scheme.
"""
import numpy as np

from .model import FACES, STICKERS
from .render3d import _square
from .stickerless import StickerlessRenderer, _arc, _point

COLORS = {"W": (246, 246, 246), "Y": (236, 242, 26), "R": (246, 50, 59), "O": (255, 145, 13),
          "G": (49, 202, 2), "B": (54, 160, 212)}
DEEP = {"W": (112, 112, 114), "Y": (128, 84, 0), "R": (150, 0, 8), "O": (140, 14, 6),
        "G": (6, 98, 0), "B": (4, 88, 138)}                    # plastic down in the gaps
CORNER_CURVE = 0.085                   # inner corner of a corner piece, as a share of a piece
EDGE_CURVE = 0.165                     # the two inner corners of an edge piece
CENTER_CURVE = 0.235                   # centre piece
CENTER_BULGE = 0.012                   # its sides are not quite straight

GAP_CORNERS = ((-1, -1), (1, -1), (1, 1), (-1, 1))


class MoyuRenderer(StickerlessRenderer):
    def __init__(self, colors, camera, size=1.0):
        super().__init__(colors, camera, size=size, bevel=0.045, gloss=60.0, ambient=0.90, diffuse=0.13)

    def outline(self, kind, bevel):
        e, q = 0.5 - bevel, np.pi / 2
        if kind == "corner":
            r = CORNER_CURVE
            return (_arc(e, e, 0, 0, q, 5) + _point(-e, e, q, 2 * q)
                    + _arc(-e + r, -e + r, r, 2 * q, 3 * q, 12) + _point(e, -e, 3 * q, 4 * q))
        if kind == "edge":
            r = EDGE_CURVE
            return (_point(e, e, 0, q) + _point(-e, e, q, 2 * q)
                    + _arc(-e + r, -e + r, r, 2 * q, 3 * q, 18) + _arc(e - r, -e + r, r, 3 * q, 4 * q, 18))
        r, b = CENTER_CURVE, CENTER_BULGE                      # four corner arcs joined by slightly bulging sides
        c, half = e - b - r, np.arctan(2 * b / (e - r))
        out = []
        for k in range(4):
            sx, sy = ((1, 1), (-1, 1), (-1, -1), (1, -1))[k]
            out += _arc(sx * c, sy * c, r, k * q + half, (k + 1) * q - half, 16)
            for s in np.linspace(-1, 1, 9)[1:-1]:              # the side after this corner
                out.append(self._side(k, s, c, r, b, half))
        return out

    @staticmethod
    def _side(k, s, c, r, b, half):
        """Point s (-1 .. 1) along the bulging side between corner k and the next one."""
        q = np.pi / 2
        x0, h0 = c + r * np.sin(half), c + r * np.cos(half)    # where the arc ends, seen with the side on top
        x, y = -s * x0, h0 + b * (1 - s * s)
        a, turn = q + s * half, k * q
        return (x * np.cos(turn) - y * np.sin(turn), x * np.sin(turn) + y * np.cos(turn), a + turn, None)

    def _gaps(self, colors, a, sign, axis, lo, hi, project, fill, M):
        super()._gaps(colors, a, sign, axis, lo, hi, project, fill, M)
        n = np.eye(3)[a] * sign
        for i, (p, f) in enumerate(STICKERS):
            if FACES[f] != (a, sign) or (axis is not None and not lo <= p[axis] <= hi):
                continue
            c = np.array(p, float) * self.unit * 0.985         # stay inside the rounded outer edges
            c[a] = 0
            deep = DEEP.get(colors[i], (13, 13, 16))
            fill(project(_square(c + n * self.inner, a, self.unit / 2), M), deep)
            for b0, b1 in GAP_CORNERS:                         # darkest in the middle of a gap
                j, k = (a + 1) % 3, (a + 2) % 3
                if abs(p[j] + b0) == 2 or abs(p[k] + b1) == 2:
                    continue                                   # an outer corner of the face
                e0, e1 = np.eye(3)[j] * b0 * self.unit, np.eye(3)[k] * b1 * self.unit
                tip = c + n * self.inner + (e0 + e1) / 2
                for t, dark in ((0.10, 0.72), (0.06, 0.48)):
                    fill(project(np.array([tip, tip - t * e0, tip - t * e1]), M), tuple(int(v * dark) for v in deep))
