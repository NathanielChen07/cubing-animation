"""Painter's-algorithm renderer for the 3x3 (PIL polygons, supersampled).

A turn moves one or two adjacent slabs of the cube. Slabs are drawn back to front along the turning
axis, each with a black cap where it meets a slab at a different angle; back faces are culled.
"""
import numpy as np
from PIL import Image, ImageDraw

from reconkit.render.camera3d import Camera, rot

from .model import FACES, NORMAL, STICKERS

NORMALS = np.array([NORMAL[f] for _, f in STICKERS], float)
POS = np.array([p for p, _ in STICKERS])


def _square(center, axis, half):
    """Square of the given half-width around `center`, perpendicular to `axis`."""
    i, j = (axis + 1) % 3, (axis + 2) % 3
    out = np.tile(np.asarray(center, float), (4, 1))
    for k, (a, b) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1))):
        out[k, i] += a * half
        out[k, j] += b * half
    return out


class CubeRenderer:
    def __init__(self, colors, camera: Camera, size=1.0, gap=0.024, plastic=(16, 16, 16), core=(10, 10, 10)):
        """size: half the cube's edge length; gap: black border around each sticker."""
        self.colors, self.cam, self.h = colors, camera, size
        self.unit = u = 2 * size / 3
        self.cells, self.faces = [], []
        for p, f in STICKERS:
            a, s = FACES[f]
            c = np.array(p, float) * u
            c[a] = s * size
            self.cells.append(_square(c, a, u / 2))
            self.faces.append(_square(c, a, u / 2 - gap))
        self.plastic, self.core = plastic, core

    def draw(self, colors, P, turn, frac, box, ss, scale=1.0, cam=None):
        """colors: per-sticker letters; P: presentation rotation; turn: (axis, layers, angle) or None."""
        cam = cam or self.cam
        img = Image.new("RGBA", (box * ss, box * ss), (0, 0, 0, 0))
        dr = ImageDraw.Draw(img)

        def poly(pts, M, fill):
            dr.polygon([tuple(q) for q in cam.project(pts @ M.T, box, ss, scale)], fill=fill)

        def draw_slab(idx, M, caps):
            for pts, n in caps:
                if cam.facing(M @ n, M @ pts.mean(0)):
                    poly(pts, M, self.core)
            for i in idx:
                n = M @ NORMALS[i]
                if cam.facing(n, M @ self.cells[i].mean(0)):
                    poly(self.cells[i], M, self.plastic)
                    poly(self.faces[i], M, cam.shade(self.colors[colors[i]], n))

        if turn is None or len(turn[1]) == 3:
            M = P if turn is None else P @ rot(np.eye(3)[turn[0]], turn[2] * frac)
            draw_slab(range(len(STICKERS)), M, [])
        else:
            axis, layers, angle = turn
            e = np.eye(3)[axis]
            Mt = P @ rot(e, angle * frac)
            eye = float(cam.eye @ (P @ e))                       # camera position along the turning axis
            slabs = []                                           # merge neighbouring layers that move together
            for k in (-1, 0, 1):
                moving = k in layers
                if slabs and slabs[-1][2] == moving:
                    slabs[-1][1] = k
                else:
                    slabs.append([k, k, moving])

            def distance(s):
                lo, hi = (s[0] - 0.5) * self.unit, (s[1] + 0.5) * self.unit
                return max(lo - eye, eye - hi, 0.0)

            for lo, hi, moving in sorted(slabs, key=distance, reverse=True):
                caps = []
                if lo > -1:
                    caps.append((_square(e * (lo - 0.5) * self.unit, axis, self.h), -e))
                if hi < 1:
                    caps.append((_square(e * (hi + 0.5) * self.unit, axis, self.h), e))
                idx = np.where((POS[:, axis] >= lo) & (POS[:, axis] <= hi))[0]
                draw_slab(idx, Mt if moving else P, caps)
        return img.resize((box, box), Image.LANCZOS)
