"""A stickerless speed cube: solid coloured pieces with bevelled edges, square corners, D-shaped edge pieces and
rounded centres, so the dark mechanism shows in the four gaps around each centre.

Same painter's algorithm as render3d (slabs back to front, faces culled), but every visible piece face is a small
bevelled solid: a flat top plus rings of quads that round over to its neighbours. Lighting is per quad.
"""
import numpy as np
from PIL import Image, ImageDraw

from reconkit.render.camera3d import rot

from .model import FACES, STICKERS
from .render3d import NORMALS, POS, CubeRenderer, _square

COLORS = {"W": (246, 247, 250), "Y": (255, 221, 22), "R": (232, 32, 48), "O": (255, 138, 28),
          "G": (22, 184, 84), "B": (32, 88, 226)}
MECHANISM = (13, 13, 16)
STEEPEST = np.radians(78)              # how far a bevel turns down into the seam between two pieces
RINGS = 3
EDGE_CURVE = 0.29                      # radius of an edge piece's two inner corners, as a share of a piece
CENTER_POWER = 3.2                     # centre outline: 2 = circle, higher = squarer


def _arc(cx, cy, r, a0, a1, n):
    """Rounded corner: [(x, y, outward angle, None)]."""
    return [(cx + r * np.cos(a), cy + r * np.sin(a), a, None) for a in np.linspace(a0, a1, n)]


def _point(x, y, a0, a1):
    """Pointed corner where a seam meets the cube's outer edge: the bevels of its two sides run on until they
    meet in a mitre, so that neighbouring pieces close up there. Last value: the direction of the other side."""
    return [(x, y, a0, a1), (x, y, a1, a0)]


def _outline(kind, bevel):
    """Outline of a piece face's flat top in a unit cell centred on 0, as (x, y, outward angle, mitre), counter-clockwise.
    Corner pieces have their two outer sides at +x and +y, edge pieces their outer side at +y."""
    e = 0.5 - bevel                    # where the flat top ends
    q = np.pi / 2
    if kind == "corner":
        r = 0.035                      # nearly square; the outermost corner is a point the bevel fans around
        return (_arc(e, e, 0, 0, q, 5) + _point(-e, e, q, 2 * q)
                + _arc(-e + r, -e + r, r, 2 * q, 3 * q, 5) + _point(e, -e, 3 * q, 4 * q))
    if kind == "edge":                 # straight outside, rounded toward the centre
        w = EDGE_CURVE
        inner = _arc(-e + w, -e + w, w, 2 * q, 3 * q, 20) + _arc(e - w, -e + w, w, 3 * q, 4 * q, 20)
        return _point(e, e, 0, q) + _point(-e, e, q, 2 * q) + inner
    out = []                           # centre: between a circle and a square
    p = CENTER_POWER
    for a in np.linspace(0, 4 * q, 72, endpoint=False):
        c, s = np.cos(a), np.sin(a)
        k = e / (abs(c) ** p + abs(s) ** p) ** (1 / p)
        g = np.array([np.sign(c) * abs(c) ** (p - 1), np.sign(s) * abs(s) ** (p - 1)])
        out.append((k * c, k * s, np.arctan2(g[1], g[0]), None))
    return out


class StickerlessRenderer(CubeRenderer):
    def __init__(self, colors, camera, size=1.0, bevel=0.075, gloss=95.0, ambient=0.84, diffuse=0.20):
        """bevel: radius of the rounded piece edges, as a share of a piece; gloss: strength of the highlights;
        ambient/diffuse: brighter and more even than the stickered cube, as white plastic would look grey otherwise."""
        super().__init__(colors, camera, size=size, core=MECHANISM)
        self.gloss, self.ambient, self.diffuse = gloss, ambient, diffuse
        self.top, self.quads, self.quad_n, self.quad_ao = [], [], [], []
        for p, f in STICKERS:
            self._build(np.array(p), *FACES[f], bevel)
        self.inner = inner = size - 0.8 * bevel * self.unit
        self.wide = inner + 0.4 * bevel * self.unit            # still inside the rounded edges; closes the seam ends

    def _floor(self, a, s, axis, lo, hi):
        """The dark mechanism under one outer face of a slab: an octagon, so its corners stay inside the pieces."""
        lim = {k: (-self.wide, self.wide) for k in range(3)}
        if axis is not None:
            lim[axis] = (lo - 0.5) * self.unit if lo > -1 else -self.wide, (hi + 0.5) * self.unit if hi < 1 else self.wide
        i, j = (a + 1) % 3, (a + 2) % 3
        (x0, x1), (y0, y1), c = lim[i], lim[j], self.wide - self.inner
        out = np.zeros((8, 3))
        out[:, a] = s * self.inner
        out[:, i] = x0 + c, x1 - c, x1, x1, x1 - c, x0 + c, x0, x0
        out[:, j] = y0, y0, y0 + c, y1 - c, y1, y1, y1 - c, y0 + c
        return out

    def _build(self, pos, a, s, bevel):
        """Geometry of one piece face: flat top polygon, bevel quads with normals and seam darkening."""
        u, h = self.unit, self.h
        i, j = [k for k in range(3) if k != a]
        pi, pj = pos[i], pos[j]
        kind = {0: "center", 1: "edge", 2: "corner"}[abs(pi) + abs(pj)]
        out = self.outline(kind, bevel)
        xy = np.array([o[:2] for o in out])
        d = np.array([(np.cos(o[2]), np.sin(o[2])) for o in out])
        mitre = np.array([(0, 0) if o[3] is None else (np.cos(o[3]), np.sin(o[3])) for o in out])
        if kind == "corner":
            m = np.array([[pi, 0], [0, pj]], float)
        elif kind == "edge":           # +y of the template is the way out of the cube
            m = np.array([[0, pi], [1, 0]], float) if pi else np.array([[1, 0], [0, pj]], float)
        else:
            m = np.eye(2)
        xy, d, mitre = xy @ m.T, d @ m.T, mitre @ m.T
        # the bevel stops where the neighbouring face of the same piece takes over (45 degrees along a cube edge)
        steep = np.full(len(d), STEEPEST)
        for k, side in ((0, pi), (1, pj)):
            if side:
                along = d[:, k] * side
                at_rim = (xy[:, k] * side > 0.5 - bevel - 0.036) & (along > 1e-6)
                steep[at_rim] = np.minimum(steep[at_rim], np.arctan(1 / along[at_rim]))
        r = bevel * u
        n3 = np.eye(3)[a] * s
        T = np.zeros((2, 3))
        T[0, i] = T[1, j] = 1
        base = np.array(pos, float) * u
        base[a] = s * (h - r)
        flat, dirs = base + (xy * u) @ T, d @ T
        rings, normals = [], []
        for k in range(RINGS + 1):
            th = (steep * k / RINGS)[:, None]
            nn = np.cos(th) * n3 + np.sin(th) * dirs
            rings.append(flat + r * (nn + np.minimum(np.sin(th), np.cos(th)) * (mitre @ T)))
            normals.append(nn)
        nxt = np.roll(np.arange(len(d)), -1)
        quads, qn, ao = [], [], []
        for k in range(RINGS):
            quads.append(np.stack([rings[k], rings[k][nxt], rings[k + 1][nxt], rings[k + 1]], 1))
            nn = normals[k] + normals[k][nxt] + normals[k + 1] + normals[k + 1][nxt]
            qn.append(nn / np.linalg.norm(nn, axis=1, keepdims=True))
            depth = np.clip((steep * (k + 0.5) / RINGS - np.radians(30)) / np.radians(48), 0, 1)
            ao.append(1 - 0.42 * depth * (steep > np.radians(60)))
        # deepest ring first, so the parts nearer the top are drawn over it
        self.top.append(rings[0])
        self.quads.append(np.concatenate(quads[::-1]))
        self.quad_n.append(np.concatenate(qn[::-1]))
        self.quad_ao.append(np.concatenate(ao[::-1]))

    def outline(self, kind, bevel):
        return _outline(kind, bevel)

    def _gaps(self, colors, a, sign, axis, lo, hi, project, fill, M):
        """What shows between the pieces of one outer face."""
        fill(project(self._floor(a, sign, axis, lo, hi), M), MECHANISM)

    # ------------------------------------------------------------------ lighting
    def _shade(self, cam, col, n, k=1.0, gloss=20.0):
        """col lit at normals n (N x 3): diffuse plus a tight highlight, k = seam darkening."""
        n = np.atleast_2d(n)
        half = cam.light + cam.eye_dir
        half = half / np.linalg.norm(half)
        diff = self.ambient + self.diffuse * np.clip(n @ cam.light, 0, None)
        spec = gloss * np.clip(n @ half, 0, None) ** 40 + 10 * np.clip(n @ cam.eye_dir, 0, None) ** 8
        c = np.asarray(col, float) * diff[:, None] + spec[:, None]
        return np.clip(c * np.reshape(k, (-1, 1)), 0, 255).astype(int)

    # ------------------------------------------------------------------ drawing
    def _caps(self, axis, at, sign, layer, colors, M, cam, fill, project):
        """The cut through the cube seen when a layer is turned: dark inside, coloured plastic around the rim."""
        n = np.eye(3)[axis] * sign
        u, h = self.unit, self.inner
        c = np.eye(3)[axis] * at
        face = _square(c, axis, h)
        if not cam.facing(M @ n, M @ c):
            return
        fill(project(face, M), MECHANISM)
        i, j = (axis + 1) % 3, (axis + 2) % 3
        lit = M @ n
        for a in (-1, 0, 1):                                   # the pieces behind the cut
            for b in (-1, 0, 1):
                if a or b:
                    q = _square(c + np.eye(3)[i] * a * u * 0.93 + np.eye(3)[j] * b * u * 0.93, axis, u * 0.40)
                    fill(project(q, M), (29, 29, 34))
        w = 0.13 * u
        h -= 0.015 * u                                         # the shell stays below the mechanism's surface, or it
                                                               # would show as a line in the gaps around the centres
        for k, (p, _) in enumerate(STICKERS):                  # shell of every outer face of this layer
            f = NORMALS[k]
            if p[axis] != layer or f[axis]:
                continue
            side = 3 - axis - int(np.argmax(np.abs(f)))        # the other in-plane axis
            t = np.eye(3)[side]
            lo, hi = (p[side] - 0.5) * u, (p[side] + 0.5) * u
            lo, hi = max(lo + 0.02 * u, -h), min(hi - 0.02 * u, h)
            il, ih = (lo + w if p[side] == -1 else lo), (hi - w if p[side] == 1 else hi)
            strip = np.array([c + f * h + t * lo, c + f * h + t * hi, c + f * (h - w) + t * ih, c + f * (h - w) + t * il])
            fill(project(strip, M), tuple(self._shade(cam, self.colors[colors[k]], lit, 0.80)[0]))

    def draw(self, colors, P, turn, frac, box, ss, scale=1.0, cam=None):
        cam = cam or self.cam
        img = Image.new("RGBA", (box * ss, box * ss), (0, 0, 0, 0))
        dr = ImageDraw.Draw(img)

        def project(pts, M):
            return [tuple(q) for q in cam.project(pts @ M.T, box, ss, scale)]

        def fill(pts, color):
            """Convex polygon as triangles: PIL draws stray lines and pinholes for very thin polygons."""
            for a, b in zip(pts[1:], pts[2:]):
                dr.polygon([pts[0], a, b], fill=color)

        def pieces(idx, M):
            for i in sorted(idx, key=lambda i: -np.linalg.norm(cam.eye - M @ self.top[i].mean(0))):
                q, n = self.quads[i], self.quad_n[i] @ M.T
                w = q @ M.T
                seen = np.einsum("ij,ij->i", n, cam.eye - w.mean(1)) > 0
                if not seen.any():
                    continue
                col = self.colors[colors[i]]
                fills = self._shade(cam, col, n[seen], self.quad_ao[i][seen], self.gloss)
                xy = cam.project(w[seen].reshape(-1, 3), box, ss, scale).reshape(-1, 4, 2)
                for pts, c in zip(xy, fills):
                    fill([tuple(v) for v in pts], tuple(c))
                nw = M @ NORMALS[i]
                if cam.facing(nw, M @ self.top[i].mean(0)):
                    top = project(self.top[i], M)
                    fill([tuple(np.mean(top, 0))] + top + top[:1], tuple(self._shade(cam, col, nw)[0]))

        def slab(lo, hi, axis, M, caps):
            idx = range(len(STICKERS)) if axis is None else np.where((POS[:, axis] >= lo) & (POS[:, axis] <= hi))[0]
            front = [cam.facing(M @ NORMALS[i], M @ self.top[i].mean(0)) for i in idx]
            pieces([i for i, f in zip(idx, front) if not f], M)      # only their rounded rims show, behind the rest
            for at, sign, layer in caps:
                self._caps(axis, at, sign, layer, colors, M, cam, fill, project)
            for a, sign in FACES.values():                     # the dark mechanism behind the gaps
                if a == axis and (hi if sign > 0 else -lo) < 1:
                    continue                                   # that side is the cut, not an outer face
                pts = self._floor(a, sign, axis, lo, hi)
                if cam.facing(M @ (np.eye(3)[a] * sign), M @ pts.mean(0)):
                    self._gaps(colors, a, sign, axis, lo, hi, project, fill, M)
            pieces([i for i, f in zip(idx, front) if f], M)

        if turn is None or len(turn[1]) == 3:
            slab(-1, 1, None, P if turn is None else P @ rot(np.eye(3)[turn[0]], turn[2] * frac), [])
        else:
            axis, layers, angle = turn
            Mt = P @ rot(np.eye(3)[axis], angle * frac)
            for lo, hi, moving in self.slabs(axis, layers, P, cam):
                caps = []
                if lo > -1:
                    caps.append(((lo - 0.5) * self.unit, -1, lo))
                if hi < 1:
                    caps.append(((hi + 0.5) * self.unit, 1, hi))
                slab(lo, hi, axis, Mt if moving else P, caps)
        return img.resize((box, box), Image.LANCZOS)

    def slabs(self, axis, layers, P, cam):
        """[(lo, hi, moving)] back to front: neighbouring layers that move together are one slab."""
        eye = float(cam.eye @ (P @ np.eye(3)[axis]))
        out = []
        for k in (-1, 0, 1):
            if out and out[-1][2] == (k in layers):
                out[-1][1] = k
            else:
                out.append([k, k, k in layers])

        def distance(s):
            lo, hi = (s[0] - 0.5) * self.unit, (s[1] + 0.5) * self.unit
            return max(lo - eye, eye - hi, 0.0)
        return sorted(out, key=distance, reverse=True)
