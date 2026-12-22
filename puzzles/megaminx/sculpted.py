"""A stickerless megaminx with sculpted pieces: coloured plastic with rounded edges, a raised rim around a recessed
panel on every piece, and small openings where the pieces meet.

Unlike render3d (flat polygons, painter's algorithm) this is a triangle mesh drawn with a depth buffer and lit per
pixel. Everything about a piece face is a cross-section swept around its outline: walls down into the seam, a rounded
edge, the rim, the step down to the panel. Lengths are in scene units (the puzzle's inradius is 1, a full edge 0.90).
"""
import numpy as np
from numba import njit
from PIL import Image

from .geometry import NARR, STICKERS, VERTS, face_polygon, rot
from .render3d import CAP_D, CAPS, MASKS

GAP = 0.0035            # each piece keeps this far from the cut
ROUND = 0.019           # radius of the rounded piece edges
RIM = {"c": 0.036, "k": 0.032, "e": 0.025}            # flat width of the raised rim (centres, corners, edges)
STEP, DEPTH = 0.018, 0.0135                # the slope from the rim to the panel: its width and height
WALL = 0.24             # how far the coloured plastic goes down between the pieces
FLOOR = 0.935           # inradius of the inner parts seen through the openings
CORE = 0.86             # radius of the dark ball inside: any turned layer still covers it
CAP = 0.0015            # the dark inside of a cut lies this far behind it, just under the pieces' walls
ARC = 9                 # points per rounded outline corner
MECHANISM = (24, 24, 28)
REACH = np.linalg.norm(VERTS[0]) + 0.001      # farthest point of the puzzle from its middle


# ------------------------------------------------------------------ one piece face
def _clip(poly, n, d):
    """The part of a convex polygon (rows: x y z ...) with xyz . n >= d; other columns are interpolated."""
    s = poly[:, :3] @ n - d
    out = []
    for i in range(len(poly)):
        j = (i + 1) % len(poly)
        if s[i] >= 0:
            out.append(poly[i])
        if (s[i] > 0) != (s[j] > 0) and s[i] != s[j]:
            out.append(poly[i] + s[i] / (s[i] - s[j]) * (poly[j] - poly[i]))
    return np.array(out)


def _fan(poly):
    return [np.stack([poly[0], poly[i], poly[i + 1]]) for i in range(1, len(poly) - 1)]


def _outline(poly, n, insets, radii):
    """A polygon (counter-clockwise) with every side moved in by its own inset and rounded corners.
    Returns points and outward in-plane directions, ARC per corner, starting with corner 0."""
    k = len(poly)
    c = poly.mean(0)
    m = np.array([np.cross(poly[(i + 1) % k] - poly[i], n) for i in range(k)])      # outward normal of side i
    m /= np.linalg.norm(m, axis=1, keepdims=True)
    off = np.array([(poly[i] - c) @ m[i] - insets[i] for i in range(k)])
    V = np.array([c + np.linalg.lstsq(np.array([m[i - 1], m[i], n]), np.array([off[i - 1], off[i], 0.0]),
                                      rcond=None)[0] for i in range(k)])
    side = np.linalg.norm(np.roll(V, -1, 0) - V, axis=1)
    pts, dirs = [], []
    for i in range(k):
        half = 0.5 * (np.pi - np.arccos(np.clip(m[i - 1] @ m[i], -1, 1)))           # half the interior angle
        r = min(radii[i], 0.48 * min(side[i - 1], side[i]) * np.tan(half))
        b = m[i - 1] + m[i]
        o = V[i] - b / np.linalg.norm(b) * r / np.sin(half)
        turn = np.pi - 2 * half
        for a in np.linspace(0, turn, ARC):
            d = (np.sin(turn - a) * m[i - 1] + np.sin(a) * m[i]) / np.sin(turn)
            pts.append(o + r * d)
            dirs.append(d)
    return np.array(pts), np.array(dirs)


def _sides(s):
    """For each side of a sticker's cell: ("rim", other face) on a dodecahedron edge, or ("cut", layer face)."""
    out = []
    P = s["poly"]
    others = [j for j in range(12) if j != s["face"]]
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        rim = [j for j in others if abs(a @ NARR[j] - 1) < 1e-6 and abs(b @ NARR[j] - 1) < 1e-6]
        cut = [j for j in others if abs(a @ NARR[j] - CAP_D) < 1e-6 and abs(b @ NARR[j] - CAP_D) < 1e-6]
        out.append(("rim", rim[0]) if rim else ("cut", cut[0]))
    return out


def _face_mesh(s):
    """Triangles (T x 3 x 7: position, normal, brightness) of one piece face."""
    n, kind = NARR[s["face"]], s["kind"]
    P = s["poly"]
    if np.cross(P[1] - P[0], P[2] - P[1]) @ n < 0:
        P = P[::-1]
    s = dict(s, poly=P)
    sides, k = _sides(s), len(P)
    gap = np.array([0.0 if t == "rim" else GAP for t, _ in sides])
    cut = [t == "cut" for t, _ in sides]
    # outline corners: sharp on the outside, rounded toward the centre
    if kind == "c":
        radii = np.full(k, 0.108)
    else:
        big = 0.150 if kind == "k" else 0.062
        radii = np.array([0.0 if not (cut[i - 1] or cut[i]) else big if cut[i - 1] and cut[i] else 0.016
                          for i in range(k)])
    # where the walls run: down along the cut planes, so facing pieces have parallel walls
    down = np.array([-n if t == "rim" else -(n - (n @ NARR[j]) * NARR[j]) / (1 - (n @ NARR[j]) ** 2) for t, j in sides])
    f = np.linspace(0, 1, ARC)[:, None]
    walls = np.concatenate([down[i - 1] * (1 - f) + down[i] * f for i in range(k)])

    def at(inset, radius):
        return _outline(P, n, gap + inset, radius)

    def norm(v):
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    top, d = at(ROUND, np.maximum(radii - ROUND, 0.0))
    rings = []                                             # (points, normals, brightness), from the seam inwards
    edge = top + ROUND * (d - n)
    tangent = np.roll(edge, -1, 0) - np.roll(edge, 1, 0)
    wn = np.cross(tangent, -walls)
    wn = np.where(np.linalg.norm(wn, axis=1, keepdims=True) > 1e-9, wn, d)
    wn = norm(wn * np.sign(np.einsum("ij,ij->i", wn, d))[:, None])
    rings.append((edge + (WALL - ROUND) * walls, wn, 0.50))
    rings.append((edge, wn, 0.62))
    for th in np.radians([90, 75, 60, 45, 30, 15, 4]):
        shade = 1 - 0.30 * np.clip((np.degrees(th) - 35) / 55, 0, 1)
        rings.append((top + ROUND * (np.sin(th) * d + (np.cos(th) - 1) * n), np.cos(th) * n + np.sin(th) * d, shade))
    rim = ROUND + RIM[kind]
    panel = np.where(radii > 0.03, {"c": 0.045, "k": 0.022, "e": 0.012}[kind], 0.008)       # the panel's corners are crisper
    steps = 9                                          # an S-shaped slope: out of the rim, into the panel
    for i, u in enumerate(np.linspace(0, 1, steps)):
        q, e = at(rim + STEP * u, np.maximum(panel + 0.5 * STEP * (1 - u), 0.004))
        z = -DEPTH * (3 * u ** 2 - 2 * u ** 3)
        slope = DEPTH / STEP * 6 * u * (1 - u)
        rings.append((q + z * n, norm(n - slope * e), 1 - 0.12 * np.sin(np.pi * u) - 0.03 * u))
    flat_z = -DEPTH
    q, e = at(rim + STEP + 0.012, np.full(k, 0.004))
    rings.append((q + flat_z * n, np.tile(n, (len(q), 1)), 1.0))
    c = rings[-1][0].mean(0)

    def vert(p, nn, b):
        return np.concatenate([p, nn, [b]])

    R = [np.array([vert(p, nn, b) for p, nn in zip(q, e)]) for q, e, b in rings]
    m = len(R[0])
    tris = []
    for a, b in zip(R, R[1:]):
        for i in range(m):
            j = (i + 1) % m
            tris += [np.stack([a[i], a[j], b[j]]), np.stack([a[i], b[j], b[i]])]
    mid = vert(c, n, 1.0)
    tris += [np.stack([R[-1][i], R[-1][(i + 1) % m], mid]) for i in range(m)]
    # a piece's coloured faces meet exactly halfway around its outer edges
    for t, j in sides:
        if t == "rim":
            kept = []
            for tri in tris:
                q = _clip(tri, n - NARR[j], 0.0)
                if len(q) >= 3:
                    kept += _fan(q)
            tris = kept
    out = np.array(tris)
    area = np.linalg.norm(np.cross(out[:, 1, :3] - out[:, 0, :3], out[:, 2, :3] - out[:, 0, :3]), axis=1)
    return out[area > 1e-10]


def _floor_mesh(i):
    """The piece's own plastic deeper inside, seen through the openings between the pieces."""
    s = STICKERS[i]
    n = NARR[s["face"]]
    poly = face_polygon(s["face"]) * FLOOR
    for j in range(12):
        if j != s["face"] and n @ NARR[j] > 0:             # the five layers that cut this face
            sg = 1.0 if MASKS[j][i] else -1.0
            poly = _clip(poly, sg * NARR[j], sg * CAP_D)
    v = np.concatenate([poly, np.tile(np.append(n, 0.50), (len(poly), 1))], 1)
    return np.array(_fan(v))


def _ball_mesh(rows=24, cols=48):
    th, ph = np.linspace(0, np.pi, rows + 1), np.linspace(0, 2 * np.pi, cols + 1)
    n = np.stack([np.sin(th)[:, None] * np.sin(ph), np.cos(th)[:, None] * np.ones(cols + 1),
                  np.sin(th)[:, None] * np.cos(ph)], -1)
    v = np.concatenate([CORE * n, n, np.full(n.shape[:2] + (1,), 0.5)], -1)
    a, b, c, d = v[:-1, :-1], v[1:, :-1], v[1:, 1:], v[:-1, 1:]
    return np.concatenate([np.stack([a, b, c], 2).reshape(-1, 3, 7), np.stack([a, c, d], 2).reshape(-1, 3, 7)])


def _build():
    """Every face is modelled once per kind and rotated into place, so all of them are identical."""
    tris, owner = [], []
    for i, s in enumerate(STICKERS):
        for t in (_face_mesh(s), _floor_mesh(i)):
            tris.append(t)
            owner.append(np.full(len(t), i))
    ball = _ball_mesh()
    tris.append(ball)
    owner.append(np.full(len(ball), len(STICKERS)))
    return np.concatenate(tris).astype(np.float64), np.concatenate(owner).astype(np.int64)


_MESH = None


def mesh():
    global _MESH
    if _MESH is None:
        _MESH = _build()
    return _MESH


# ------------------------------------------------------------------ drawing
@njit(cache=True)
def _raster(tri, owner, group, M, eye, R, focal, W, zbuf, nbuf, pbuf, obuf, bbuf):
    """Depth-buffered triangles. Keeps, per pixel: 1/depth, normal, position, owner and brightness."""
    sx, sy, sw = np.empty(3), np.empty(3), np.empty(3)
    p, q = np.empty((3, 3)), np.empty((3, 3))
    for t in range(tri.shape[0]):
        g = group[owner[t]]
        for v in range(3):
            for a in range(3):
                p[v, a] = M[g, a, 0] * tri[t, v, 0] + M[g, a, 1] * tri[t, v, 1] + M[g, a, 2] * tri[t, v, 2]
            x = y = z = 0.0
            for a in range(3):
                e = p[v, a] - eye[a]
                x += e * R[0, a]
                y += e * R[1, a]
                z += e * R[2, a]
            sw[v] = 1.0 / z
            sx[v] = W / 2 + focal * x / z
            sy[v] = W / 2 - focal * y / z
        area = (sx[1] - sx[0]) * (sy[2] - sy[0]) - (sx[2] - sx[0]) * (sy[1] - sy[0])
        if area >= -1e-9:                                  # facing away (y points down on screen)
            continue
        x0, x1 = max(0, int(np.ceil(sx.min() - 0.5))), min(W - 1, int(np.floor(sx.max() - 0.5)))
        y0, y1 = max(0, int(np.ceil(sy.min() - 0.5))), min(W - 1, int(np.floor(sy.max() - 0.5)))
        if x0 > x1 or y0 > y1:
            continue
        for v in range(3):
            for a in range(3):
                q[v, a] = M[g, a, 0] * tri[t, v, 3] + M[g, a, 1] * tri[t, v, 4] + M[g, a, 2] * tri[t, v, 5]
        for yy in range(y0, y1 + 1):
            cy = yy + 0.5
            for xx in range(x0, x1 + 1):
                cx = xx + 0.5
                b0 = ((sx[1] - cx) * (sy[2] - cy) - (sx[2] - cx) * (sy[1] - cy)) / area
                b1 = ((sx[2] - cx) * (sy[0] - cy) - (sx[0] - cx) * (sy[2] - cy)) / area
                b2 = 1.0 - b0 - b1
                if b0 < -1e-9 or b1 < -1e-9 or b2 < -1e-9:
                    continue
                w = b0 * sw[0] + b1 * sw[1] + b2 * sw[2]
                if w <= zbuf[yy, xx]:
                    continue
                zbuf[yy, xx] = w
                b0, b1, b2 = b0 * sw[0] / w, b1 * sw[1] / w, b2 * sw[2] / w
                for a in range(3):
                    nbuf[yy, xx, a] = b0 * q[0, a] + b1 * q[1, a] + b2 * q[2, a]
                    pbuf[yy, xx, a] = b0 * p[0, a] + b1 * p[1, a] + b2 * p[2, a]
                obuf[yy, xx] = owner[t]
                bbuf[yy, xx] = b0 * tri[t, 0, 6] + b1 * tri[t, 1, 6] + b2 * tri[t, 2, 6]


@njit(cache=True)
def _shade(nbuf, pbuf, obuf, bbuf, colors, eye, light, look, ss, out):
    """Light every sample and average ss x ss of them into each output pixel (RGBA, straight alpha)."""
    ambient, diffuse, gloss, sheen = look
    for y in range(out.shape[0]):
        for x in range(out.shape[1]):
            r = g = b = 0.0
            hit = 0
            for yy in range(y * ss, y * ss + ss):
                for xx in range(x * ss, x * ss + ss):
                    o = obuf[yy, xx]
                    if o < 0:
                        continue
                    hit += 1
                    n, p = nbuf[yy, xx], pbuf[yy, xx]
                    ln = np.sqrt(n[0] ** 2 + n[1] ** 2 + n[2] ** 2) + 1e-12
                    vx, vy, vz = eye[0] - p[0], eye[1] - p[1], eye[2] - p[2]
                    lv = np.sqrt(vx * vx + vy * vy + vz * vz)
                    hx, hy, hz = vx / lv + light[0], vy / lv + light[1], vz / lv + light[2]
                    lh = np.sqrt(hx * hx + hy * hy + hz * hz)
                    nl = (n[0] * light[0] + n[1] * light[1] + n[2] * light[2]) / ln
                    nv = max(0.0, (n[0] * vx + n[1] * vy + n[2] * vz) / (ln * lv))
                    nh = max(0.0, (n[0] * hx + n[1] * hy + n[2] * hz) / (ln * lh))
                    k = bbuf[yy, xx]
                    lit = ambient + diffuse * (0.5 + 0.5 * nl)
                    spec = k * k * (gloss * nh ** 60 + sheen * nh ** 9 + 0.5 * sheen * nv ** 8)
                    c = colors[o]
                    # plastic in shade keeps its colour: darker channels fall off faster than bright ones
                    e = 1.0 + 0.9 * (1.0 - k)
                    # and light that has bounced around inside comes out a little warmer
                    r += min(255.0, 255.0 * (c[0] / 255.0) ** e * k * lit + spec)
                    g += min(255.0, 255.0 * (c[1] / 255.0) ** e * k * lit * (1.0 - 0.32 * (1.0 - k)) + spec)
                    b += min(255.0, 255.0 * (c[2] / 255.0) ** e * k * lit * (1.0 - 0.75 * (1.0 - k)) + spec)
            if hit:
                out[y, x, 0], out[y, x, 1], out[y, x, 2] = int(r / hit), int(g / hit), int(b / hit)
                out[y, x, 3] = int(255.0 * hit / (ss * ss) + 0.5)


class SculptedRenderer:
    """Same interface as render3d.MinxRenderer."""

    def __init__(self, colors, camera, ambient=0.61, diffuse=0.40, gloss=70.0, sheen=12.0):
        self.colors, self.cam = colors, camera
        self.look = (ambient, diffuse, gloss, sheen)
        self.tri, self.owner = mesh()
        self.buffers = None

    @staticmethod
    def _cap(fi, sign):
        """The dark inside of a cut: sign +1 = top of the remainder, -1 = bottom of the layer."""
        n = NARR[fi]
        poly = CAPS[fi]
        c = poly.mean(0)
        poly = c + (poly - c) * 0.955 - sign * n * CAP
        if np.cross(poly[1] - poly[0], poly[2] - poly[1]) @ n * sign < 0:
            poly = poly[::-1]
        return np.array(_fan(np.concatenate([poly, np.tile(np.append(sign * n, 1.0), (len(poly), 1))], 1)))

    def draw(self, colors, P, move, frac, box, ss, scale=1.0):
        ss = max(ss, 3)                                    # the thin rims and seams shimmer with fewer samples
        cam = self.cam
        # only the middle of the picture, as far as the puzzle can reach however it is turned
        reach = cam.focal * scale * REACH / np.sqrt(cam.eye @ cam.eye - REACH ** 2)
        full, box = box, min(box, 2 * int(np.ceil(reach)) + 4 + box % 2)
        W = box * ss
        n_st = len(STICKERS)
        tri, owner = self.tri, self.owner
        group = np.zeros(n_st + 2, np.int64)
        M = np.stack([P, P]).astype(np.float64)
        if move is not None and move.get("kind") == "rot":
            M[:] = P @ move["slerp"](frac)
        elif move is not None:
            fi = move["plane"]
            Rp = P @ rot(move["axis"], move["angle"] * frac)
            M[0], M[1] = (P, Rp) if move["side"] > 0 else (Rp, P)          # 0 = the remainder, 1 = the layer
            group[:n_st] = MASKS[fi]
            group[n_st + 1] = 1
            caps = [self._cap(fi, 1), self._cap(fi, -1)]
            tri = np.concatenate([tri] + caps)
            owner = np.concatenate([owner] + [np.full(len(c), n_st + i) for i, c in enumerate(caps)])
        pal = np.array([self.colors[c] for c in colors] + [MECHANISM] * 2, np.float64)
        if self.buffers is None or len(self.buffers[0]) != W:
            self.buffers = (np.empty((W, W)), np.empty((W, W, 3), np.float32), np.empty((W, W, 3), np.float32),
                            np.empty((W, W), np.int16), np.empty((W, W), np.float32))
        zbuf, nbuf, pbuf, obuf, bbuf = self.buffers
        zbuf.fill(0.0)
        obuf.fill(-1)
        _raster(tri, owner, group, M, cam.eye, np.stack([cam.r, cam.u, cam.f]), cam.focal * ss * scale, W,
                zbuf, nbuf, pbuf, obuf, bbuf)
        out = np.zeros((box, box, 4), np.uint8)
        _shade(nbuf, pbuf, obuf, bbuf, pal, cam.eye, cam.light, self.look, ss, out)
        img = Image.new("RGBA", (full, full), (0, 0, 0, 0))
        img.paste(Image.fromarray(out, "RGBA"), ((full - box) // 2,) * 2)
        return img
