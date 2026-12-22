"""The scramble cover: a tapered box that stands over the puzzle until the solver lifts it off."""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .camera3d import rot

ICON = ((226, 74, 84), (92, 176, 110), (74, 116, 208))      # small cube emblem: top, left, right


class Cover:
    """Drawn with the puzzle's own camera, so it stands on the mat in the same perspective."""

    def __init__(self, camera, color, base=1.24, top=0.92, bottom=-0.80, height=2.35):
        self.cam, self.color = camera, tuple(color)
        b, t = [np.array([[-1, 1], [1, 1], [1, -1], [-1, -1]], float) * w for w in (base, top)]
        y0, y1 = bottom, bottom + height
        self.lo = np.array([(x, y0, z) for x, z in b])
        self.hi = np.array([(x, y1, z) for x, z in t])
        self.pivot = np.array([0, bottom + height / 2, 0])
        self.base = base

    def draw(self, size, scale, tilt=(0.0, 0.0), ss=2):
        """RGBA image of size x size, centred like the puzzle image. tilt: radians about the view-right and view axes."""
        cam = self.cam
        M = rot(cam.f, tilt[1]) @ rot(cam.r, tilt[0])
        lo, hi = ((p - self.pivot) @ M.T + self.pivot for p in (self.lo, self.hi))
        im = Image.new("RGBA", (size * ss, size * ss), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        pj = lambda pts: [tuple(q) for q in cam.project(np.asarray(pts), size, ss, scale)]  # noqa: E731
        edge = tuple(min(255, int(c + (255 - c) * 0.45)) for c in self.color)
        width = max(2, int(6 * ss * scale))
        faces = [[lo[k], lo[(k + 1) % 4], hi[(k + 1) % 4], hi[k]] for k in range(4)] + [list(hi)]
        centre = (lo.mean(0) + hi.mean(0)) / 2
        for i, f in enumerate(faces):
            f = np.array(f)
            n = np.cross(f[1] - f[0], f[2] - f[0])
            n /= np.linalg.norm(n)
            if n @ (f.mean(0) - centre) < 0:
                n = -n
            if not cam.facing(n, f.mean(0)):
                continue
            p = pj(f)
            d.polygon(p, fill=cam.shade(self.color, n))
            d.line(p + p[:2], fill=cam.shade(edge, n), width=width, joint="curve")
            if i == 0:
                self._emblem(d, pj, f)
        return im.resize((size, size), Image.LANCZOS)

    @staticmethod
    def _emblem(d, pj, f):
        """A small isometric cube in the middle of the front side."""
        at = lambda u, v: (f[0] * (1 - u) + f[1] * u) * (1 - v) + (f[3] * (1 - u) + f[2] * u) * v  # noqa: E731
        c, w, h = (0.5, 0.45), 0.17, 0.095
        up, mid, dn = (c[0], c[1] + 2 * h), c, (c[0], c[1] - 2 * h)
        l1, r1, l0, r0 = (c[0] - w, c[1] + h), (c[0] + w, c[1] + h), (c[0] - w, c[1] - h), (c[0] + w, c[1] - h)
        for quad, col in (((l1, up, r1, mid), ICON[0]), ((l0, l1, mid, dn), ICON[1]), ((dn, mid, r1, r0), ICON[2])):
            q = np.array(quad)
            for i in range(3):
                for j in range(3):
                    cell = [q[0] + (q[1] - q[0]) * (i + a) / 3 + (q[3] - q[0]) * (j + b) / 3
                            for a, b in ((.06, .06), (.94, .06), (.94, .94), (.06, .94))]
                    d.polygon(pj([at(*p) for p in cell]), fill=col)


def motion_blur(im, dx):
    """Cheap sideways blur for a fast sweep (dx: pixels moved during one frame)."""
    r = min(14.0, abs(dx) * 0.10)
    return im.filter(ImageFilter.GaussianBlur((r, 0))) if r > 0.6 else im
