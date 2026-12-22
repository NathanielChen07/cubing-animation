"""Lay any flat timer on the mat in 3D: perspective, real thickness, a raised console and a shadow.

Wraps an existing Timer style: the flat art is drawn as usual, then used as the top surface of a solid
body seen from above the mat. Works for every registered timer. A timer whose `relief()` returns
(mask, front_height, back_height) gets that part raised above the body (e.g. a display console).
"""
import numpy as np
from PIL import Image, ImageChops, ImageFilter

from ..draw import paste_clipped
from .base import Timer

BODY_WALL = ((74, 77, 88), (9, 9, 12))        # rim colour -> colour at the mat
RELIEF_WALL = ((126, 130, 142), (30, 31, 37))


def _homography(src, dst):
    """Coefficients for Image.transform(PERSPECTIVE): maps output points `dst` back to input `src`."""
    A, b = [], []
    for (u, v), (x, y) in zip(src, dst):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        b += [u, v]
    return np.linalg.solve(np.array(A, float), np.array(b, float))


class MatTimer(Timer):
    """flat: the Timer to lay down. cfg: StagingConfig (timer_* fields)."""

    def __init__(self, flat: Timer, cfg, theme):
        super().__init__(theme, flat.decimals)
        self.flat, self.cfg = flat, cfg
        self.size = W, H = flat.size
        # the far edge is a little darker than the front
        g = Image.fromarray(np.linspace(200, 255, H).astype(np.uint8)[:, None].repeat(W, 1), "L")
        self._shade = Image.merge("RGBA", (g, g, g, Image.new("L", (W, H), 255)))
        self._cache = {}

    # ------------------------------------------------------------------ geometry
    def _plane(self, h_front, h_back, zoom, anchor):
        """Screen corners (TL, TR, BR, BL) of the art placed at the given heights above the mat."""
        c = self.cfg
        W, H = self.size
        th = np.radians(c.timer_tilt_deg)
        D = c.timer_distance * W
        f = c.timer_width * D / W
        ax, ay = anchor

        def proj(u, depth, h):                        # depth: distance from the front edge along the mat
            zc = D + depth * np.cos(th) - h * np.sin(th)
            x = ax + f * (u - W / 2) / zc
            y = c.timer_front_y - f * (depth * np.sin(th) + h * np.cos(th)) / zc
            return ax + (x - ax) * zoom, ay + (y - ay) * zoom

        return [proj(0, H, h_back), proj(W, H, h_back), proj(W, 0, h_front), proj(0, 0, h_front)]

    def _geometry(self, zoom, anchor):
        key = round(zoom, 4)
        if key in self._cache:
            return self._cache[key]
        W, H = self.size
        T = self.cfg.timer_thickness
        relief = self.flat.relief()
        planes = [self._plane(0, 0, zoom, anchor), self._plane(T, T, zoom, anchor)]
        if relief:
            planes.append(self._plane(T + relief[1], T + relief[2], zoom, anchor))
        pts = np.array(planes).reshape(-1, 2)
        pad = 48                                       # room for the soft shadow
        x0, y0 = (int(v) - pad for v in np.floor(pts.min(0)))
        x1, y1 = (int(v) + pad for v in np.ceil(pts.max(0)))
        size = (x1 - x0, y1 - y0)

        def coeffs(h_front, h_back):
            dst = [(x - x0, y - y0) for x, y in self._plane(h_front, h_back, zoom, anchor)]
            return _homography([(0, 0), (W, 0), (W, H), (0, H)], dst)

        def wall(img, mask, lo, hi, colours):
            """Stack thin slices of `mask` from heights lo to hi (each a (front, back) pair)."""
            n = int(max(abs(hi[0] - lo[0]), abs(hi[1] - lo[1])) * zoom) + 2
            for k in range(n):
                q = k / (n - 1)
                co = coeffs(*(lo[i] + (hi[i] - lo[i]) * q for i in (0, 1)))
                a = mask.transform(size, Image.PERSPECTIVE, co, Image.BILINEAR)
                w = q ** 1.6
                img.paste(tuple(int(colours[1][i] * (1 - w) + colours[0][i] * w) for i in range(3)) + (255,), (0, 0), a)

        art = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        self.flat.draw(art, (0, 0), 0.0, False, False)
        body_mask = art.getchannel("A")
        body = Image.new("RGBA", size, (0, 0, 0, 0))
        wall(body, body_mask, (0, 0), (T, T), BODY_WALL)
        g = dict(size=size, origin=(x0, y0), body=body, top=coeffs(T, T), relief=None)
        if relief:
            mask, hf, hb = relief
            rel = Image.new("RGBA", size, (0, 0, 0, 0))
            wall(rel, mask, (T, T), (T + hf, T + hb), RELIEF_WALL)
            g.update(relief=rel, relief_mask=mask, relief_top=coeffs(T + hf, T + hb))
        # shadow cast on the mat
        sh = body.getchannel("A").point(lambda v: v * self.cfg.shadow_alpha // 255)
        sh = ImageChops.offset(sh, 0, int(12 * zoom)).filter(ImageFilter.GaussianBlur(13 * zoom))
        shadow = Image.new("RGBA", size, tuple(self.theme.bg_shadow) + (0,))
        shadow.putalpha(sh)
        g["shadow"] = shadow
        self._cache[key] = g
        return g

    # ------------------------------------------------------------------ drawing
    def draw(self, frame, pos, value, running, stopped, zoom=1.0, anchor=(540, 1900)):
        g = self._geometry(zoom, anchor)
        size = g["size"]
        art = Image.new("RGBA", self.size, (0, 0, 0, 0))
        self.flat.draw(art, (0, 0), value, running, stopped)
        art = ImageChops.multiply(art, self._shade)
        layers = [g["shadow"], g["body"], art.transform(size, Image.PERSPECTIVE, g["top"], Image.BICUBIC)]
        if g["relief"] is not None:
            raised = art.copy()
            raised.putalpha(ImageChops.multiply(art.getchannel("A"), g["relief_mask"]))
            layers += [g["relief"], raised.transform(size, Image.PERSPECTIVE, g["relief_top"], Image.BICUBIC)]
        for layer in layers:
            paste_clipped(frame, layer, *g["origin"])
