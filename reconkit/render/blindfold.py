"""A see-through blindfold that is pulled down over the scene for a blindfolded solve and pushed up again after it.

The fabric behind the puzzle is dense, the part in front of it only a thin veil, so the puzzle stays easy to follow.
"""
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from ..core.easing import smoothstep


@dataclass
class BlindfoldConfig:
    down_at: float = 0.0               # seconds on the timer when it starts to come down
    down_time: float = 0.22
    up_at: float = 0.0                 # ... and when it is pushed up again (0 = 0.2 s after the timer stops)
    up_time: float = 0.30
    color: tuple = (120, 16, 30)
    trim: tuple = (20, 14, 20)         # piping along the edge
    stitch: tuple = (236, 186, 84)
    density: float = 0.86              # how much of the background it hides
    veil: float = 0.13                 # how much it tints the puzzle
    bottom: int = 1700                 # lowest point of the edge when it is on
    notch: int = 170                   # height of the cut-out for the nose
    settle_px: float = 16.0            # small bounce as it comes to rest

    def __post_init__(self):
        self.color, self.trim, self.stitch = tuple(self.color), tuple(self.trim), tuple(self.stitch)     # lists in TOML


class Blindfold:
    def __init__(self, cfg: BlindfoldConfig, width, marks):
        self.cfg, self.W = cfg, width
        self.down = marks["solve_start"] + cfg.down_at
        self.up = marks["solve_start"] + cfg.up_at if cfg.up_at else marks["solve_end"] + 0.2
        self._build()

    def _edge(self, x):
        c, u = self.cfg, (x - self.W / 2) / (self.W / 2)
        return c.bottom - c.notch * np.exp(-(u / 0.21) ** 2) - 150 * (np.clip(np.abs(u) - 0.62, 0, None) / 0.38) ** 2

    def _build(self):
        c, W, H = self.cfg, self.W, self.cfg.bottom + 20
        x = np.arange(W)
        edge = self._edge(x)
        depth = edge[None, :] - np.arange(H)[:, None]                # pixels above the edge
        inside = np.clip(depth + 0.5, 0, 1)
        # cloth: smooth and padded (a soft sheen over each eye, rolling off to the edge) with a fine weave
        yy, xx = np.mgrid[0:H, 0:W]
        sheen = sum(np.exp(-((xx - cx) / 300.0) ** 2 - ((yy - 1130) / 420.0) ** 2) for cx in (0.24 * W, 0.76 * W))
        weave = 0.045 * ((xx // 2 + yy // 2) % 2 - 0.5)
        k = (0.84 + 0.42 * sheen + weave) * (1.0 - 0.45 * np.exp(-np.clip(depth, 0, None) / 55.0))
        rgb = np.clip(np.array(c.color)[None, None] * k[..., None], 0, 255).astype(np.uint8)
        a = np.round(inside * 255 * c.density).astype(np.uint8)
        self.cloth = Image.fromarray(np.dstack([rgb, a]), "RGBA")
        self.veil = Image.fromarray(np.round(inside * 255 * c.veil).astype(np.uint8), "L")
        # trim: piping and a row of stitches, always in front of the puzzle
        ss = 2
        H += 60                                                      # room for the motion blur
        im = Image.new("RGBA", (W * ss, H * ss), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        xs = np.arange(-10, W + 11, 2)
        d.line([(px * ss, (self._edge(px) - 8) * ss) for px in xs], fill=tuple(c.trim) + (255,), width=18 * ss, joint="curve")
        pts = np.stack([xs, self._edge(xs) - 30], 1).astype(float)
        s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
        at = lambda q: [float(np.interp(q, s, pts[:, i])) * ss for i in (0, 1)]  # noqa: E731
        for q in np.arange(0, s[-1], 26):
            d.line([*at(q), *at(q + 15)], fill=tuple(c.stitch) + (255,), width=4 * ss)
        trim = im.resize((W, H), Image.LANCZOS)
        y0 = int(edge.min()) - 60
        self.trim, self.trim_y = trim.crop((0, y0, W, H)), y0

    def offset(self, t):
        """How far above its worn position it is, in pixels; None = out of the picture."""
        c, full = self.cfg, self.cfg.bottom + 20
        if t <= self.down or t >= self.up + c.up_time:
            return None
        if t < self.down + c.down_time:
            return full * (1 - smoothstep((t - self.down) / c.down_time))
        if t < self.up:
            s = t - self.down - c.down_time
            return -c.settle_px * np.exp(-s / 0.07) * np.sin(2 * np.pi * s / 0.22)
        return full * ((t - self.up) / c.up_time) ** 2 * (3 - 2 * (t - self.up) / c.up_time)

    def behind(self, frame, t):
        """The dense fabric, before the puzzle is drawn."""
        o = self.offset(t)
        if o is None:
            return
        o = int(round(o))
        if o < 0:                                                     # settling below: keep the top edge covered
            frame.alpha_composite(self.cloth.crop((0, 0, self.W, -o)), (0, 0))
            frame.alpha_composite(self.cloth, (0, -o))
        elif o < self.cloth.height:
            frame.alpha_composite(self.cloth.crop((0, o, self.W, self.cloth.height)), (0, 0))

    def tint(self, puzzle, x, y, t):
        """The puzzle image (its corner at x, y in the frame) as seen through the fabric."""
        o = self.offset(t)
        if o is None:
            return puzzle
        a = Image.new("L", puzzle.size, 0)
        a.paste(self.veil, (-x, -y - int(round(o))))
        out = Image.composite(Image.new("RGB", puzzle.size, self.cfg.color), puzzle.convert("RGB"), a)
        out.putalpha(puzzle.getchannel("A"))
        return out

    def in_front(self, frame, t, dt):
        """The edge of the blindfold, blurred while it moves."""
        o = self.offset(t)
        if o is None:
            return
        before = self.offset(t - dt)
        im, v = self.trim, abs(o - before) if before is not None else 0.0
        if v > 8:
            im = im.filter(ImageFilter.BoxBlur((0, min(40, v * 0.22))))
        y = self.trim_y - int(round(o))
        if y > -im.height:
            top = max(0, -y)
            frame.alpha_composite(im.crop((0, top, im.width, im.height)), (0, y + top))
