"""Stackmat Gen 4 style timer (pixel-mosaic pads, yellow hand sensors, silver console, LCD).

Drawn procedurally; no brand marks. The art is generated once per process.
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from ..theme import load_font
from .base import Timer
from .sevenseg import DIGITS, seg_polys

TW, TH = 1040, 250


def BTN_FONT():
    return load_font("avenir", 24, 0)


def _smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def _body_outline(inset=0.0):
    cx = TW / 2
    xs = np.linspace(14 + inset, TW - 14 - inset, 400)
    d = np.abs(xs - cx)
    bump = _smooth((215 - d) / 80)           # centre console bulge
    rise = 0.085 * d                         # wings rise toward the ends
    top = 84 - rise + (-50) * bump
    bot = 198 - rise + 34 * bump
    # round the wing tips
    half = TW / 2 - 14 - inset
    tip = np.clip((d - (half - 46)) / 46, 0, 1)
    pinch = (1 - np.sqrt(np.clip(1 - tip ** 2, 0, 1)))
    mid = (top + bot) / 2
    top = top + (mid - top) * pinch + inset
    bot = bot - (bot - mid) * pinch - inset
    return list(zip(xs, top)) + list(zip(xs[::-1], bot[::-1]))


def _hand_icon(size, mirror=False):
    im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    s = size / 100
    k = (20, 20, 20)
    d.rounded_rectangle([30 * s, 44 * s, 72 * s, 88 * s], radius=14 * s, fill=k)
    for i, (fx, top) in enumerate([(30, 14), (41, 8), (52, 10), (63, 18)]):
        d.rounded_rectangle([fx * s, top * s, (fx + 9) * s, 60 * s], radius=4.5 * s, fill=k)
    d.polygon([(30 * s, 62 * s), (12 * s, 44 * s), (18 * s, 38 * s), (36 * s, 54 * s)], fill=k)
    if mirror:
        im = im.transpose(Image.FLIP_LEFT_RIGHT)
    return im


def _console_mask():
    """The silver centre console (shield shape)."""
    cx = TW / 2
    cmask = Image.new("L", (TW, TH), 0)
    cm = ImageDraw.Draw(cmask)
    cm.rounded_rectangle([cx - 200, 42, cx + 200, 150], radius=48, fill=255)
    cm.rounded_rectangle([cx - 160, 90, cx + 160, 222], radius=56, fill=255)
    cm.polygon([(cx - 196, 100), (cx + 196, 100), (cx + 150, 200), (cx - 150, 200)], fill=255)
    return cmask.filter(ImageFilter.GaussianBlur(1.2))


def make_timer(shadow=True):
    img = Image.new("RGBA", (TW, TH), (0, 0, 0, 0))
    if shadow:   # flat drop shadow (off when the timer is laid on the mat in 3D, which casts its own)
        sh = Image.new("L", img.size, 0)
        ImageDraw.Draw(sh).polygon([(x, y + 14) for x, y in _body_outline()], fill=150)
        img.paste((0, 6, 30, 255), (0, 0), sh.filter(ImageFilter.GaussianBlur(10)))
    d = ImageDraw.Draw(img)
    d.polygon(_body_outline(), fill=(14, 14, 16))
    d.polygon(_body_outline(5), fill=(30, 31, 36))
    # blue pixel-mosaic pads
    rng = np.random.default_rng(7)
    cell = 13
    gw, gh = TW // cell + 1, TH // cell + 1
    xs = (np.arange(gw)[None, :] * cell) / TW
    ys = (np.arange(gh)[:, None] * cell) / TH
    t = np.clip(0.55 * xs + 0.45 * ys + rng.normal(0, 0.16, (gh, gw)), 0, 1)
    t = np.abs(t - 0.5) * 2
    c0, c1 = np.array([22, 58, 168.0]), np.array([104, 212, 255.0])
    mos = c0 * (1 - t[..., None]) + c1 * t[..., None]
    mos *= rng.uniform(0.82, 1.1, (gh, gw, 1))
    mos_img = Image.fromarray(np.clip(mos, 0, 255).astype(np.uint8), "RGB").resize((gw * cell, gh * cell), Image.NEAREST)
    grid = ImageDraw.Draw(mos_img)
    for gx in range(0, gw * cell, cell):
        grid.line([gx, 0, gx, gh * cell], fill=(10, 26, 80), width=1)
    for gy in range(0, gh * cell, cell):
        grid.line([0, gy, gw * cell, gy], fill=(10, 26, 80), width=1)
    pad_mask = Image.new("L", img.size, 0)
    pm = ImageDraw.Draw(pad_mask)
    pm.polygon(_body_outline(13), fill=255)
    pm.rectangle([TW / 2 - 196, 0, TW / 2 + 196, TH], fill=0)
    img.paste(mos_img.crop((0, 0, TW, TH)), (0, 0), pad_mask)
    # yellow hand circles
    for side in (-1, 1):
        cx = TW / 2 + side * 392
        cy = 140 - 0.085 * 392 - 4
        d.ellipse([cx - 44, cy - 44, cx + 44, cy + 44], fill=(14, 14, 16))
        d.ellipse([cx - 39, cy - 39, cx + 39, cy + 39], fill=(250, 212, 36))
        hi = _hand_icon(64, mirror=(side < 0))
        img.alpha_composite(hi, (int(cx - 32), int(cy - 34)))
    # silver centre console (shield shape)
    cx = TW / 2
    cmask = _console_mask()
    grad = np.linspace(0, 1, TH)[:, None]
    metal = (np.array([222, 225, 232.0]) * (1 - grad[..., None]) + np.array([138, 142, 152.0]) * grad[..., None])
    metal = np.broadcast_to(metal, (TH, TW, 3)).copy()
    metal += 10 * np.sin(np.linspace(0, 40, TW))[None, :, None] * 0.3
    con = Image.fromarray(np.clip(metal, 0, 255).astype(np.uint8), "RGB")
    edge = Image.new("L", img.size, 0)
    edge.paste(cmask.filter(ImageFilter.MaxFilter(9)))
    img.paste((12, 12, 14, 255), (0, 0), edge)
    img.paste(con, (0, 0), cmask)
    d = ImageDraw.Draw(img)
    # LCD
    d.rounded_rectangle([cx - 138, 56, cx + 138, 146], radius=12, fill=(40, 42, 48))
    d.rounded_rectangle([cx - 128, 64, cx + 128, 138], radius=8, fill=(176, 186, 166))
    # buttons
    px, py = cx - 128, 190
    d.ellipse([px - 19, py - 19, px + 19, py + 19], fill=(20, 20, 22))
    d.ellipse([px - 14, py - 14, px + 14, py + 14], fill=(214, 34, 40))
    d.arc([px - 7, py - 7, px + 7, py + 7], 300, 240, fill=(255, 255, 255), width=3)
    d.line([px, py - 9, px, py - 1], fill=(255, 255, 255), width=3)
    yx, yy = cx + 132, 188
    d.ellipse([yx - 20, yy - 20, yx + 20, yy + 20], fill=(20, 20, 22))
    d.ellipse([yx - 15, yy - 15, yx + 15, yy + 15], fill=(250, 212, 36))
    d.text((yx - 8, yy - 15), "C", font=BTN_FONT(), fill=(20, 20, 22))
    for bx, by in ((cx + 160, 84), (cx + 168, 122)):
        d.ellipse([bx - 9, by - 9, bx + 9, by + 9], fill=(26, 26, 30))
    # emblem under the LCD (plain, no lettering)
    d.ellipse([cx - 64, 160, cx + 64, 208], fill=(16, 50, 150), outline=(14, 14, 16), width=3)
    d.ellipse([cx - 50, 168, cx + 50, 200], outline=(120, 190, 255), width=2)
    return img




def draw_timer(art, frame, pos, value, running, stopped, decimals=3):
    tim = art.copy()
    d = ImageDraw.Draw(tim)
    cx = TW / 2
    s = f"{value:.{decimals}f}"
    digits = s.replace(".", "")
    cells = list(digits.rjust(2 + decimals))
    dw, dh, th, sp = 36, 56, 8, 10
    total = (2 + decimals) * dw + (1 + decimals) * sp + 12
    x = cx - total / 2 + 4
    y0 = 73
    ink, ghost = (24, 30, 22), (163, 173, 153)
    for k, ch in enumerate(cells):
        polys = seg_polys(x, y0, dw, dh, th)
        for poly in polys.values():
            d.polygon(poly, fill=ghost)
        if ch != " ":
            for seg in DIGITS[ch]:
                d.polygon(polys[seg], fill=ink)
        x += dw + sp
        if k == 1:  # decimal point after the seconds
            d.rectangle([x - 6, y0 + dh - th, x + 1, y0 + dh], fill=ink)
            x += 8
    # status lights at the left of the LCD
    d.ellipse([cx - 172, 76, cx - 158, 90], fill=(70, 230, 100) if running else (32, 70, 44))
    d.ellipse([cx - 172, 112, cx - 158, 126], fill=(250, 60, 60) if stopped else (80, 34, 34))
    frame.alpha_composite(tim, pos)


class StackmatGen4(Timer):
    size = (TW, TH)

    def __init__(self, theme, decimals=3, **options):
        super().__init__(theme, decimals, **options)
        self.art = make_timer(shadow=options.get("shadow", True))

    def relief(self):
        return _console_mask().filter(ImageFilter.MaxFilter(9)), 10, 62     # console tilts toward the solver

    def draw(self, frame, pos, value, running, stopped):
        draw_timer(self.art, frame, pos, value, running, stopped, self.decimals)
