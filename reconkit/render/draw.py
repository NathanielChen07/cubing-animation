"""Small PIL drawing helpers used by every overlay."""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def text_w(f, s):
    return f.getlength(s)


def with_alpha(img, a):
    if a >= 1:
        return img
    r, g, b, al = img.split()
    al = al.point(lambda v: int(v * a))
    return Image.merge("RGBA", (r, g, b, al))


def paste_clipped(frame, img, x, y):
    """alpha_composite that tolerates images hanging off the frame edges."""
    sx, sy = max(0, -x), max(0, -y)
    ex, ey = min(img.width, frame.width - x), min(img.height, frame.height - y)
    if ex > sx and ey > sy:
        frame.alpha_composite(img, (x + sx, y + sy), (sx, sy, ex, ey))


def paste_scaled(frame, art, cx, cy, scale, alpha):
    """Composite `art` centred at (cx, cy), scaled and faded."""
    if alpha <= 0:
        return
    if abs(scale - 1) > 1e-3:
        art = art.resize((max(1, int(art.width * scale)), max(1, int(art.height * scale))), Image.BICUBIC)
    frame.alpha_composite(with_alpha(art, min(1.0, alpha)), (int(cx - art.width / 2), int(cy - art.height / 2)))


def with_shadow(img, blur=10, off=(6, 10), alpha=150, color=(0, 8, 50)):
    """Return `img` on a larger canvas with a soft drop shadow (40 px padding each side)."""
    pad = 40
    out = Image.new("RGBA", (img.width + 2 * pad, img.height + 2 * pad), (0, 0, 0, 0))
    sh = Image.new("RGBA", out.size, (0, 0, 0, 0))
    a = img.split()[3].point(lambda v: v * alpha // 255)
    sh.paste(color + (255,), (pad + off[0], pad + off[1]), a)
    out.alpha_composite(sh.filter(ImageFilter.GaussianBlur(blur)))
    out.alpha_composite(img, (pad, pad))
    return out


def glass_card(width, h, theme):
    """Rounded translucent card with drop shadow; the card's inner origin is at (20, 20)."""
    img = Image.new("RGBA", (width + 40, h + 40), (0, 0, 0, 0))
    sh = Image.new("L", img.size, 0)
    ImageDraw.Draw(sh).rounded_rectangle([20, 28, width + 20, h + 26], radius=28, fill=120)
    sh = sh.filter(ImageFilter.GaussianBlur(12))
    img.paste(theme.card_shadow, (0, 0), sh)
    card = Image.new("RGBA", img.size, (0, 0, 0, 0))
    cd = ImageDraw.Draw(card)
    cd.rounded_rectangle([20, 20, width + 19, h + 19], radius=28, fill=theme.glass)
    cd.rounded_rectangle([20, 20, width + 19, h + 19], radius=28, outline=(255, 255, 255, 40), width=2)
    img.alpha_composite(card)
    return img, ImageDraw.Draw(img)


def pill_token(d, x, y, txt, f, h, theme):
    """Highlighted (current) token: accent pill behind dark text."""
    tw = text_w(f, txt)
    d.rounded_rectangle([x - 8, y - 4, x + tw + 8, y + h], radius=10, fill=theme.accent)
    d.text((x, y), txt, font=f, fill=theme.navy)


def gradient_background(W, H, theme, shadow_center=None, shadow_size=(600, 110), seed=3):
    """Vertical gradient + vignette + film grain, with an optional soft floor shadow."""
    y = np.linspace(0, 1, H)[:, None]
    x = np.linspace(-1, 1, W)[None, :]
    top = np.array(theme.bg_top, dtype=float)
    bot = np.array(theme.bg_bottom, dtype=float)
    g = top * (1 - y[..., None]) + bot * y[..., None]
    g = np.broadcast_to(g, (H, W, 3)).copy()
    r = np.sqrt((x * 0.9) ** 2 + ((y - 0.52) * 1.6) ** 2)
    g *= (1.08 - 0.28 * np.clip(r, 0, 1.4))[..., None]
    rng = np.random.default_rng(seed)
    g += rng.normal(0, 3.0, (H, W, 1))
    img = Image.fromarray(np.clip(g, 0, 255).astype(np.uint8), "RGB")
    if shadow_center is not None:
        cx, cy = shadow_center
        sw, sh_h = shadow_size
        sh = Image.new("L", (W, H), 0)
        ImageDraw.Draw(sh).ellipse([cx - sw // 2, cy, cx + sw // 2, cy + sh_h], fill=120)
        sh = sh.filter(ImageFilter.GaussianBlur(38))
        dark = Image.new("RGB", (W, H), theme.bg_shadow)
        img = Image.composite(dark, img, sh)
    return img
