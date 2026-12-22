"""Title/outro card, the result badge ("stamp") next to the big time, and the full-width callout."""
from dataclasses import dataclass, field
from typing import List, Optional

from PIL import Image, ImageDraw, ImageFilter

from ..core.easing import pop_scale
from .draw import paste_scaled, text_w, with_shadow


@dataclass
class TitleConfig:
    pill: str = "RECONSTRUCTION"
    label: str = ""                    # text beside the pill, e.g. "MEGAMINX  ·  SINGLE"
    time_text: str = ""                # big number; default: the result
    name: str = ""
    event: str = ""                    # line under the name on the intro card
    stats: List[str] = field(default_factory=lambda: ["moves", "tps", "steps"])  # outro tiles


@dataclass
class BadgeConfig:
    top: str = ""
    big: str = ""
    size: tuple = (246, 146)
    angle: float = -11
    visual_width: int = 272            # width after rotation, without shadow padding (used for layout)


@dataclass
class CalloutConfig:
    title: str = ""
    subtitle: str = ""
    angle: float = 4


@dataclass
class BannerConfig:
    """Large heading at the very top that stays up for the whole video (e.g. an event the puzzle alone doesn't show)."""
    text: str = ""
    accent: str = ""                   # second part of the heading, in the accent colour
    y: int = 146                       # vertical middle of the letters
    max_width: int = 936


def make_banner(theme, cfg: BannerConfig, W):
    lead = cfg.text + (" " if cfg.text and cfg.accent else "")
    f = theme.font("banner")
    while text_w(f, lead + cfg.accent) > cfg.max_width:
        f = theme.font("banner", f.size - 2)
    im = Image.new("RGBA", (W, cfg.y * 2), (0, 0, 0, 0))
    x = (W - text_w(f, lead + cfg.accent)) / 2
    sh = Image.new("RGBA", im.size, (0, 0, 0, 0))
    ImageDraw.Draw(sh).text((x + 4, cfg.y + 6), lead + cfg.accent, font=f, fill=theme.shadow, anchor="lm")
    im.alpha_composite(sh.filter(ImageFilter.GaussianBlur(6)))
    d = ImageDraw.Draw(im)
    d.text((x, cfg.y), lead, font=f, fill=theme.text, anchor="lm")
    d.text((x + text_w(f, lead), cfg.y), cfg.accent, font=f, fill=theme.accent, anchor="lm")
    return im


def make_badge(theme, cfg: BadgeConfig):
    w, h = cfg.size
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([0, 0, w - 1, h - 1], radius=20, fill=theme.accent)
    d.rounded_rectangle([8, 8, w - 9, h - 9], radius=14, outline=theme.navy, width=4)
    ft, fb = theme.font("stamp_top"), theme.font("stamp_big")
    d.text(((w - text_w(ft, cfg.top)) / 2, 17), cfg.top, font=ft, fill=theme.navy)
    d.text(((w - text_w(fb, cfg.big)) / 2, 37), cfg.big, font=fb, fill=theme.navy)
    return with_shadow(im.rotate(cfg.angle, expand=True, resample=Image.BICUBIC), blur=8, off=(5, 8))


def make_callout(theme, cfg: CalloutConfig):
    f1 = theme.font("callout")
    while text_w(f1, cfg.title) > 820:
        f1 = theme.font("callout", f1.size - 4)
    f2 = theme.font("callout_sub")
    w, h = 900, 214
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([0, 0, w - 1, h - 1], radius=26, fill=theme.accent)
    d.rounded_rectangle([10, 10, w - 11, h - 11], radius=18, outline=theme.navy, width=5)
    d.text(((w - text_w(f1, cfg.title)) / 2, 18), cfg.title, font=f1, fill=theme.navy)
    if cfg.subtitle:
        d.rounded_rectangle([60, 146, w - 60, 190], radius=22, fill=theme.navy)
        d.text(((w - text_w(f2, cfg.subtitle)) / 2, 152), cfg.subtitle, font=f2, fill=theme.accent)
    return with_shadow(im.rotate(cfg.angle, expand=True, resample=Image.BICUBIC), blur=14, off=(8, 14), alpha=170)


class TitleCards:
    """Builds the intro and outro title images once; draws the badge with a pop-in."""

    def __init__(self, W, theme, cfg: TitleConfig, badge: Optional[BadgeConfig], stats_values: dict):
        self.W, self.theme, self.cfg, self.badge_cfg = W, theme, cfg, badge
        self.big = theme.font("big")
        self.big_w = text_w(self.big, cfg.time_text)
        if badge:
            self.num_x = (W - (self.big_w + 24 + badge.visual_width)) / 2
            self.badge = make_badge(theme, badge)
        else:
            self.num_x = (W - self.big_w) / 2
            self.badge = None
        self.stats_values = stats_values
        self.intro = self._card(False)
        self.outro = self._card(True)

    def _card(self, outro):
        W, th, cfg = self.W, self.theme, self.cfg
        img = Image.new("RGBA", (W, 520), (0, 0, 0, 0))
        shadow = Image.new("RGBA", img.size, (0, 0, 0, 0))
        sd = ImageDraw.Draw(shadow)
        d = ImageDraw.Draw(img)
        fp, fp2 = th.font("pill"), th.font("pill2")
        w1 = text_w(fp, cfg.pill) + 44
        w2 = text_w(fp2, cfg.label) if cfg.label else -18
        x = (W - (w1 + 18 + w2)) / 2
        d.rounded_rectangle([x, 0, x + w1, 56], radius=28, fill=th.accent)
        d.text((x + 22, 4), cfg.pill, font=fp, fill=th.navy)
        if cfg.label:
            d.text((x + w1 + 18, 10), cfg.label, font=fp2, fill=th.text)
        s = cfg.time_text
        sd.text((self.num_x + 6, 40 + 10), s, font=self.big, fill=th.shadow)
        fn = th.font("name")
        nm = cfg.name
        sd.text(((W - text_w(fn, nm)) / 2 + 3, 356), nm, font=fn, fill=th.shadow)
        img2 = Image.new("RGBA", img.size, (0, 0, 0, 0))
        img2.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(8)))
        img2.alpha_composite(img)
        img = img2
        d = ImageDraw.Draw(img)
        d.text((self.num_x, 40), s, font=self.big, fill=th.text)
        d.text(((W - text_w(fn, nm)) / 2, 352), nm, font=fn, fill=th.text)
        if not outro:
            fe = th.font("event")
            d.text(((W - text_w(fe, cfg.event)) / 2, 428), cfg.event, font=fe, fill=th.event_text)
        elif cfg.stats:
            stats = [self.stats_values[k] for k in cfg.stats]
            bw_, gap = 200, 22
            n = len(stats)
            x0 = (W - (n * bw_ + (n - 1) * gap)) / 2
            layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
            ld = ImageDraw.Draw(layer)
            for k in range(n):
                bx = x0 + k * (bw_ + gap)
                ld.rounded_rectangle([bx, 424, bx + bw_, 516], radius=18, fill=th.glass)
            img.alpha_composite(layer)
            d = ImageDraw.Draw(img)
            fsn, fsl = th.font("statn"), th.font("statl")
            for k, (val, lab, hi) in enumerate(stats):
                bx = x0 + k * (bw_ + gap)
                d.text((bx + (bw_ - text_w(fsn, val)) / 2, 424), val, font=fsn, fill=th.accent if hi else th.text)
                d.text((bx + (bw_ - text_w(fsl, lab)) / 2, 486), lab, font=fsl, fill=th.dim)
        return img

    def draw_badge(self, frame, t, t_in, alpha, title_y):
        if self.badge is None:
            return
        u = (t - t_in) / 0.32
        if u < 0:
            return
        cx = self.num_x + self.big_w + 24 + self.badge_cfg.visual_width / 2
        cy = title_y + 190
        paste_scaled(frame, self.badge, cx, cy, pop_scale(u), alpha * min(1, u * 4))
