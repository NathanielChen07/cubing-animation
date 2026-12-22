"""A minimal glass-card digital timer. Handles minutes (M:SS.xx), so it suits long solves."""
from PIL import ImageDraw

from ..draw import glass_card, text_w
from .base import Timer


def format_time(value, decimals):
    if value >= 60:
        m, s = divmod(value, 60)
        return f"{int(m)}:{s:0{3 + decimals}.{decimals}f}"
    return f"{value:.{decimals}f}"


class DigitalTimer(Timer):
    size = (520, 170)

    def __init__(self, theme, decimals=2, **options):
        super().__init__(theme, decimals, **options)
        w, h = self.size
        self.card, _ = glass_card(w - 40, h - 40, theme)
        self.font = theme.font("big", 120)

    def draw(self, frame, pos, value, running, stopped):
        img = self.card.copy()
        d = ImageDraw.Draw(img)
        s = format_time(value, self.decimals)
        col = self.theme.accent if stopped else self.theme.text
        w, h = self.size
        d.text(((w - text_w(self.font, s)) / 2, 6), s, font=self.font, fill=col)
        dot = (70, 230, 100) if running else ((250, 60, 60) if stopped else self.theme.track)
        d.ellipse([44, h / 2 - 8, 60, h / 2 + 8], fill=dot)
        frame.alpha_composite(img, (int(pos[0]), int(pos[1])))
