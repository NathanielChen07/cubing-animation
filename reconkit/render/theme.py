"""Fonts and colours for overlays. A Theme is plain data, so projects can override any field.

The default ("night_glass") is the look of the Megaminx WR video: dark navy glass cards,
yellow accent, Avenir Next Condensed headings, SF Mono for notation.
"""
from dataclasses import dataclass, field, fields
from typing import Dict, Tuple

from PIL import ImageFont

FONT_FILES = {
    "avenir_condensed": "/System/Library/Fonts/Avenir Next Condensed.ttc",
    "avenir": "/System/Library/Fonts/Avenir Next.ttc",
    "sf_mono": "/System/Library/Fonts/SFNSMono.ttf",
    "helvetica_neue": "/System/Library/Fonts/HelveticaNeue.ttc",
    "pt_mono": "/System/Library/Fonts/Supplemental/PTMono.ttc",
}

_CACHE = {}


def load_font(family, size, index=0, variation=None):
    """family: a key of FONT_FILES or a path. variation: named instance of a variable font."""
    key = (family, size, index, variation)
    if key not in _CACHE:
        f = ImageFont.truetype(FONT_FILES.get(family, family), size, index=index)
        if variation:
            f.set_variation_by_name(variation)
        _CACHE[key] = f
    return _CACHE[key]


# (family, size, ttc index, variation)
DEFAULT_FONTS = {
    "head": ("avenir_condensed", 42, 8, None),
    "sub": ("avenir", 20, 2, None),
    "foot": ("avenir", 20, 5, None),
    "stepname": ("avenir_condensed", 108, 8, None),
    "stepname_sm": ("avenir_condensed", 84, 8, None),
    "label": ("avenir", 21, 2, None),
    "stage": ("avenir", 22, 0, None),
    "big": ("avenir_condensed", 252, 8, None),
    "banner": ("avenir_condensed", 132, 8, None),
    "pill": ("avenir_condensed", 36, 8, None),
    "pill2": ("avenir", 30, 2, None),
    "name": ("avenir", 50, 8, None),
    "event": ("avenir", 26, 5, None),
    "statn": ("avenir_condensed", 54, 8, None),
    "statl": ("avenir", 19, 2, None),
    "stamp_top": ("avenir", 23, 8, None),
    "stamp_big": ("avenir_condensed", 82, 8, None),
    "callout": ("avenir_condensed", 112, 8, None),
    "callout_sub": ("avenir", 27, 2, None),
    "timer_btn": ("avenir", 24, 0, None),
    "scramble": ("sf_mono", 38, 0, "Bold"),
    "recon": ("sf_mono", 26, 0, "Semibold"),
    "counter": ("sf_mono", 30, 0, "Semibold"),
}


@dataclass
class Theme:
    accent: Tuple = (255, 204, 46)
    navy: Tuple = (9, 16, 42)
    glass: Tuple = (9, 16, 42, 218)
    panel: Tuple = (26, 37, 76, 240)
    text: Tuple = (255, 255, 255)
    dim: Tuple = (112, 124, 160)
    done: Tuple = (78, 90, 128)
    marker: Tuple = (140, 180, 255)
    marker_done: Tuple = (64, 84, 136)
    track: Tuple = (40, 52, 92)
    event_text: Tuple = (206, 218, 255)
    shadow: Tuple = (0, 10, 60, 150)
    card_shadow: Tuple = (0, 8, 40, 255)
    bg_top: Tuple = (104, 136, 222)
    bg_bottom: Tuple = (26, 74, 196)
    bg_shadow: Tuple = (8, 20, 70)
    fonts: Dict[str, tuple] = field(default_factory=lambda: dict(DEFAULT_FONTS))

    def font(self, role, size=None):
        fam, sz, idx, var = self.fonts[role]
        return load_font(fam, size or sz, idx, var)

    @classmethod
    def from_dict(cls, d=None):
        d = dict(d or {})
        fonts = dict(DEFAULT_FONTS)
        for role, spec in (d.pop("fonts", None) or {}).items():
            fonts[role] = tuple(spec) + (None,) * (4 - len(spec))
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown [theme] keys: {sorted(unknown)}")
        return cls(**{k: tuple(v) for k, v in d.items()}, fonts=fonts)
