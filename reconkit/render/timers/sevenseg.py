"""Seven-segment digit geometry shared by LCD-style timers."""

DIGITS = {"0": "abcdef", "1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc", "5": "afgcd", "6": "afgedc",
          "7": "abc", "8": "abcdefg", "9": "abcdfg"}


def seg_polys(x, y, w, h, t):
    """7-segment polygons for a digit cell at (x,y) size (w,h), thickness t."""
    m = t / 2
    hz = lambda cx, cy: [(cx - w / 2 + m, cy), (cx - w / 2 + t, cy - m), (cx + w / 2 - t, cy - m), (cx + w / 2 - m, cy),
                         (cx + w / 2 - t, cy + m), (cx - w / 2 + t, cy + m)]
    vt = lambda cx, cy0, cy1: [(cx, cy0 + m), (cx + m, cy0 + t), (cx + m, cy1 - t), (cx, cy1 - m), (cx - m, cy1 - t),
                               (cx - m, cy0 + t)]
    cx = x + w / 2
    return {
        "a": hz(cx, y + m), "g": hz(cx, y + h / 2), "d": hz(cx, y + h - m),
        "f": vt(x + m, y, y + h / 2), "b": vt(x + w - m, y, y + h / 2),
        "e": vt(x + m, y + h / 2, y + h), "c": vt(x + w - m, y + h / 2, y + h),
    }
