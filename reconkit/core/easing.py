"""Easing curves shared by the timeline and overlays."""


def smoothstep(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def pop_scale(u, start=1.8):
    """Slam-in: big -> slightly under 1 -> 1, for u in [0, 1]."""
    if u >= 1:
        return 1.0
    if u < 0.7:
        v = u / 0.7
        return start + (0.94 - start) * (v * v)
    v = (u - 0.7) / 0.3
    return 0.94 + 0.06 * (1 - (1 - v) ** 2)


def fade(t, a, b, tin=0.35, tout=0.35):
    """Opacity of something visible on [a, b] with fade in/out durations."""
    if t < a or t > b:
        return 0.0
    return min(1.0, (t - a) / tin if tin else 1, (b - t) / tout if tout else 1)
