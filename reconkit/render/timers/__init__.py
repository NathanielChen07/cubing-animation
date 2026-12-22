"""Timer styles, selected by name in the project file ([overlays] timer = "...")."""
from .base import Timer  # noqa: F401  (re-exported for plugins)
from .stackmat_gen4 import StackmatGen4
from .digital import DigitalTimer

TIMERS = {"stackmat_gen4": StackmatGen4, "digital": DigitalTimer}


def make_timer(name, theme, **options):
    if name not in TIMERS:
        raise KeyError(f"unknown timer {name!r}; available: {sorted(TIMERS)}")
    return TIMERS[name](theme, **options)
